"""
Stage-aware query decomposition for the TRQA harness (c5_task_evaluation).

Subclass of RerankRetriever (BM25 top-1000 -> MiniLM cross-encoder) with three modes:

  baseline : original search query only. Same ranking as RerankRetriever, but through the
             same code path as B and C, so the three variants are directly comparable.
  early    : (Variant B) BM25 for the agent's query AND for every subquery, candidates merged
             by reciprocal rank fusion (capped at the usual 1000-candidate pool), then
             MiniLM reranks the merged pool against the agent's query.
  stage    : (Variant C) BM25 for the agent's query only (same pool as baseline), then MiniLM
             scores every candidate against the agent's query AND every subquery; scores are
             aggregated (mean by default).

"Subqueries" come from decomposing the ORIGINAL QUESTION once per question, with the same Qwen
model the ReAct agent already loaded (greedy decoding, cached on disk). Questions the LLM
judges single-condition get no subqueries, so every mode then behaves like baseline.

Wiring: BasicRAG builds this class when --decomposition != none, and ReAct_Model.inference
calls prepare_question(question, generator) once per question (see apply_decomposition_patch.py).
"""
import json
import os
import time

import numpy as np

from c5_task_evaluation.src.retrieval_models_local import RerankRetriever, load_docs
from c5_task_evaluation.src.query_decomposition import (
    QueryDecomposer,
    make_vllm_generate_fn,
)

FIRST_STAGE_NUM = 1000  # RerankRetriever._search retrieves 1000 BM25 candidates
LOG_TOP = 20            # passages per search call written to the diagnostic log


class DecompRerankRetriever(RerankRetriever):
    MODES = ("baseline", "early", "stage")

    def __init__(self, config, mode="early"):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        super().__init__(config)
        self.mode = mode
        # RerankRetriever ignores `num` and always cuts at self.topk (= retrieval_topk, default 3).
        # False keeps that behaviour (comparable with --decomposition none);
        # True returns `num` passages, so Recall@10/100/1000 are meaningful.
        self.honor_num = bool(getattr(config, "rerank_honor_num", False))
        self.aggregate = getattr(config, "decomp_aggregate", "mean")
        self.include_query = not getattr(config, "decomp_exclude_query", False)
        self.max_subqueries = int(getattr(config, "decomp_max_subqueries", 5))

        out_dir = getattr(config, "output_dir", ".")
        os.makedirs(out_dir, exist_ok=True)
        self.cache_path = (getattr(config, "decomp_cache", None) or os.path.join(out_dir, "search_decomposition_qwen7b_cache.json"))
        self.log_path = os.path.join(out_dir, f"decomp_search_log.{os.getpid()}.jsonl")

        self.decomposer = None
        self.question = None
        if self.mode != "baseline":
                 self.decomposer = QueryDecomposer(
                        generate_fn=make_vllm_generate_fn(),
                        cache_path=self.cache_path,
                        max_subqueries=self.max_subqueries,
                )
        self.stats = {"bm25_calls": 0, "rerank_pairs": 0, "searches": 0}

    # ---------- per-question decomposition ----------
    def prepare_question(self, question, generator=None):
        """Retain question context for compatibility and logging."""
        self.question = question

    def _decompose_query(self, query):
        """Decompose the current ReAct-generated search query."""
        if self.mode == "baseline":
                return []

        cache_hit = query in self.decomposer.cache
        entry = self.decomposer.decompose(query)

        subs = (
                entry["subqueries"]
                if entry["is_multi_condition"]
                else []
        )

        self._log({
                "event": "decomposition",
                "mode": self.mode,
                "question": self.question,
                "query": query,
                "subqueries": entry["subqueries"],
                "is_multi_condition": entry["is_multi_condition"],
                "parsed_ok": entry["parsed_ok"],
                "raw_output": entry["raw_output"],
                "cache_hit": cache_hit,
                "llm_seconds": (
                0.0 if cache_hit else entry["llm_seconds"]
                ),
        })

        return subs
    # ---------- retrieval pieces ----------
    def _hits(self, query, n):
        self.stats["bm25_calls"] += 1
        return [h.docid for h in self.searcher.search(query, n)[:n]]

    def _fetch(self, docids):
        if not docids:
            return []
        if self.contain_doc:
            return [json.loads(self.searcher.doc(d).raw()) for d in docids]
        return list(load_docs(self.corpus, docids))

    @staticmethod
    def _rrf(rank_lists, pool_size, k=60):
        fused = {}
        for lst in rank_lists:
            for rank, d in enumerate(lst, start=1):
                fused[d] = fused.get(d, 0.0) + 1.0 / (k + rank)
        return sorted(fused, key=fused.get, reverse=True)[:pool_size]

    def _score_matrix(self, queries, docs):
        """MiniLM scores, shape (n_docs, n_queries)."""
        pairs = [(q, d["contents"]) for d in docs for q in queries]
        self.stats["rerank_pairs"] += len(pairs)
        scores = np.asarray(self.cross_encoder.predict(pairs), dtype=float)
        return scores.reshape(len(docs), len(queries))

    @staticmethod
    def _aggregate(matrix, how):
        if how == "mean":
            return matrix.mean(axis=1)
        if how == "min":  # a passage is only as good as its weakest condition
            return matrix.min(axis=1)
        if how == "max":
            return matrix.max(axis=1)
        if how == "sum":
            return matrix.sum(axis=1)
        raise ValueError("decomp_aggregate must be one of: mean, min, max, sum")

    @staticmethod
    def _doc_id(doc):
        for key in ("id", "doc_id", "passage_id", "docid"):
            if doc.get(key) is not None:
                return str(doc[key])
        return str(doc.get("contents", ""))[:40]

    def _log(self, record):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------- main entry point (called by BaseRetriever.search) ----------
    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        t0 = time.time()
        bm25_before, pairs_before = self.stats["bm25_calls"], self.stats["rerank_pairs"]
        self.stats["searches"] += 1
        depth = num if (self.honor_num and num) else self.topk
        subs = self._decompose_query(query)

        if self.mode == "early" and subs:
            bm25_queries = list(dict.fromkeys([query] + subs))
            docids = self._rrf([self._hits(q, FIRST_STAGE_NUM) for q in bm25_queries], FIRST_STAGE_NUM)
            score_queries = [query]
        else:
            docids = self._hits(query, FIRST_STAGE_NUM)
            if self.mode == "stage" and subs:
                score_queries = list(dict.fromkeys(([query] if self.include_query else []) + subs))
            else:
                score_queries = [query]

        docs = self._fetch(docids)
        if not docs:
            return ([], []) if return_score else []

        matrix = self._score_matrix(score_queries, docs)
        final = self._aggregate(matrix, self.aggregate if len(score_queries) > 1 else "mean")
        order = np.argsort(-final, kind="stable")[:depth]
        results = [docs[i] for i in order]
        scores = [float(final[i]) for i in order]

        self._log({
            "event": "search", "mode": self.mode, "qid": qid, "query": query,
            "score_queries": score_queries, "n_candidates": len(docs), "depth": depth,
            "bm25_calls": self.stats["bm25_calls"] - bm25_before,
            "rerank_pairs": self.stats["rerank_pairs"] - pairs_before,
            "seconds": round(time.time() - t0, 3),
            "top": [{"id": self._doc_id(docs[i]), "score": float(final[i]),
                     "sub_scores": [float(x) for x in matrix[i]]} for i in order[:LOG_TOP]],
        })
        return (results, scores) if return_score else results

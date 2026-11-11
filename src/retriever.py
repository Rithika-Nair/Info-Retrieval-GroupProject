
import re
import numpy as np

from datasets import load_from_disk
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


class TRQARetriever:
    def __init__(
        self,
        corpus_path,
        load_reranker=True,
        reranker_checkpoint="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        # Load the sample corpus
        self.documents = list(load_from_disk(corpus_path))

        # Build BM25 index
        tokenized_corpus = [
            self.tokenize(doc["contents"])
            for doc in self.documents
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Load MiniLM cross-encoder
        self.reranker = None
        if load_reranker:
            self.reranker = CrossEncoder(reranker_checkpoint)

        self.max_candidates = 100

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def retrieve_bm25(self, query, top_k=100):
        tokens = self.tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        indices = np.argsort(scores)[::-1][:min(top_k, len(self.documents))]

        return [
            {
                "doc_id": str(self.documents[i]["id"]),
                "title": self.documents[i]["title"],
                "text": self.documents[i]["contents"],
                "score": float(scores[i]),
            }
            for i in indices
        ]

    def retrieve(self, query, top_k=10, method="minilm"):
        method = method.lower()

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if method == "bm25":
            return self.retrieve_bm25(query, top_k)

        if method in ["minilm", "bm25+minilm"]:
            if self.reranker is None:
                raise RuntimeError("MiniLM reranker was not loaded.")

            if top_k > self.max_candidates:
                raise ValueError("MiniLM can return at most 100 passages.")

            # Retrieve the same BM25 top-100 candidate pool
            candidates = self.retrieve_bm25(
                query,
                top_k=self.max_candidates
            )

            if not candidates:
                return []

            pairs = [
                (query, candidate["text"])
                for candidate in candidates
            ]

            rerank_scores = self.reranker.predict(pairs)

            results = []
            for candidate, rerank_score in zip(
                candidates, rerank_scores
            ):
                results.append({
                    **candidate,
                    "bm25_score": candidate["score"],
                    "rerank_score": float(rerank_score),
                    "score": float(rerank_score),
                })

            results.sort(
                key=lambda x: x["rerank_score"],
                reverse=True
            )

            return results[:top_k]

        raise ValueError("method must be 'bm25' or 'minilm'.")

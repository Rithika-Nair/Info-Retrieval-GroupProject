"""
Runs the repo's OWN ReAct implementation against a vLLM server and our group's
retriever.

DESIGN NOTE (this is the "follows the original TRQA methodology" part)
----------------------------------------------------------------------
We do not reimplement ReAct. We subclass the repo's ReAct_Model so that every
piece of its methodology is inherited unchanged:

  * REACT_INSTRUCTION + the six webthink_simple6 few-shot examples
  * the "Thought N: / Action N: / Observation N:" scratchpad format
  * Search / Lookup / Finish action parsing (clean_action,
    extract_action_text, extract_action_type_entity)
  * the retry branch when "Action N:" is missing from the first generation
  * the forced Finish[ fallback at max_iter, with max_new_tokens=32
  * Lookup over self.page built from the retrieved passages
  * temperature 0.7 sampling and max_iter 20 defaults

Only two things are swapped, and both are infrastructure rather than method:

  1. generate_stopping_criteria() returns the raw stop STRINGS instead of a
     HuggingFace StoppingCriteriaList, because vLLM takes stop strings.
  2. BasicRAG.__init__ is bypassed during construction so it does not try to
     load a 15GB model onto a GPU; the generator and retriever are injected
     instead.

Everything else, including the prompt text, is the repo's.
"""

import copy
import json
import types

from c5_task_evaluation.methods import retrieval_augmented_models as ram


# ---------------------------------------------------------------------------
# Retriever adapter
# ---------------------------------------------------------------------------

class RetrieverAdapter:
    """
    Wraps the group's retrieval function in the interface ReAct expects.

    ReAct (via BasicRAG._search_for_step) calls:

        retriever.search(query, qid=qid)                      -> docs
        retriever.search(query, num=K, return_score=True,
                         qid=qid)                             -> (docs, scores)

    and then reads doc['contents'], splitting it as "title\\ntext"
    (see ReAct_Model.retriever_search and utils.passages2string).

    Rithika's retrieve() returns dicts with doc_id / score / title / text, so
    we remap. Field names are parameters in case hers have been renamed in the
    decomposition + RRF version.
    """

    def __init__(self, retrieve_fn, default_num=10, method=None,
                 id_field="doc_id", score_field="score",
                 title_field="title", text_field="text",
                 topk_kwarg="top_k"):
        self.retrieve_fn = retrieve_fn
        self.default_num = default_num
        self.method = method
        self.id_field = id_field
        self.score_field = score_field
        self.title_field = title_field
        self.text_field = text_field
        self.topk_kwarg = topk_kwarg
        self.call_log = []  # every query issued, for trajectory analysis

    def _to_repo_doc(self, hit):
        title = hit.get(self.title_field, "") or ""
        text = hit.get(self.text_field, "") or ""
        return {
            "id": str(hit.get(self.id_field, "")),
            # The repo recovers the title as contents.split("\n")[0], so the
            # title must be the first line and must not itself contain "\n".
            "contents": f"{title}".replace("\n", " ") + "\n" + text,
            "title": title,
        }

    def search(self, query, num=None, return_score=False, qid=None):
        k = int(num or self.default_num)
        kwargs = {self.topk_kwarg: k}
        if self.method is not None:
            kwargs["method"] = self.method
        hits = self.retrieve_fn(query, **kwargs) or []
        self.call_log.append({"qid": qid, "query": query, "k": k,
                              "n_returned": len(hits)})

        docs = [self._to_repo_doc(h) for h in hits]
        if return_score:
            scores = [float(h.get(self.score_field, 0.0) or 0.0) for h in hits]
            return docs, scores
        return docs


# ---------------------------------------------------------------------------
# ReAct subclass
# ---------------------------------------------------------------------------

class ReAct_vLLM(ram.ReAct_Model):
    """ReAct_Model with HuggingFace stopping criteria swapped for stop strings."""

    def generate_stopping_criteria(self, sequences):
        # The parent builds StopOnSequence(sequences, self.generator.tokenizer).
        # vLLM takes the strings directly, and LLMGenerator_vllm reduces the
        # redundant variants itself.
        return list(sequences)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def make_args(max_iter=20, retrieval_topk=3, retrieval_eval_ks=(3, 10, 100, 1000),
              generation_method="deep_research", **extra):
    """
    Minimal args object. Defaults match the repo's argparse defaults so the run
    is comparable to the paper:

      max_iter        20     (run_evalution.py --max_iter default)
      retrieval_topk  3      (passages shown to the LLM per Search)
      retrieval_eval_ks      k values for recall; the deep_research path
                             retrieves max(...) per step for scoring and shows
                             the LLM only the top retrieval_topk

    NOTE: max(retrieval_eval_ks)=1000 means every Search asks the retriever for
    1000 passages. That is what the repo does, but on a small corpus or a slow
    retriever you may want retrieval_eval_ks=(3, 10, 100) instead. Say so in
    the report if you change it.
    """
    ns = types.SimpleNamespace(
        max_iter=max_iter,
        retrieval_topk=retrieval_topk,
        retrieval_eval_ks=list(retrieval_eval_ks),
        generation_method=generation_method,
    )
    for key, value in extra.items():
        setattr(ns, key, value)
    return ns


def build_react_agent(generator, retriever, args=None):
    """
    Build a ReAct agent with an injected generator and retriever.

    BasicRAG.__init__ is what loads a local 15GB model or constructs a BM25 /
    dense retriever from an index directory. We neutralise it for the duration
    of construction so that ReAct_Model.__init__ still runs in full (it is the
    part that builds the instruction, the six few-shot examples and the step
    templates) without any of the loading.
    """
    args = args or make_args()

    original_init = ram.BasicRAG.__init__
    ram.BasicRAG.__init__ = lambda self, device, a: None
    try:
        agent = ReAct_vLLM(device=None, args=args)
    finally:
        ram.BasicRAG.__init__ = original_init

    agent.args = args
    agent.generator = generator
    agent.retriever = retriever
    return agent


# ---------------------------------------------------------------------------
# Trajectory helpers
# ---------------------------------------------------------------------------

# NOTE: trajectory slimming and cross-step ranking are NOT implemented here.
# They come from TRQA's own code via trqa_compat:
#   _reasoning_path_doc_ids_only     docs -> doc_ids, drops ranked_list
#   _interleave_rank_lists_with_dedup  round-robin across steps by rank
#   _deep_research_interleave_and_metrics  the above + entity recall + TREC
# An earlier version of this file had hand-rolled equivalents. They walked the
# steps in first-seen order rather than interleaving by rank, which produced a
# different ranked list and therefore different recall@k. Removed.


def summarise_trajectory(reasoning_path):
    """Counts used for the stagnation analysis: steps, searches, repeats."""
    queries = [s.get("search_query") for s in (reasoning_path or [])
               if s.get("action_type") == "search" and s.get("search_query")]
    lookups = [s for s in (reasoning_path or []) if s.get("action_type") == "lookup"]
    finished = any("prediction" in s for s in (reasoning_path or []))
    return {
        "n_steps": len(reasoning_path or []),
        "n_searches": len(queries),
        "n_unique_searches": len(set(queries)),
        "n_repeated_searches": len(queries) - len(set(queries)),
        "n_lookups": len(lookups),
        "finished_by_action": finished,
    }

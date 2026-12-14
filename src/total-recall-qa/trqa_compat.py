"""
Single import point for TRQA's own evaluation functions.

Everything the evaluation needs already exists in the repo. Rather than
reimplement any of it (and risk silently diverging from the paper), we import
it. If a number we report differs from TRQA's, it is because the inputs
differ, never because the metric code differs.

What we take, and which of our tasks it covers:

  entity recall
    evaluate_entity_retrieval / entity_recall_at_k / load_qrels
    ...reached indirectly through _deep_research_interleave_and_metrics,
       which already calls evaluate_entity_retrieval on the interleaved list.

  cross-step retrieval ranking
    _interleave_rank_lists_with_dedup   round-robin across steps by rank
                                        (every step's rank 1, then every
                                        step's rank 2, ...), de-duplicated by
                                        passage id, first occurrence wins
    _step_to_ranked_list                per-step ranked list, live or reloaded
    _get_passage_id                     id key fallback chain
    _deep_research_interleave_and_metrics
                                        the two above plus entity recall plus
                                        TREC lines, exactly as run_evalution
                                        does it for deep_research

  query loading and answer scoring
    load_dataset                        qid = data['qid'] or data['id']
    get_existing_results                resume by qid
    soft_exact_match                    EM and the six soft tolerances
    clean_prediction_for_numeric / clean_gold_for_numeric
    _get_soft_match_value               tolerance-key variants (1.0 vs "1.0")
    aggregate_generation_metrics_from_file

  batch execution
    _merge_rank_files                   merge .rank0/.rank1/... jsonl shards
    _merge_trec_rank_files_sorted       merge TREC shards, re-sorted by qid+rank

Importing run_evalution is safe: its only module-level side effect is a
sys.path.insert, and main() sits behind an `if __name__ == "__main__"` guard.
"""

import sys

_IMPORT_HELP = (
    "Could not import TRQA's evaluation code.\n"
    "Run from the total-recall-qa repo root, or put it on PYTHONPATH:\n"
    "    export PYTHONPATH=/path/to/total-recall-qa:$PYTHONPATH\n"
    "We deliberately do not substitute our own implementations, because the\n"
    "numbers would stop being comparable to the paper."
)

try:
    from c5_task_evaluation.run_evalution import (  # noqa: F401
        load_dataset,
        get_existing_results,
        aggregate_generation_metrics_from_file,
        aggregate_retrieval_metrics_from_file,
        _get_soft_match_value,
        _get_passage_id,
        _reasoning_path_doc_ids_only,
        _interleave_rank_lists_with_dedup,
        _step_to_ranked_list,
        _deep_research_interleave_and_metrics,
        _merge_rank_files,
        _merge_trec_rank_files_sorted,
    )
    from c5_task_evaluation.metrics.generation_eval_metrics import (  # noqa: F401
        soft_exact_match,
        clean_prediction_for_numeric,
        clean_gold_for_numeric,
    )
    from c5_task_evaluation.metrics.retrieval_eval_metrics import (  # noqa: F401
        load_qrels,
        evaluate_entity_retrieval,
        entity_recall_at_k,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"{_IMPORT_HELP}\n\nOriginal error: {exc}")


# run_evalution.py line 331 and 768; keep in sync if the repo changes them.
TOLERANCE_PERCENTAGES = [1.0, 5.0, 10.0, 20.0, 50.0, 90.0]


def extract_query(sample):
    """
    Field precedence copied from run_evalution.py's _generation_worker:
        sample.get('total_recall_query', sample.get('query', sample.get('question', '')))
    """
    return sample.get('total_recall_query',
                      sample.get('query', sample.get('question', '')))


def extract_gold_answer(sample):
    """
    Also from _generation_worker: total_recall_answer wins; otherwise answer,
    unwrapping {'value': ...}; otherwise empty string.
    """
    if 'total_recall_answer' in sample:
        return str(sample['total_recall_answer'])
    if 'answer' in sample:
        answer = sample['answer']
        return str(answer.get('value', '')) if isinstance(answer, dict) else str(answer)
    return ''


# Keys run_evalution.py copies through from the input sample onto the result.
PASSTHROUGH_KEYS = ('file_id', 'original_query', 'aggregation_function')


def score_answer(prediction, gt_answer):
    """
    Exact replica of the scoring block in _generation_worker: the six soft
    tolerances, then exact match, then the cleaned forms.
    """
    soft_matches = {}
    for pct in TOLERANCE_PERCENTAGES:
        soft_matches[pct] = soft_exact_match(
            prediction, gt_answer, decimals=3, tolerance_pct=pct)['soft_match']
    exact_match = soft_exact_match(
        prediction, gt_answer, decimals=3, tolerance_pct=None)['exact_match']
    return {
        "gt_answer_cleaned": clean_gold_for_numeric(gt_answer, decimals=2),
        "prediction_cleaned": clean_prediction_for_numeric(prediction),
        "exact_match": float(1 if exact_match else 0),
        "soft_matches": soft_matches,
    }


def self_check(verbose=True):
    """
    Confirms the imported pieces behave as the runner assumes. Cheap enough to
    run at the start of every evaluation.
    """
    problems = []

    if extract_query({"question": "q"}) != "q":
        problems.append("extract_query: question fallback")
    if extract_query({"query": "a", "question": "b"}) != "a":
        problems.append("extract_query: query should beat question")
    if extract_gold_answer({"answer": {"value": 5}}) != "5":
        problems.append("extract_gold_answer: dict unwrap")
    if extract_gold_answer({"answer": 3}) != "3":
        problems.append("extract_gold_answer: scalar")

    scored = score_answer("5", "5")
    if scored["exact_match"] != 1.0:
        problems.append("score_answer: exact match on identical values")
    if set(scored["soft_matches"]) != set(TOLERANCE_PERCENTAGES):
        problems.append("score_answer: tolerance keys")

    # Interleaving: two steps, rank 1 of each before rank 2 of each, dedup.
    step_a = [({"id": "A1"}, 3.0), ({"id": "SHARED"}, 2.0)]
    step_b = [({"id": "B1"}, 2.5), ({"id": "SHARED"}, 1.0)]
    order = [row[0] for row in
             _interleave_rank_lists_with_dedup([step_a, step_b], _get_passage_id)]
    if order != ["A1", "B1", "SHARED"]:
        problems.append(f"interleave order: got {order}")

    if _get_passage_id({"doc_id": "X"}) != "X":
        problems.append("_get_passage_id: doc_id fallback")

    if verbose:
        if problems:
            print("trqa_compat self-check FAILED:")
            for item in problems:
                print("  -", item)
        else:
            print("trqa_compat self-check OK "
                  f"(python {sys.version_info.major}.{sys.version_info.minor})")
    return problems


if __name__ == "__main__":
    sys.exit(1 if self_check() else 0)

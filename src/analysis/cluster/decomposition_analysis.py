import os
import json
from pathlib import Path
from collections import Counter
from statistics import mean, median

root = Path(os.environ["COURSE"]) / "phase1"
results_root = root / "results/react_main"
analysis_root = root / "analysis"

def pct(a, b):
    return 100 * a / b if b else 0

def load_jsonl(path):
    with path.open() as f:
        return [json.loads(l) for l in f if l.strip()]

for dataset in ["wiki1", "ecommerce"]:
    folder = results_root / dataset / "early"

    early = load_jsonl(
        folder / "evaluation_results_per_query_metrics.jsonl"
    )
    baseline = load_jsonl(
        results_root / dataset / "baseline"
        / "evaluation_results_per_query_metrics.jsonl"
    )

    decomps = []
    searches = []
    pairs = []

    # Match decomposition and retrieval events within each log
    for log in sorted(folder.glob("decomp_search_log*.jsonl")):
        records = load_jsonl(log)

        assert len(records) % 2 == 0, log.name

        for i in range(0, len(records), 2):
            d, s = records[i:i+2]

            assert d["event"] == "decomposition", log.name
            assert s["event"] == "search", log.name
            assert d["query"] == s["query"], log.name

            decomps.append(d)
            searches.append(s)
            pairs.append((d, s))

    # Verify per-question coverage
    observed = Counter(s["qid"] for s in searches)
    expected = Counter({
        r["qid"]: r["n_searches"]
        for r in early if r["n_searches"] > 0
    })

    assert observed == expected, "Search coverage mismatch"

    n = len(searches)
    nq = len(early)

    multi = [d for d in decomps if d["is_multi_condition"]]
    parsed = [d for d in decomps if d["parsed_ok"]]
    hits = [d for d in decomps if d["cache_hit"]]
    misses = [d for d in decomps if not d["cache_hit"]]

    affected = {
        s["qid"] for d, s in pairs
        if d["is_multi_condition"]
    }

    expanded = [s for s in searches if s["bm25_calls"] > 1]

    bm25_total = sum(s["bm25_calls"] for s in searches)
    baseline_searches = sum(r["n_searches"] for r in baseline)

    # Count LLM time only for uncached calls
    llm_time = sum(d["llm_seconds"] for d in misses)
    search_time = sum(s["seconds"] for s in searches)

    baseline_time = mean(r["seconds"] for r in baseline)
    early_time = mean(r["seconds"] for r in early)

    stats = {
        "questions": nq,
        "questions_with_search": len(observed),
        "questions_with_decomposition": len(affected),
        "questions_with_decomposition_pct": pct(len(affected), nq),
        "questions_with_search_decomposed_pct": pct(
            len(affected), len(observed)
        ),

        "total_searches": n,
        "multi_condition_searches": len(multi),
        "multi_condition_pct": pct(len(multi), n),
        "single_condition_searches": n - len(multi),
        "expanded_searches": len(expanded),
        "expanded_searches_pct": pct(len(expanded), n),

        "parse_success": len(parsed),
        "parse_success_pct": pct(len(parsed), n),
        "parse_failures": n - len(parsed),

        "cache_hits": len(hits),
        "cache_hit_pct": pct(len(hits), n),
        "llm_calls": len(misses),

        "mean_subqueries_all": mean(
            len(d["subqueries"]) for d in decomps
        ),
        "mean_subqueries_multi": mean(
            len(d["subqueries"]) for d in multi
        ) if multi else 0,
        "subquery_distribution": dict(sorted(Counter(
            len(d["subqueries"]) for d in decomps
        ).items())),

        "baseline_bm25_calls_estimated": baseline_searches,
        "early_bm25_calls": bm25_total,
        "additional_bm25_calls_same_trajectory": bm25_total - n,
        "bm25_calls_per_search": bm25_total / n,
        "bm25_overhead_pct_same_trajectory": pct(bm25_total - n, n),

        "total_rerank_pairs": sum(s["rerank_pairs"] for s in searches),
        "mean_rerank_pairs_per_search": mean(
            s["rerank_pairs"] for s in searches
        ),
        "mean_candidates": mean(s["n_candidates"] for s in searches),
        "searches_below_depth_1000": sum(
            s["depth"] < 1000 for s in searches
        ),

        "total_decomposition_seconds_uncached": llm_time,
        "mean_llm_seconds_per_uncached_call": (
            llm_time / len(misses) if misses else 0
        ),
        "mean_decomposition_seconds_per_search": llm_time / n,
        "mean_decomposition_seconds_per_question": llm_time / nq,

        "total_logged_search_seconds": search_time,
        "mean_logged_search_seconds": search_time / n,
        "median_logged_search_seconds": median(
            s["seconds"] for s in searches
        ),

        "baseline_seconds_per_question": baseline_time,
        "early_seconds_per_question": early_time,
        "runtime_difference_seconds": early_time - baseline_time,
        "runtime_difference_pct": pct(
            early_time - baseline_time, baseline_time
        )
    }

    out = analysis_root / dataset / "decomposition_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))

    print(f"\n===== {dataset.upper()} =====")
    for k, v in stats.items():
        print(f"{k:<48}: {v:.4f}" if isinstance(v, float)
              else f"{k:<48}: {v}")

    print("\nSaved:", out)

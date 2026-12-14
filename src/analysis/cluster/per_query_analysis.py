import os
import json
import csv
from pathlib import Path
from collections import Counter
from statistics import mean

root = Path(os.environ["COURSE"]) / "phase1"
results_root = root / "results/react_main"

def load_jsonl(path):
    with path.open() as f:
        return [json.loads(l) for l in f if l.strip()]

def outcome(delta, tol=1e-10):
    if delta > tol:
        return "improved"
    if delta < -tol:
        return "deteriorated"
    return "unchanged"

for dataset in ["wiki1", "ecommerce"]:
    folder = results_root / dataset

    baseline = {
        r["qid"]: r for r in load_jsonl(
            folder / "baseline"
            / "evaluation_results_per_query_metrics.jsonl"
        )
    }

    early = {
        r["qid"]: r for r in load_jsonl(
            folder / "early"
            / "evaluation_results_per_query_metrics.jsonl"
        )
    }

    assert baseline.keys() == early.keys()

    decomp_counts = Counter()
    subquery_counts = Counter()

    for log in sorted(
        (folder / "early").glob("decomp_search_log*.jsonl")
    ):
        records = load_jsonl(log)

        for i in range(0, len(records), 2):
            d, s = records[i:i+2]

            assert d["event"] == "decomposition"
            assert s["event"] == "search"
            assert d["query"] == s["query"]

            if d["is_multi_condition"]:
                decomp_counts[s["qid"]] += 1
                subquery_counts[s["qid"]] += len(d["subqueries"])

    rows = []

    for qid, b in baseline.items():
        e = early[qid]

        row = {
            "qid": qid,
            "question": b["query"],
            "gold_answer": b["gt_answer"],
            "baseline_prediction": b["prediction"],
            "early_prediction": e["prediction"],
            "baseline_searches": b["n_searches"],
            "early_searches": e["n_searches"],
            "decomposed_searches": decomp_counts[qid],
            "generated_subqueries": subquery_counts[qid],
            "decomposition_fraction": (
                decomp_counts[qid] / e["n_searches"]
                if e["n_searches"] else 0
            )
        }

        metrics = {
            "em": (
                int(b["exact_match"]),
                int(e["exact_match"])
            )
        }

        for t in [1, 5, 10, 20, 50, 90]:
            key = str(float(t))
            metrics[f"sm{t}"] = (
                int(b["soft_matches"][key]),
                int(e["soft_matches"][key])
            )

        for k in [3, 10, 100, 1000]:
            key = f"entity_recall@{k}"
            metrics[f"recall{k}"] = (
                b.get(key, 0.0),
                e.get(key, 0.0)
            )

        for metric, (bv, ev) in metrics.items():
            row[f"baseline_{metric}"] = bv
            row[f"early_{metric}"] = ev
            row[f"delta_{metric}"] = ev - bv
            row[f"outcome_{metric}"] = outcome(ev - bv)

        rows.append(row)

    summary = {}

    print(f"\n===== {dataset.upper()} =====")
    print(f"Paired questions: {len(rows)}\n")

    print(f"{'Metric':<15} {'Improved':>10} "
          f"{'Unchanged':>10} {'Worse':>10}")
    print("-" * 50)

    for metric in metrics:
        counts = Counter(
            r[f"outcome_{metric}"] for r in rows
        )

        summary[metric] = {
            "improved": counts["improved"],
            "unchanged": counts["unchanged"],
            "deteriorated": counts["deteriorated"],
            "mean_delta": mean(
                r[f"delta_{metric}"] for r in rows
            )
        }

        print(
            f"{metric:<15} "
            f"{counts['improved']:>10} "
            f"{counts['unchanged']:>10} "
            f"{counts['deteriorated']:>10}"
        )

    out = root / "analysis" / dataset

    with (out / "per_query_analysis.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (out / "per_query_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nSaved:", out / "per_query_analysis.csv")
    print("Saved:", out / "per_query_summary.json")

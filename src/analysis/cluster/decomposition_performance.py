import os
import csv
import json
from pathlib import Path
from statistics import mean

root = Path(os.environ["COURSE"]) / "phase1/analysis"

for dataset in ["wiki1", "ecommerce"]:
    with (root / dataset / "per_query_analysis.csv").open() as f:
        rows = list(csv.DictReader(f))

    groups = {
        "No searches": [],
        "Searches, no decomposition": [],
        "One decomposed search": [],
        "Two or more decomposed searches": []
    }

    for r in rows:
        n = int(r["decomposed_searches"])

        if int(r["early_searches"]) == 0:
            group = "No searches"
        elif n == 0:
            group = "Searches, no decomposition"
        elif n == 1:
            group = "One decomposed search"
        else:
            group = "Two or more decomposed searches"

        groups[group].append(r)

    summary = {}

    print(f"\n===== {dataset.upper()} =====")

    for group, items in groups.items():
        if not items:
            continue

        stats = {"n": len(items)}

        print(f"\n{group} (n={len(items)})")

        for metric in [
            "em", "sm20", "sm50", "sm90",
            "recall3", "recall10", "recall100", "recall1000"
        ]:
            b = mean(float(r[f"baseline_{metric}"]) for r in items)
            e = mean(float(r[f"early_{metric}"]) for r in items)

            stats[metric] = {
                "baseline": b,
                "early": e,
                "delta": e - b
            }

            print(
                f"{metric:<12} "
                f"B={100*b:6.2f}%  "
                f"E={100*e:6.2f}%  "
                f"Delta={100*(e-b):+6.2f} pp"
            )

        summary[group] = stats

    # Cross-tabulate retrieval and answer changes
    print("\nRetrieval@1000 vs answer accuracy (SM20)")
    print(f"{'Retrieval':<16} {'Better':>8} {'Same':>8} {'Worse':>8}")

    cross = {}

    for retrieval in ["improved", "unchanged", "deteriorated"]:
        subset = [
            r for r in rows
            if r["outcome_recall1000"] == retrieval
        ]

        counts = {
            answer: sum(
                r["outcome_sm20"] == answer for r in subset
            )
            for answer in ["improved", "unchanged", "deteriorated"]
        }

        cross[retrieval] = counts

        print(
            f"{retrieval:<16} "
            f"{counts['improved']:>8} "
            f"{counts['unchanged']:>8} "
            f"{counts['deteriorated']:>8}"
        )

    output = {
        "decomposition_groups": summary,
        "recall1000_vs_sm20": cross
    }

    out = root / dataset / "decomposition_performance.json"
    out.write_text(json.dumps(output, indent=2))
    print("\nSaved:", out)

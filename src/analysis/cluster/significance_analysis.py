import os
import json
import csv
import math
from pathlib import Path

root = Path(os.environ["COURSE"]) / "phase1/analysis"
alpha = 0.05

for dataset in ["wiki1", "ecommerce"]:
    folder = root / dataset
    data = json.loads(
        (folder / "paired_comparison.json").read_text()
    )

    rows = []

    for r in data["rows"]:
        continuous = r["kind"] == "continuous"
        p = r.get("p_ttest") if continuous else r["p"]

        if p is None or not math.isfinite(p):
            raise ValueError(f"Invalid p-value: {r['metric']}")

        rows.append({
            **r,
            "primary_test": (
                "Paired t-test" if continuous
                else "Exact McNemar"
            ),
            "p_raw": p
        })

    # Holm correction
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_raw"])

    running_max = 0.0

    for rank, i in enumerate(order):
        adjusted = min(1.0, (m - rank) * rows[i]["p_raw"])
        running_max = max(running_max, adjusted)
        rows[i]["p_holm"] = running_max

    for r in rows:
        r["significant_raw"] = r["p_raw"] < alpha
        r["significant_holm"] = r["p_holm"] < alpha

    # Save JSON with original metrics retained
    output = {
        **data,
        "alpha": alpha,
        "correction": "Holm",
        "correction_family": "All 18 metrics within dataset",
        "rows": rows
    }

    (folder / "significance_final.json").write_text(
        json.dumps(output, indent=2)
    )

    # Save CSV
    fields = list(dict.fromkeys(
        key for r in rows for key in r
    ))

    with (folder / "significance_final.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n===== {dataset.upper()} =====")
    print(f"Paired questions: {data['n_paired']}")
    print(f"Tests: {m}\n")

    print(f"{'Metric':<25} {'Raw p':>10} {'Holm p':>10} {'Sig.':>6}")
    print("-" * 55)

    for r in rows:
        sig = (
            "**" if r["significant_holm"]
            else "*" if r["significant_raw"]
            else "-"
        )

        print(
            f"{r['metric']:<25} "
            f"{r['p_raw']:>10.6f} "
            f"{r['p_holm']:>10.6f} "
            f"{sig:>6}"
        )

    print("\nSignificant before correction:",
          sum(r["significant_raw"] for r in rows))
    print("Significant after correction:",
          sum(r["significant_holm"] for r in rows))
    print("Saved:", folder / "significance_final.json")
    print("Saved:", folder / "significance_final.csv")
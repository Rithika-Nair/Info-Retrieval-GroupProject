import os
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

root = Path(os.environ["COURSE"]) / "phase1"

for dataset in ["wiki1", "ecommerce"]:
    folder = root / "analysis" / dataset

    with (folder / "per_query_analysis.csv").open() as f:
        rows = list(csv.DictReader(f))

    logs = defaultdict(list)

    for path in sorted(
        (root / "results/react_main" / dataset / "early")
        .glob("decomp_search_log*.jsonl")
    ):
        with path.open() as f:
            records = [
                json.loads(l) for l in f if l.strip()
            ]

        for i in range(0, len(records), 2):
            d, s = records[i:i+2]

            logs[s["qid"]].append({
                "query": d["query"],
                "subqueries": d["subqueries"],
                "decomposed": d["is_multi_condition"]
            })

    print(f"\n===== {dataset.upper()} =====")

    # Search behaviour transitions
    transitions = Counter(
        (
            int(r["baseline_searches"]) > 0,
            int(r["early_searches"]) > 0
        )
        for r in rows
    )

    print("\nSearch behaviour transitions:")

    for (b, e), n in sorted(transitions.items()):
        print(f"Baseline search={b}, Early search={e}: {n}")

    exposed = [
        r for r in rows
        if int(r["decomposed_searches"]) > 0
    ]

    categories = {
        "Retrieval and answer improved": [
            r for r in exposed
            if float(r["delta_recall1000"]) > 1e-10
            and float(r["delta_sm20"]) > 0
        ],
        "Retrieval improved but answer deteriorated": [
            r for r in exposed
            if float(r["delta_recall1000"]) > 1e-10
            and float(r["delta_sm20"]) < 0
        ],
        "Largest retrieval improvement": sorted(
            [
                r for r in exposed
                if float(r["delta_recall1000"]) > 1e-10
            ],
            key=lambda r: float(r["delta_recall1000"]),
            reverse=True
        ),
        "Largest retrieval deterioration": sorted(
            [
                r for r in exposed
                if float(r["delta_recall1000"]) < -1e-10
            ],
            key=lambda r: float(r["delta_recall1000"])
        )
    }

    output = {
        "search_transitions": {
            f"baseline_{b}_early_{e}": n
            for (b, e), n in transitions.items()
        },
        "examples": {}
    }

    for category, candidates in categories.items():
        print(f"\n--- {category} ---")
        print("Matching questions:", len(candidates))

        examples = []

        for r in candidates[:2]:
            example = {
                "qid": r["qid"],
                "question": r["question"],
                "gold": r["gold_answer"],
                "baseline_prediction": r["baseline_prediction"],
                "early_prediction": r["early_prediction"],
                "baseline_recall1000": float(
                    r["baseline_recall1000"]
                ),
                "early_recall1000": float(
                    r["early_recall1000"]
                ),
                "baseline_sm20": int(r["baseline_sm20"]),
                "early_sm20": int(r["early_sm20"]),
                "searches": logs[r["qid"]]
            }

            examples.append(example)
            print(json.dumps(example, indent=2))

        output["examples"][category] = examples

    out = folder / "qualitative_examples.json"
    out.write_text(json.dumps(output, indent=2))

    print("\nSaved:", out)


import argparse
import json
import math
import os
from pathlib import Path
from collections import Counter


def load_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_variant(root, dataset, variant, expected_ids):
    result_dir = root / "results/react_main" / dataset / variant

    files = sorted(result_dir.glob(
        "evaluation_results_per_query_metrics.jsonl.rank*"
    ))

    records = []

    print(f"\n===== {dataset.upper()} / {variant.upper()} =====")

    for path in files:
        shard_records = load_jsonl(path)
        records.extend(shard_records)
        print(f"{path.name}: {len(shard_records)} records")

    # 1. Query coverage
    counts = Counter(str(r["qid"]) for r in records)
    observed_ids = set(counts)

    missing = expected_ids - observed_ids
    unexpected = observed_ids - expected_ids
    duplicates = {qid: n for qid, n in counts.items() if n > 1}

    print("\n--- Query coverage ---")
    print("Expected queries:", len(expected_ids))
    print("Saved records:", len(records))
    print("Unique queries:", len(observed_ids))
    print("Missing queries:", len(missing))
    print("Unexpected queries:", len(unexpected))
    print("Duplicate queries:", len(duplicates))

    if missing:
        print("Missing IDs:", sorted(missing)[:10])
    if unexpected:
        print("Unexpected IDs:", sorted(unexpected)[:10])
    if duplicates:
        print("Duplicate IDs:", duplicates)

    # 2. Metric integrity
    bounded_metrics = [
        "exact_match",
        "entity_recall@3",
        "entity_recall@10",
        "entity_recall@100",
        "entity_recall@1000",
        "entity_recall",
    ]

    tolerances = ["1.0", "5.0", "10.0", "20.0", "50.0", "90.0"]

    required_fields = bounded_metrics + [
        "soft_matches",
        "reasoning_path",
        "n_steps",
        "n_searches",
        "n_unique_searches",
        "n_repeated_searches",
        "n_lookups",
        "finished_by_action",
        "min_step_depth",
        "max_step_depth",
        "seconds",
    ]

    missing_fields = []
    invalid_metrics = []

    for r in records:
        qid = r["qid"]

        optional_fields = set()

        if r.get("n_searches") == 0:
            optional_fields = {
                "entity_recall@3",
                "entity_recall@10",
                "entity_recall@100",
                "entity_recall@1000",
                "entity_recall",
                "min_step_depth",
                "max_step_depth",
            }

        for field in required_fields:
            if field not in r and field not in optional_fields:
                missing_fields.append((qid, field))

        for metric in bounded_metrics:
            if metric in optional_fields and metric not in r:
                continue

            value = r.get(metric)

            if (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                invalid_metrics.append((qid, metric, value))

        soft = r.get("soft_matches", {})

        for tolerance in tolerances:
            if not isinstance(soft.get(tolerance), bool):
                invalid_metrics.append(
                    (qid, f"soft_match@{tolerance}", soft.get(tolerance))
                )

        seconds = r.get("seconds")

        if (
            not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            invalid_metrics.append((qid, "seconds", seconds))

    print("\n--- Metric integrity ---")
    print("Missing fields:", len(missing_fields))
    print("Invalid metrics:", len(invalid_metrics))

    if missing_fields:
        print("Examples:", missing_fields[:10])
    if invalid_metrics:
        print("Examples:", invalid_metrics[:10])

    # 3. Retrieval depth
    search_records = [
        r for r in records if r.get("n_searches", 0) > 0
    ]

    depth_counts = Counter(
        (r.get("min_step_depth"), r.get("max_step_depth"))
        for r in search_records
    )

    print("\n--- Retrieval depth ---")
    print("Questions with searches:", len(search_records))
    print("Questions without searches:", len(records) - len(search_records))

    for (min_depth, max_depth), count in depth_counts.items():
        print(f"Min={min_depth}, Max={max_depth}: {count} questions")

    # 4. Infrastructure failures
    failure_files = sorted(
        result_dir.glob("infrastructure_failures.jsonl.rank*")
    )

    failures = [
        r for path in failure_files for r in load_jsonl(path)
    ]

    unresolved = {
        str(r["qid"]) for r in failures
        if str(r["qid"]) not in observed_ids
    }

    print("\n--- Infrastructure failures ---")
    print("Logged failure records:", len(failures))
    print("Unresolved failed queries:", len(unresolved))

    # 5. Overall validation
    valid = (
        bool(records)
        and not missing
        and not unexpected
        and not duplicates
        and not missing_fields
        and not invalid_metrics
        and not unresolved
    )

    print("\nValidation:", "PASS" if valid else "FAIL")

    return observed_ids, valid


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["wiki1", "ecommerce"],
    )

    args = parser.parse_args()

    root = Path(os.environ["COURSE"]) / "phase1"

    queries = load_jsonl(
        root / "data" / args.dataset / "validation_queries.jsonl"
    )

    expected_ids = {str(r["id"]) for r in queries}

    if len(expected_ids) != len(queries):
        raise ValueError("Duplicate IDs in validation dataset")

    baseline_ids, baseline_valid = validate_variant(
        root, args.dataset, "baseline", expected_ids
    )

    early_ids, early_valid = validate_variant(
        root, args.dataset, "early", expected_ids
    )

    print("\n===== PAIRED COVERAGE =====")
    print("Shared queries:", len(baseline_ids & early_ids))
    print("Baseline-only queries:", len(baseline_ids - early_ids))
    print("Early-only queries:", len(early_ids - baseline_ids))
    print("Identical query sets:", baseline_ids == early_ids)

    passed = (
        baseline_valid
        and early_valid
        and baseline_ids == early_ids
    )

    print("\nOVERALL:", "PASS" if passed else "FAIL")

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

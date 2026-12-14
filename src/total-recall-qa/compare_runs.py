#!/usr/bin/env python3
"""
Paired comparison of two runs: baseline ReAct vs early fusion.

Reads each run's evaluation_results_per_query_metrics.jsonl, pairs the two on
qid, and reports:

  exact match, soft match at the six tolerances   McNemar exact test
  entity recall@k                                 paired test
  search repetitions, steps, runtime              paired test

Both runs must be scored by run_react_eval.py so the fields line up.

WHICH TEST, AND WHY
-------------------
The TRQA paper uses McNemar for the deep research agents (Table 5: "McNemar
test (p<0.05) compared to E5 & Qwen2.5-7B") and a t-test for retrieval
(Table 4). We follow that split:

  binary, paired    -> McNemar, exact binomial version rather than the
                       chi-square approximation, which is unreliable when
                       b + c is small. With 10 to 169 queries it usually is.
  continuous, paired -> paired t-test when scipy is available, plus a sign-flip
                       permutation test that needs no dependencies and makes no
                       normality assumption. They are reported together; if
                       they disagree, trust the permutation test.

Only queries present in BOTH runs are compared, because a paired test on
different query sets is meaningless. Any non-overlap is reported.

USAGE
  python compare_runs.py --baseline runs/react_base --system runs/react_fusion
  python compare_runs.py --baseline A --system B --markdown table.md
"""

import argparse
import json
import math
import random
from pathlib import Path

try:
    from scipy import stats as _scipy_stats
except ImportError:
    _scipy_stats = None

RESULTS_NAME = "evaluation_results_per_query_metrics.jsonl"
TOLERANCES = [1.0, 5.0, 10.0, 20.0, 50.0, 90.0]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mcnemar_exact(b, c):
    """
    Two-sided exact McNemar.

    b = baseline correct and system wrong
    c = baseline wrong and system correct
    Ties (both right, both wrong) carry no information and are excluded, which
    is what makes this a paired test.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def permutation_test(diffs, n_iter=20000, seed=42):
    """
    Sign-flip permutation test on paired differences. Under the null, the sign
    of each difference is arbitrary, so we flip signs at random and ask how
    often the mean is at least as extreme as the one observed.
    """
    diffs = [d for d in diffs if d is not None]
    if not diffs or all(d == 0 for d in diffs):
        return 1.0
    observed = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_iter):
        total = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(total / len(diffs)) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_iter + 1)


def paired_t_test(diffs):
    """Paired t-test via scipy when present, else None."""
    diffs = [d for d in diffs if d is not None]
    if _scipy_stats is None or len(diffs) < 2:
        return None
    if all(d == 0 for d in diffs):
        return 1.0
    return float(_scipy_stats.ttest_1samp(diffs, 0.0).pvalue)


def bootstrap_ci(diffs, n_iter=10000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for the mean paired difference."""
    diffs = [d for d in diffs if d is not None]
    if len(diffs) < 2:
        return (None, None)
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_iter):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_iter)]
    hi = means[min(n_iter - 1, int((1 - alpha / 2) * n_iter))]
    return (lo, hi)


def stars(p):
    if p is None:
        return "   "
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "** "
    if p < 0.05:
        return "*  "
    return "   "


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(path):
    path = Path(path)
    if path.is_dir():
        path = path / RESULTS_NAME
    if not path.exists():
        raise SystemExit(f"not found: {path}")
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                rows[record["qid"]] = record
    return rows


def soft_value(record, pct):
    """soft_matches keys survive JSON as strings; accept either form."""
    soft = record.get("soft_matches") or {}
    for key in (pct, str(pct), int(pct) if float(pct).is_integer() else pct,
                str(int(pct)) if float(pct).is_integer() else pct):
        if key in soft:
            return bool(soft[key])
    return None


def entity_recall_ks(rows):
    ks = set()
    for record in rows.values():
        for key in record:
            if key.startswith("entity_recall@"):
                try:
                    ks.add(int(key.split("@")[1]))
                except ValueError:
                    pass
    return sorted(ks)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare_binary(label, base, syst, qids, getter):
    b = c = both = neither = 0
    for qid in qids:
        x, y = getter(base[qid]), getter(syst[qid])
        if x is None or y is None:
            continue
        if x and not y:
            b += 1
        elif y and not x:
            c += 1
        elif x and y:
            both += 1
        else:
            neither += 1
    n = both + neither + b + c
    base_rate = (both + b) / n if n else 0.0
    syst_rate = (both + c) / n if n else 0.0
    p = mcnemar_exact(b, c)
    return {
        "metric": label, "kind": "binary", "n": n,
        "baseline": base_rate, "system": syst_rate,
        "delta": syst_rate - base_rate,
        "baseline_only": b, "system_only": c,
        "test": "mcnemar_exact", "p": p,
    }


def compare_continuous(label, base, syst, qids, getter, lower_is_better=False):
    diffs, base_vals, syst_vals = [], [], []
    for qid in qids:
        x, y = getter(base[qid]), getter(syst[qid])
        if x is None or y is None:
            continue
        base_vals.append(x)
        syst_vals.append(y)
        diffs.append(y - x)
    if not diffs:
        return None
    lo, hi = bootstrap_ci(diffs)
    return {
        "metric": label, "kind": "continuous", "n": len(diffs),
        "baseline": sum(base_vals) / len(base_vals),
        "system": sum(syst_vals) / len(syst_vals),
        "delta": sum(diffs) / len(diffs),
        "ci95": [lo, hi],
        "test": "permutation(sign-flip)",
        "p": permutation_test(diffs),
        "p_ttest": paired_t_test(diffs),
        "lower_is_better": lower_is_better,
    }


def build_rows(base, syst, qids):
    rows = [compare_binary("exact match", base, syst, qids,
                           lambda r: bool(r.get("exact_match")))]
    for pct in TOLERANCES:
        rows.append(compare_binary(f"soft match {pct:g}%", base, syst, qids,
                                   lambda r, p=pct: soft_value(r, p)))

    for k in sorted(set(entity_recall_ks(base)) & set(entity_recall_ks(syst))):
        rows.append(compare_continuous(
            f"entity recall@{k}", base, syst, qids,
            lambda r, k=k: r.get(f"entity_recall@{k}", 0.0)))

    for label, key, lower in [
        ("searches per query", "n_searches", False),
        ("repeated searches", "n_repeated_searches", True),
        ("unique searches", "n_unique_searches", False),
        ("steps per query", "n_steps", False),
        ("lookups per query", "n_lookups", False),
        ("seconds per query", "seconds", True),
    ]:
        row = compare_continuous(label, base, syst, qids,
                                 lambda r, key=key: r.get(key),
                                 lower_is_better=lower)
        if row:
            rows.append(row)

    finished = compare_binary("finished by Finish", base, syst, qids,
                              lambda r: bool(r.get("finished_by_action")))
    rows.append(finished)
    return [r for r in rows if r]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def fmt(value, kind):
    if value is None:
        return "-"
    return f"{value * 100:6.2f}" if kind == "binary" else f"{value:6.2f}"


def print_table(rows, base_name, syst_name, n_pairs):
    width = max(len(r["metric"]) for r in rows) + 2
    print("\n" + "=" * (width + 46))
    print(f"{'metric':<{width}}{base_name:>10}{syst_name:>10}"
          f"{'delta':>10}{'p':>10}   ")
    print("-" * (width + 46))
    for row in rows:
        marker = stars(row["p"])
        print(f"{row['metric']:<{width}}"
              f"{fmt(row['baseline'], row['kind']):>10}"
              f"{fmt(row['system'], row['kind']):>10}"
              f"{fmt(row['delta'], row['kind']):>10}"
              f"{row['p']:>10.4f} {marker}")
    print("=" * (width + 46))
    print(f"{n_pairs} paired queries   "
          "* p<0.05  ** p<0.01  *** p<0.001")
    print("binary metrics: exact McNemar. continuous: sign-flip permutation.")
    if _scipy_stats is None:
        print("scipy not installed, so no paired t-test column "
              "(the permutation test does not need it).")


def write_markdown(rows, path, base_name, syst_name, n_pairs):
    lines = [
        f"# {base_name} vs {syst_name}",
        "",
        f"{n_pairs} paired queries. Binary metrics use an exact McNemar test; "
        "continuous metrics use a sign-flip permutation test.",
        "",
        f"| metric | {base_name} | {syst_name} | delta | p |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        suffix = "%" if row["kind"] == "binary" else ""
        lines.append(
            f"| {row['metric']} "
            f"| {fmt(row['baseline'], row['kind']).strip()}{suffix} "
            f"| {fmt(row['system'], row['kind']).strip()}{suffix} "
            f"| {fmt(row['delta'], row['kind']).strip()}{suffix} "
            f"| {row['p']:.4f}{stars(row['p']).strip()} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"markdown -> {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True,
                        help="run directory or jsonl")
    parser.add_argument("--system", required=True,
                        help="run directory or jsonl")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--system-name", default="fusion")
    parser.add_argument("--json", default=None, help="write results as JSON")
    parser.add_argument("--markdown", default=None,
                        help="write a markdown table for the report")
    args = parser.parse_args()

    base = load_run(args.baseline)
    syst = load_run(args.system)

    shared = sorted(set(base) & set(syst))
    only_base = sorted(set(base) - set(syst))
    only_syst = sorted(set(syst) - set(base))

    if not shared:
        raise SystemExit("no qids in common; are these the same query set?")
    if only_base or only_syst:
        print(f"WARNING: {len(only_base)} queries only in {args.baseline_name}, "
              f"{len(only_syst)} only in {args.system_name}. "
              "Comparing the intersection only.")
        for qid in (only_base[:5] + only_syst[:5]):
            print(f"  unpaired: {qid}")

    rows = build_rows(base, syst, shared)
    print_table(rows, args.baseline_name, args.system_name, len(shared))

    if args.json:
        payload = {
            "baseline": args.baseline_name,
            "system": args.system_name,
            "n_paired": len(shared),
            "only_in_baseline": only_base,
            "only_in_system": only_syst,
            "rows": rows,
        }
        Path(args.json).write_text(json.dumps(payload, indent=2),
                                   encoding="utf-8")
        print(f"json -> {args.json}")

    if args.markdown:
        write_markdown(rows, args.markdown, args.baseline_name,
                       args.system_name, len(shared))


if __name__ == "__main__":
    main()

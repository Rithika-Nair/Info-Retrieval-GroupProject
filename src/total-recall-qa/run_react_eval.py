#!/usr/bin/env python3
"""
End-to-end ReAct evaluation, scored with TRQA's own code.

Every metric and every piece of ranking logic is imported from the repo (see
trqa_compat.py). This script only drives the loop and writes the files:

    <out-dir>/evaluation_results_per_query_metrics.jsonl
    <out-dir>/evaluation_results_metrics.json
    <out-dir>/evaluation_results.txt      TREC run, run_id = <retriever>_sqN_rankK
    <out-dir>/infrastructure_failures.jsonl   queries to retry, never scored

Per-query records carry the same keys as run_evalution.py's deep_research
output, plus additive trajectory counts for the stagnation analysis.

USAGE
-----
Run from the total-recall-qa repo root, or put it on PYTHONPATH.

  python run_react_eval.py --queries q.jsonl --out-dir runs/dry --dry-run

  export VLLM_BASE_URL="http://<node>:<port>/v1"
  python run_react_eval.py \
      --queries data/queries_wiki1_validation.jsonl \
      --qrels   data/trec_qrels_wiki1_validation.txt \
      --retriever-module group_retrieval --retriever-method minilm \
      --out-dir runs/react_wiki1_val

  for i in 0 1 2 3; do
    python run_react_eval.py ... --num-shards 4 --shard-id $i --resume &
  done; wait
  python run_react_eval.py --out-dir runs/x --num-shards 4 --merge
"""

import argparse
import importlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trqa_compat as T
from react_vllm import (RetrieverAdapter, build_react_agent, make_args,
                        summarise_trajectory)


# ---------------------------------------------------------------------------
# Infrastructure vs agent failure
# ---------------------------------------------------------------------------

# Transport and server problems: the model never got a fair chance to answer,
# so these must never be scored as a wrong prediction. Matched on class name so
# that we do not need openai / httpx imported to classify.
INFRASTRUCTURE_ERROR_NAMES = {
    "APIConnectionError", "APITimeoutError", "APIStatusError",
    "InternalServerError", "RateLimitError", "ServiceUnavailableError",
    "BadGatewayError", "Timeout", "TimeoutError", "ConnectionError",
    "ConnectionResetError", "ConnectionRefusedError", "RemoteProtocolError",
    "ReadTimeout", "ConnectTimeout", "ReadError", "WriteError",
    "PoolTimeout", "ProtocolError", "IncompleteRead", "SSLError",
    "OSError", "BrokenPipeError",
}

# Substrings that indicate a server-side problem even when the class name is
# generic (vLLM surfaces some of these as plain APIStatusError or RuntimeError).
INFRASTRUCTURE_MESSAGE_HINTS = (
    "connection", "timed out", "timeout", "temporarily unavailable",
    "service unavailable", "bad gateway", "502", "503", "504",
    "cuda out of memory", "server disconnected", "engine is dead",
    "no healthy upstream",
)


def is_infrastructure_error(exc):
    """
    True for transport/server failures, which get retried and then quarantined.

    False for agent failures, which are real results and ARE scored. The main
    one is the UnboundLocalError TRQA's loop raises when the model never
    produces a parseable action in max_iter steps: that is the agent failing
    the task, not the infrastructure failing the agent.
    """
    for klass in type(exc).__mro__:
        if klass.__name__ in INFRASTRUCTURE_ERROR_NAMES:
            return True
    message = str(exc).lower()
    return any(hint in message for hint in INFRASTRUCTURE_MESSAGE_HINTS)


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------

def contiguous_shard(items, num_shards, shard_id):
    """
    Same split as numpy.array_split: contiguous blocks, the first `extra`
    shards taking one item more.
    """
    n = len(items)
    base, extra = divmod(n, num_shards)
    start = shard_id * base + min(shard_id, extra)
    size = base + (1 if shard_id < extra else 0)
    return items[start:start + size]


def shard_suffix(args):
    return f".rank{args.shard_id}" if args.num_shards > 1 else ""


# ---------------------------------------------------------------------------
# Retrieval depth diagnostics
# ---------------------------------------------------------------------------

def retrieval_depth_stats(reasoning_path):
    """
    How many passages each Search step actually returned.

    _search_for_step asks the retriever for max(retrieval_eval_ks) passages and
    keeps the full list for scoring, showing the LLM only retrieval_topk. If a
    retriever ignores `num` and returns its own topk instead, every ranked list
    is short, and entity recall@100 / @1000 are silently censored: they cannot
    exceed what depth x steps unique passages can cover.

    This only measures and reports. It changes no retrieval behaviour.
    """
    depths = [len(step.get("ranked_list") or [])
              for step in (reasoning_path or [])
              if step.get("action_type") == "search"]
    if not depths:
        return {}
    return {"min_step_depth": min(depths), "max_step_depth": max(depths)}


# ---------------------------------------------------------------------------
# TREC persistence
# ---------------------------------------------------------------------------

def append_trec_lines(path, trec_lines):
    """
    Append one query's TREC block and flush immediately.

    Written per query rather than buffered to the end of the run, so an
    interrupted or timed-out shard keeps everything it had already retrieved.
    Global (qid, rank) ordering is restored by finalize_trec.
    """
    if not trec_lines:
        return
    with open(path, "a", encoding="utf-8") as handle:
        for qid, pid, rank, score, run_id in trec_lines:
            handle.write(f"{qid} Q0 {pid} {rank} {score:.4f} {run_id}\n")
        handle.flush()
        os.fsync(handle.fileno())


def finalize_trec(path):
    """
    Rewrite the TREC file de-duplicated and sorted by (qid, rank), matching
    what run_evalution.py's worker writes in one pass at the end.

    De-duplication keeps the LAST block written for each qid. A query can be
    written twice if the process died between the TREC append and the result
    line, leaving the qid un-resumed and therefore reprocessed; the newer block
    is the one that matches the stored result.

    A new block is detected by rank resetting to 1, not by the qid changing.
    After a crash the reprocessed block is usually written directly after the
    partial one, with no other qid in between, so watching for a qid change
    would merge the two and keep stale rows.
    """
    path = Path(path)
    if not path.exists():
        return 0

    blocks, order, current = {}, [], None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            qid = parts[0]
            try:
                rank = int(parts[3])
            except ValueError:
                continue
            if rank == 1 or qid != current:       # start of a block
                if qid not in blocks:
                    order.append(qid)
                blocks[qid] = []
                current = qid
            blocks[qid].append((rank, line.rstrip("\n")))

    rows = [(qid, rank, line) for qid in order for rank, line in blocks[qid]]
    rows.sort(key=lambda row: (row[0], row[1]))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for _, _, line in rows:
            handle.write(line + "\n")
    tmp.replace(path)
    return len(rows)


# ---------------------------------------------------------------------------
# Generator / retriever construction
# ---------------------------------------------------------------------------

def build_generator(args):
    if args.dry_run:
        class DryRunGenerator:
            """One Search then Finish[1] per query. Plumbing only."""
            tokenizer = None

            def __init__(self):
                self.step = 0

            def generate(self, messages, stopping_criteria=None,
                         max_new_tokens=1024, do_sample=True, temperature=0.7):
                prompt = messages[-1]["content"].rstrip()
                if prompt.endswith("Thought 1:"):
                    self.step = 0
                self.step += 1
                if self.step == 1:
                    return ("Dry run thought.\nAction 1: Search[dry run query]",
                            None)
                return ("Dry run.\nAction %d: Finish[1]" % self.step, None)

        return DryRunGenerator()

    from vllm_generator import LLMGenerator_vllm
    return LLMGenerator_vllm(generation_model=args.model, base_url=args.base_url)


def build_retriever(args):
    if args.dry_run:
        def fake_retrieve(query, top_k=10, method=None):
            return [
                {
                    "doc_id": f"{100+i}-000{i}",
                    "score": 1.0 / (i+1),
                    "title": f"Dry doc {i}",
                    "text": "Placeholder passage."
                }
                for i in range(min(top_k, 3))
            ]
        return RetrieverAdapter(fake_retrieve)

    from trqa_retrievers import build_trqa_retriever

    if not args.corpus_path or not args.index_dir:
        raise ValueError("Corpus path and index directory are required.")

    return build_trqa_retriever(
        corpus_path=args.corpus_path,
        index_dir=args.index_dir,
        output_dir=args.out_dir,
        variant=args.variant,
        retrieval_depth=max(args.retrieval_eval_ks),
    )

# ---------------------------------------------------------------------------
# One query
# ---------------------------------------------------------------------------

def infer_with_retries(agent, question, qid, args):
    """
    Returns (reasoning_path, prediction, agent_error, infra_error).

    Infrastructure errors are retried with exponential backoff and jitter. If
    they survive every attempt, infra_error is set and the caller quarantines
    the query. Agent errors are returned immediately and get scored.
    """
    delay = args.retry_base_delay
    for attempt in range(args.max_retries + 1):
        try:
            path, prediction = agent.inference(
                question, generation_temp=args.temperature, qid=qid)
            return path, prediction, None, None
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if not is_infrastructure_error(exc):
                return [], None, detail, None
            if attempt >= args.max_retries:
                return [], None, None, detail
            wait = delay * (1 + random.random() * 0.25)
            print(f"    infra error on {qid} "
                  f"(attempt {attempt + 1}/{args.max_retries + 1}): {detail}\n"
                  f"    retrying in {wait:.1f}s", flush=True)
            time.sleep(wait)
            delay *= 2
    return [], None, None, "retries exhausted"


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_results = out_dir / "evaluation_results_per_query_metrics.jsonl"
    base_trec = out_dir / "evaluation_results.txt"
    metrics_path = out_dir / "evaluation_results_metrics.json"
    base_failures = out_dir / "infrastructure_failures.jsonl"

    suffix = shard_suffix(args)
    results_path = Path(str(base_results) + suffix)
    trec_path = Path(str(base_trec) + suffix)
    failures_path = Path(str(base_failures) + suffix)

    query_ids, dataset = T.load_dataset(args.queries)
    if not query_ids:
        raise SystemExit(f"No queries with a qid/id field in {args.queries}")

    # --limit is applied to the full ordered list, BEFORE sharding, so that the
    # set of queries in play does not depend on how much has been completed.
    # (run_evalution.py applies it after filtering completed queries, which is
    # safe there because its workers are forked inside a single run.)
    if args.limit:
        query_ids = query_ids[:args.limit]

    # Shard on the stable list, THEN drop completed queries. Doing it the other
    # way round -- filtering first -- means the list being split shrinks as the
    # run progresses, so every restart moves the shard boundaries and queries
    # get duplicated across shards or dropped entirely.
    if args.num_shards > 1:
        my_ids = contiguous_shard(query_ids, args.num_shards, args.shard_id)
        print(f"shard {args.shard_id}/{args.num_shards}: "
              f"{len(my_ids)} of {len(query_ids)} queries "
              f"(boundaries fixed by qid order, independent of progress)")
    else:
        my_ids = list(query_ids)

    done = set()
    if args.resume:
        done |= T.get_existing_results(str(results_path))
        done |= T.get_existing_results(str(base_results))
        if done:
            print(f"resume: {len(done)} queries already scored")

    pending = [qid for qid in my_ids if qid not in done]
    print(f"{len(pending)} queries to process")

    agent_args = make_args(
        max_iter=args.max_iter,
        retrieval_topk=args.retrieval_topk,
        retrieval_eval_ks=tuple(args.retrieval_eval_ks),
        generation_method="deep_research",
        retriever_name=args.retriever_name,
        qrels=T.load_qrels(args.qrels) if args.qrels else None,
    )
    print(f"qrels loaded for {len(agent_args.qrels)} queries" if args.qrels
          else "no --qrels: entity recall will be skipped")

    agent = build_react_agent(build_generator(args), build_retriever(args),
                              agent_args)

    mode = "a" if (args.resume and results_path.exists()) else "w"
    if mode == "w":
        # Starting fresh: clear stale TREC and quarantine files too, otherwise
        # finalize would keep blocks from a previous, unrelated run.
        for stale in (trec_path, failures_path):
            if stale.exists():
                stale.unlink()

    n_agent_errors = n_infra_failures = 0
    started = time.time()

    with open(results_path, mode, encoding="utf-8") as results_file:
        for index, qid in enumerate(pending, 1):
            sample = dataset[qid]
            question = T.extract_query(sample)
            gt_answer = T.extract_gold_answer(sample)
            t0 = time.time()

            reasoning_path, prediction, agent_error, infra_error = \
                infer_with_retries(agent, question, qid, args)

            if infra_error:
                # Not a prediction. Quarantined, left out of the scored file so
                # that --resume picks it up again on the next attempt.
                n_infra_failures += 1
                with open(failures_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "qid": qid, "query": question,
                        "error": infra_error,
                        "attempts": args.max_retries + 1,
                        "when": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                    fh.flush()
                print(f"[{index}/{len(pending)}] {qid}  INFRASTRUCTURE FAILURE, "
                      f"not scored, will retry on resume", flush=True)
                continue

            if agent_error:
                n_agent_errors += 1

            prediction = "" if prediction is None else str(prediction)

            record = {
                "qid": qid,
                "query": question,
                "gt_answer": gt_answer,
                "prediction": prediction,
            }
            record.update(T.score_answer(prediction, gt_answer))
            record["reasoning_path"] = T._reasoning_path_doc_ids_only(
                reasoning_path, T._get_passage_id)

            _, retrieval_metrics, trec_lines = \
                T._deep_research_interleave_and_metrics(
                    qid, reasoning_path, agent_args, T._get_passage_id)
            for key, value in retrieval_metrics.items():
                if key.startswith("entity_recall"):
                    record[key] = value

            for key in T.PASSTHROUGH_KEYS:
                if key in sample:
                    record[key] = sample[key]

            stats = summarise_trajectory(reasoning_path)
            record.update(stats)
            record.update(retrieval_depth_stats(reasoning_path))
            record["seconds"] = round(time.time() - t0, 1)
            if agent_error:
                record["agent_error"] = agent_error

            # TREC first, then the result line. A crash between the two leaves
            # the qid un-resumed, so it is reprocessed and finalize_trec keeps
            # the newer block. The reverse order would silently lose retrieval
            # data for a query that counts as done.
            append_trec_lines(trec_path, trec_lines)
            results_file.write(json.dumps(record) + "\n")
            results_file.flush()
            os.fsync(results_file.fileno())

            recall_bits = " ".join(
                f"{k.split('@')[-1]}:{v:.2f}" for k, v in sorted(record.items())
                if k.startswith("entity_recall@"))
            print(f"[{index}/{len(pending)}] {qid}  true={gt_answer}  "
                  f"pred={prediction!r}  steps={stats['n_steps']}  "
                  f"search={stats['n_searches']}"
                  f"(+{stats['n_repeated_searches']} rpt)  "
                  f"ER[{recall_bits}]  {record['seconds']}s", flush=True)

    kept = finalize_trec(trec_path)
    print(f"\nshard done in {time.time() - started:.0f}s "
          f"| {n_agent_errors} agent errors (scored) "
          f"| {n_infra_failures} infrastructure failures (not scored) "
          f"| {kept} TREC lines")

    if n_infra_failures:
        print(f"re-run with --resume to retry the {n_infra_failures} "
              f"quarantined queries listed in {failures_path.name}")

    if args.num_shards > 1:
        print(f"wrote {results_path.name}; run --merge when every shard is done")
    else:
        write_metrics(base_results, metrics_path, agent_args, args,
                      expected=len(query_ids), failures_path=base_failures)


def merge(args):
    """Merge .rank* shards with TRQA's own helpers, then finalize and aggregate."""
    out_dir = Path(args.out_dir)
    base_results = out_dir / "evaluation_results_per_query_metrics.jsonl"
    base_trec = out_dir / "evaluation_results.txt"
    base_failures = out_dir / "infrastructure_failures.jsonl"
    metrics_path = out_dir / "evaluation_results_metrics.json"

    found = sorted(out_dir.glob("evaluation_results_per_query_metrics.jsonl.rank*"))
    print(f"merging {len(found)} shard files")

    T._merge_rank_files(str(base_results), args.num_shards,
                        delete_rank_files=not args.keep_shards, append=True)
    T._merge_trec_rank_files_sorted(str(base_trec), args.num_shards,
                                    delete_rank_files=not args.keep_shards)
    T._merge_rank_files(str(base_failures), args.num_shards,
                        delete_rank_files=not args.keep_shards, append=True)

    # _merge_trec_rank_files_sorted sorts but does not de-duplicate; a shard
    # that was restarted mid-query can have written a block twice.
    kept = finalize_trec(base_trec)
    print(f"{kept} TREC lines after de-duplication")

    expected = None
    if args.queries:
        query_ids, _ = T.load_dataset(args.queries)
        expected = len(query_ids[:args.limit] if args.limit else query_ids)

    agent_args = make_args(retrieval_eval_ks=tuple(args.retrieval_eval_ks),
                           generation_method="deep_research")
    write_metrics(base_results, metrics_path, agent_args, args,
                  expected=expected, failures_path=base_failures)


def write_metrics(results_path, metrics_path, agent_args, args,
                  expected=None, failures_path=None):
    """
    Metrics shaped like run_evalution.py's: n, exact_match, soft_exact_match,
    then entity_recall and entity_recall@k. Coverage and trajectory counts go
    under separate keys so the core shape is untouched.
    """
    aggregated = T.aggregate_generation_metrics_from_file(
        str(results_path), T.TOLERANCE_PERCENTAGES)
    if not aggregated:
        print("no results to aggregate")
        return

    summary = {
        "n": aggregated["n"],
        "exact_match": aggregated["exact_match"],
        "soft_exact_match": aggregated["soft_exact_match"],
    }

    k_values = sorted(set(agent_args.retrieval_eval_ks))
    agg_ret = T.aggregate_retrieval_metrics_from_file(str(results_path), k_values)
    if agg_ret:
        summary["entity_recall"] = agg_ret["entity_recall"]
        for k in k_values:
            summary[f"entity_recall@{k}"] = agg_ret["entity_recall_by_k"][k]

    rows = [json.loads(line) for line in open(results_path, encoding="utf-8")
            if line.strip()]

    def mean(key):
        values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(values) / len(values) if values else None

    n_quarantined = 0
    if failures_path and Path(failures_path).exists():
        quarantined = {json.loads(line)["qid"]
                       for line in open(failures_path, encoding="utf-8")
                       if line.strip()}
        scored = {r["qid"] for r in rows}
        n_quarantined = len(quarantined - scored)

    # Coverage makes a partial run impossible to mistake for a complete one.
    summary["coverage"] = {
        "scored": len(rows),
        "expected": expected,
        "missing": (expected - len(rows)) if expected is not None else None,
        "complete": (expected is not None and len(rows) >= expected),
        "quarantined_infrastructure_failures": n_quarantined,
        "agent_errors_scored_as_wrong": sum(
            1 for r in rows if r.get("agent_error")),
    }
    summary["trajectory"] = {
        "avg_steps": mean("n_steps"),
        "avg_searches": mean("n_searches"),
        "avg_repeated_searches": mean("n_repeated_searches"),
        "avg_lookups": mean("n_lookups"),
        "pct_finished_by_action": (
            sum(1 for r in rows if r.get("finished_by_action")) / len(rows)),
        "avg_seconds_per_query": mean("seconds"),
        "total_seconds": sum(r.get("seconds", 0) for r in rows),
    }
    # Retrieval depth: did the retriever honour the `num` that _search_for_step
    # asked for? If not, entity recall at the deeper k values is censored.
    observed = [r["max_step_depth"] for r in rows
                if isinstance(r.get("max_step_depth"), int)]
    if observed:
        requested = max(agent_args.retrieval_eval_ks)
        deepest = max(observed)
        summary["retrieval_depth"] = {
            "requested_per_step": requested,
            "deepest_step_observed": deepest,
            "honoured": deepest >= requested,
            "censored_ks": [k for k in k_values if k > deepest],
        }

    summary["config"] = {
        "max_iter": args.max_iter,
        "retrieval_topk": args.retrieval_topk,
        "retrieval_eval_ks": args.retrieval_eval_ks,
        "temperature": args.temperature,
        "model": args.model,
        "retriever_name": args.retriever_name,
        "retriever_module": args.retriever_module,
        "variant": args.variant,
	"corpus_path": args.corpus_path,
	"index_dir": args.index_dir,
        "retriever_method": args.retriever_method,
        "max_retries": args.max_retries,
        "dry_run": args.dry_run,
    }

    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    cov = summary["coverage"]
    print("\n" + "=" * 62)
    print(f"queries scored      {summary['n']}"
          + (f" of {cov['expected']} expected" if cov["expected"] else ""))
    if cov["missing"]:
        print(f"MISSING             {cov['missing']}  <-- run is incomplete")
    if cov["quarantined_infrastructure_failures"]:
        print(f"quarantined         {cov['quarantined_infrastructure_failures']}"
              "  (infrastructure, retry with --resume)")
    print(f"exact match         {summary['exact_match'] * 100:.2f}%")
    for pct in sorted(T.TOLERANCE_PERCENTAGES):
        print(f"soft match {pct:>5.1f}%   "
              f"{summary['soft_exact_match'][pct] * 100:.2f}%")
    depth = summary.get("retrieval_depth")
    if "entity_recall" in summary:
        for k in k_values:
            censored = depth and k in depth["censored_ks"]
            flag = "  <-- censored, see retrieval_depth" if censored else ""
            print(f"entity recall@{k:<5} "
                  f"{summary[f'entity_recall@{k}'] * 100:.2f}%{flag}")
    if depth and not depth["honoured"]:
        print(f"WARNING: steps asked for {depth['requested_per_step']} passages "
              f"but the deepest returned {depth['deepest_step_observed']}. "
              f"recall@{depth['censored_ks']} cannot be reached.")
    traj = summary["trajectory"]
    print(f"avg steps           {traj['avg_steps']:.1f}")
    print(f"avg searches        {traj['avg_searches']:.1f} "
          f"({traj['avg_repeated_searches']:.1f} repeated)")
    print(f"finished by Finish  {traj['pct_finished_by_action'] * 100:.0f}%")
    print("=" * 62)
    print(f"metrics -> {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries")
    parser.add_argument("--qrels", default=None,
                        help="TREC qrels; required for entity recall")
    parser.add_argument("--out-dir", required=True)

    parser.add_argument("--model", default=None, help="vLLM model name")
    parser.add_argument("--base-url", default=None, help="vLLM base URL")
    parser.add_argument("--corpus-path", default=None)
    parser.add_argument("--index-dir", default=None)
    parser.add_argument(
        "--variant",
        choices=["baseline", "early"],
        default="baseline"
    )
    parser.add_argument("--retriever-module", default=None)
    parser.add_argument("--retriever-fn", default="retrieve")
    parser.add_argument("--retriever-method", default=None)
    parser.add_argument("--retriever-name", default="bm25_minilm",
                        help="label only; appears in the TREC run_id")

    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--retrieval-topk", type=int, default=3)
    parser.add_argument("--retrieval-eval-ks", type=int, nargs="+",
                        default=[3, 10, 100, 1000])
    parser.add_argument("--temperature", type=float, default=0.7)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--keep-shards", action="store_true")

    parser.add_argument("--max-retries", type=int, default=3,
                        help="retries for infrastructure errors (default 3)")
    parser.add_argument("--retry-base-delay", type=float, default=5.0,
                        help="seconds before the first retry, doubling after")

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if T.self_check():
        raise SystemExit("trqa_compat self-check failed; aborting")

    if args.merge:
        return merge(args)
    if not args.queries:
        raise SystemExit("--queries is required unless --merge is given")
    if not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("--shard-id must be in [0, --num-shards)")
    return run(args)


if __name__ == "__main__":
    main()

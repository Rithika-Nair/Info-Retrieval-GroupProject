# Changes since the last handoff

Scoped to the runner and analysis so they merge cleanly alongside the retriever
integration. **No retrieval code was touched.**

| File | Status |
|---|---|
| `run_react_eval.py` | changed (tasks 1, 2, 4, plus depth diagnostics for 3) |
| `test_react_mock.py` | changed (3 new tests, 19 total) |
| `compare_runs.py` | **new** (task 5) |
| `RERANKER_DEPTH_INVESTIGATION.md` | **new** (task 3 write-up) |
| `trqa_compat.py` | unchanged |
| `react_vllm.py` | unchanged |
| `vllm_generator.py` | unchanged |
| `slurm_react_eval.sh` | unchanged |

## 1. Shard boundaries no longer move on restart

`run()`. Was:

```python
pending = [qid for qid in query_ids if qid not in done]   # filter
pending = contiguous_shard(pending, num_shards, shard_id) # then shard
```

Now: `--limit` is applied to the full ordered list, then the list is sharded,
then completed queries are dropped from this shard's block.

The old order split a list that shrank as the run progressed, so each restart
reassigned queries between shards. With 10 queries over 2 shards and 3 done,
shard 0 would reach into shard 1's block and reprocess two of its queries.
`t_shard_boundaries_stable_across_resume` pins the fix and demonstrates the
old behaviour.

Side effect worth knowing: `--limit N` now means "the first N queries of the
dataset", not "N more queries than are already done". `run_evalution.py`
applies the limit after filtering, which is safe there because its workers are
forked inside one run; it is not safe across separate Slurm restarts.

## 2. TREC output survives interruption and resume

`append_trec_lines` and `finalize_trec`, called from `run()` and `merge()`.

Was: lines buffered in memory for the whole shard, written once at the end in
`"w"` mode. An interrupted run lost everything; a resumed run overwrote the
file with only the newly processed queries.

Now: each query's block is appended and fsynced as it completes, then
`finalize_trec` de-duplicates and restores `(qid, rank)` ordering at the end of
the run and again after `--merge`.

Two details that matter:

- Write order is TREC first, then the result line. A crash between them leaves
  the qid un-resumed, so it is reprocessed and the newer block wins. The
  reverse order would mark a query done while silently losing its retrieval
  data.
- A new block is detected by **rank resetting to 1**, not by the qid changing.
  After a crash the reprocessed block is usually written directly after the
  partial one with no other qid in between, so watching for a qid change would
  merge the two and keep stale rows. This was a real bug caught by
  `t_finalize_trec_dedupes_and_sorts`.

`_merge_trec_rank_files_sorted` sorts but does not de-duplicate, so `--merge`
now runs `finalize_trec` afterwards.

## 3. Reranker depth: measurement only

See `RERANKER_DEPTH_INVESTIGATION.md`. Each record now carries
`min_step_depth` / `max_step_depth`, and the summary gains a `retrieval_depth`
block naming which recall@k values are censored, with a warning printed beside
them. No retrieval behaviour changed.

## 4. Infrastructure failures are no longer scored as wrong answers

`is_infrastructure_error`, `infer_with_retries`, and the quarantine branch in
`run()`.

Was: any exception produced a record with `prediction: ""`, scored as exact
match 0 and counted in the denominator. A dropped connection became a wrong
answer.

Now:

- Transport and server failures (connection, timeout, 502/503/504, rate limit,
  CUDA OOM, engine dead) are retried `--max-retries` times with exponential
  backoff and jitter, default 3 retries from a 5s base.
- If they still fail, the query is written to `infrastructure_failures.jsonl`
  and **left out of the scored file**, so `--resume` retries it on the next
  run.
- Agent failures are still scored, because they are real results. The main one
  is the `UnboundLocalError` TRQA's loop raises when the model never emits a
  parseable action in `max_iter` steps: that is the agent failing the task.
  Those records get an `agent_error` field.
- The summary gains a `coverage` block (`scored`, `expected`, `missing`,
  `complete`, `quarantined_infrastructure_failures`,
  `agent_errors_scored_as_wrong`) and prints `MISSING n <-- run is incomplete`,
  so a partial run cannot be mistaken for a finished one.

Verified end to end: a run where one query's server call fails is quarantined
rather than scored, its TREC lines from earlier queries survive, and a resume
with a working server picks up exactly that one query, giving 5/5 scored with
no duplicates.

## 5. `compare_runs.py` (new)

Pairs two run directories on qid and reports exact match, the six soft-match
tolerances, entity recall@k, searches, repeated searches, steps, lookups,
runtime and completion rate.

Tests follow the paper's own split: exact McNemar for the binary metrics
(Table 5 uses McNemar for the DRAs), and a paired test for the continuous ones
(Table 4 uses a t-test). The continuous test is a sign-flip permutation test
so it needs no dependencies and assumes no normality; scipy's paired t-test is
reported alongside when scipy is installed.

The exact binomial McNemar is used rather than the chi-square approximation,
which is unreliable when the number of discordant pairs is small — with 10 to
169 queries it usually is.

Only the intersection of qids is compared, and any non-overlap is reported,
because a paired test over different query sets is meaningless.

```bash
python compare_runs.py --baseline runs/react_base --system runs/react_fusion \
    --baseline-name baseline --system-name "early fusion" \
    --markdown results/comparison.md --json results/comparison.json
```

## Tests

19/19 pass, no GPU, server or index needed:

```bash
PYTHONPATH=/path/to/total-recall-qa python test_react_mock.py
```

New since last time: shard boundary stability, TREC de-duplication and
ordering, infrastructure-vs-agent error classification.

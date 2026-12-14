# Does ReAct's `num` reach the reranker? (task 3)

Short version: your reading looks right, and I think I can explain *why* TRQA
ships it this way without it being a bug on their side. I could not fully
confirm it, because I do not have `c5_task_evaluation/src/retrieval_models_local.py`
— please send that file and I will close the last step.

## What I confirmed from the code I do have

**1. The deep_research path asks for a deep list and shows the LLM a shallow
one.** `BasicRAG._search_for_step`, `retrieval_augmented_models.py` lines 61-77:

```python
eval_k = max(self.args.retrieval_eval_ks) if ... else 1000
topk   = getattr(self.args, 'retrieval_topk', 3)
docs, scores = self.retriever.search(query, num=eval_k, return_score=True, qid=qid)
ranked_list   = list(zip(docs, scores))   # scoring uses the full list
docs_for_llm  = docs[:topk]               # the prompt sees only topk
```

So `num` is the *scoring* depth and `retrieval_topk` is the *prompt* depth.
They are deliberately different, and the docstring says so: "retrieve up to
max(retrieval_eval_ks)".

**2. `retrieval_topk` is only forced to the deep value in the retrieval
pipeline.** `run_evalution.py` line 1249:

```python
if args.pipeline == 'retrieval':
    args.retrieval_topk = max(args.retrieval_eval_ks)
```

There is no equivalent line for the generation pipeline, so in a deep_research
run `retrieval_topk` keeps its argparse default of **3**.

**3. The retriever is constructed from the whole `args` object.**
`initialize_retriever` calls `RerankRetriever(args)`, so it is free to read
`args.retrieval_topk` at construction time and keep it as `self.topk`.

**4. The paper's DRA experiments did not use a reranker.** `--retriever`
defaults to `e5`, and the paper states that for ReAct, Search-o1 and Search-R1
they "use the Qwen2.5-7B LLM and E5 retriever". The `rerank_l6` path is a
Table 4 (single-turn retrieval) configuration.

## What this adds up to

If `RerankRetriever` captures `self.topk = args.retrieval_topk` and ignores
`num`, then the same class behaves differently in the two pipelines:

| pipeline | `retrieval_topk` at construction | passages returned |
|---|---|---|
| `retrieval` (Table 4) | forced to `max(eval_ks)` = 1000 | 1000, correct |
| `generation` / deep_research | default 3 | 3, regardless of `num=1000` |

So it is not broken code so much as a latent coupling that only bites when you
pair a `self.topk`-based retriever with the deep_research path. TRQA never ran
that combination, which is probably why it survived.

**I could not verify step 4 of that chain** — that `RerankRetriever.search`
really ignores `num` — because the file is not in what I have. Everything above
it is confirmed.

## What it would do to our numbers

- **Answers are unaffected.** The LLM only ever sees `retrieval_topk` = 3
  passages either way, so EM and soft match do not move.
- **Entity recall is censored.** Each step contributes at most 3 passages to
  the interleaved list, so with `max_iter` 20 the ceiling is 60 unique
  passages. recall@100 and recall@1000 cannot differ from recall@60, and our
  retrieval numbers would understate the system against Table 4.
- **Diagnostic signature:** recall@100 == recall@1000 exactly, across every
  query. If you see that, this is why.

## What I changed, and what I did not

You asked me not to touch retrieval, so I did not. I added measurement only.

`run_react_eval.py` now records `min_step_depth` and `max_step_depth` per query
from the raw `ranked_list` lengths, and the summary carries:

```json
"retrieval_depth": {
  "requested_per_step": 1000,
  "deepest_step_observed": 3,
  "honoured": false,
  "censored_ks": [10, 100, 1000]
}
```

with a warning printed next to the affected recall lines. So whichever retriever
you wire in, the run tells us immediately whether its depth is real. Verified
against the dry-run retriever, which returns 3 when asked for 100.

## Recommendation

**For the real runs: give the reranker a depth of its own.** The faithful
reading of TRQA's intent is that `num` is the scoring depth, and the
deep_research path clearly expects it to be honoured. So the reranker should
rerank `num` candidates and return `num`, while the prompt keeps seeing
`retrieval_topk` = 3. That keeps both TRQA behaviours intact and makes
recall@k meaningful. Since you own the retriever integration, this is your
call and your code.

Worth knowing on cost: reranking 1000 candidates per Search with a
cross-encoder is roughly 300x the work of reranking 3, on every step of every
query. If that is too slow on the shared GPU, `--retrieval-eval-ks 3 10 100`
caps it at 100 and the run stays coherent as long as we say so in the report.

**Until that lands: report only the k values the depth can reach.** The
`censored_ks` field says which to drop. Reporting recall@1000 from a 3-deep
retriever would be a number that cannot mean what Table 4's means.

**Either way, keep the depth check on.** It costs nothing and it turns this
class of problem from "a reviewer notices our recall@1000 looks odd" into a
warning printed during the run.

## What I need to finish this

`c5_task_evaluation/src/retrieval_models_local.py`. I want to confirm whether
`RerankRetriever.__init__` stores `args.retrieval_topk` and whether `search()`
accepts and uses `num`, and to check whether `BM25Retriever` and
`DenseRetriever` handle it the same way — if E5 honours `num` and the reranker
does not, that asymmetry is itself worth a line in the report.

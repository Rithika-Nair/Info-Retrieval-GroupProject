# Experimenting Stage-Aware Query Decomposition

## 1. Objective

Investigate whether the stage at which a multi-condition question is decomposed affects retrieval effectiveness and downstream ReAct question-answering performance.

**Research question**

> Does delaying query decomposition until the reranking stage, rather than applying it during initial retrieval, improve evidence retrieval and downstream ReAct QA performance on multi-condition questions?

**Hypothesis**

Decomposing questions too early may dilute the original query's semantic context during retrieval. Decomposing at the reranking stage may instead help the reranker identify passages that satisfy individual conditions while preserving the original query for initial retrieval.

## 2. Experimental Setup

We will compare three retrieval strategies while keeping the corpus, query set, candidate pool, QA model, and evaluation procedure consistent.

| Variant | Retrieval and reranking strategy | Purpose |
|---|---|---|
| **A. Baseline** | Original query → BM25 → MiniLM reranking with original query → ReAct | Reference system; no decomposition |
| **B. Early decomposition** | Decompose query → BM25 retrieval for each subquery → merge candidates → MiniLM reranking → ReAct | Test decomposition during initial retrieval |
| **C. Stage-aware decomposition** | Original query → BM25 → decompose query → MiniLM scores candidates against each subquery → aggregate scores → ReAct | Test decomposition during reranking |

**Main comparison:** A vs. C measures the effect of stage-aware decomposition relative to the baseline. B vs. C helps determine whether the stage at which decomposition occurs matters.

**Important:** The current 10-query sample is suitable for pipeline development, but is too small for strong conclusions. Expand the evaluation set, particularly the number of multi-condition questions, before making claims about effectiveness.

## 3. Implementation

### Query decomposition
- Identify questions containing multiple conditions or information requirements.
- Decompose each eligible question into clear, independently meaningful subqueries.
- Keep the original question unchanged for final answer generation.
- Use the same decomposition method across experimental variants.

### Retrieval and reranking
- **Variant A:** Use the original question for both BM25 and MiniLM.
- **Variant B:** Retrieve candidates separately for each subquery, then merge the candidate sets before reranking.
- **Variant C:** Retrieve the initial candidate set using the original question. Score each candidate passage against every subquery using MiniLM, then aggregate the scores to produce a final ranking.
- Feed the same number of top-ranked passages to ReAct in each variant.


## 4. Team Responsibilities

| Stage | Responsibilities |
|---|---|
| **Retrieval** | Implement subquery-based retrieval for Variant B and subquery-based MiniLM reranking for Variant C. Save candidate IDs, individual scores, and final rankings. |
| **QA / ReAct** | Run the same ReAct agent using the retrieved passages from each variant. Keep the model, prompt, and generation settings fixed. Save final answers and agent traces. |
| **Method / Evaluation** | Define decomposition strategy, identify multi-condition questions, coordinate experimental variants, evaluate results, and perform error analysis. |

## 5. Evaluation

Evaluate retrieval and final answer quality separately.

| Aspect | Metrics |
|---|---|
| Retrieval effectiveness | Recall@10, Recall@50, Recall@100 |
| Ranking quality | nDCG@k and/or MRR |
| Answer quality | Exact Match (EM) and Soft Match (SM) |
| Evidence coverage (diagnostic) | Proportion of question conditions supported by retrieved passages |
| Efficiency | Retrieval calls, passages processed, and runtime |

Evidence coverage is a supporting diagnostic metric. It can help explain *why* a retrieval strategy improves or fails, but it is not the primary intervention.

## 6. Experimental Controls

To make the comparison meaningful:

- Use the same queries, qrels, and corpus across variants.
- Keep the BM25 candidate pool size consistent where applicable.
- Keep the MiniLM checkpoint and scoring procedure fixed.
- Keep the ReAct model, prompt, context budget, and generation settings fixed.
- Save per-query retrieval results and final answers, not just aggregate metrics.
- Report results separately for multi-condition questions where possible.

## 7. Expected Outputs

- Decomposed subqueries for eligible questions.
- Retrieval rankings for Variants A, B, and C.
- ReAct answers and traces for each variant.
- Per-query and aggregate retrieval and QA metrics.
- Comparison of early vs. reranking-stage decomposition.
- Error analysis identifying retrieval misses, incomplete evidence, and QA failures.

## 8. Experimental Setup at Retrieval Stage

This component establishes the shared corpus and baseline retrieval pipeline used by the downstream ReAct QA experiments. The purpose is to provide a consistent retrieval setup that can be reused across the experimental variants in Phase 2.

### 1. Dataset and query selection

- **Dataset:** Total Recall QA (TRQA), using the `wiki1_validation` split for queries and qrels.
- **Pilot query sample:** 10 queries selected using a fixed random seed (`42`) to ensure reproducibility.
- **Relevance judgments:** Positive qrels are used to identify relevant passages for each selected query.
- **Corpus:** A pilot corpus is constructed from:
  - Passages marked relevant to the selected queries in the qrels.
  - An additional 1,500 distractor passages sampled from the Wiki1 corpus.
- **Corpus validation:** The pipeline checks whether the relevant passage IDs referenced in the selected qrels are present in the constructed corpus. Retrieval recall is calculated against the relevant passages available in this sample corpus.

### 2. Text preprocessing and indexing

- Passage text is tokenized using a lowercase, regular-expression-based tokenizer.
- Tokenization extracts word-like tokens using `\b\w+\b`.
- No stop-word removal, stemming, or lemmatization is applied.
- The resulting tokenized passages are indexed using **BM25Okapi** from the `rank_bm25` Python package.

### 3. Retrieval and reranking configuration

Two retrieval configurations are established for the pilot:

| Component | Configuration |
|---|---|
| Initial retrieval | BM25Okapi |
| Reranking model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Candidate pool for reranking | Top 100 BM25 passages |
| Baseline output | BM25-ranked passages |
| Reranked output | MiniLM cross-encoder-ranked passages |

BM25 provides the initial candidate set. The MiniLM cross-encoder then scores the query–passage pairs and reorders the candidate passages according to their relevance scores.

The MiniLM checkpoint is currently a candidate configuration and should be checked against the TRQA authors' implementation before describing the pipeline as an exact reproduction of their reranking setup.

### 4. Retrieval evaluation

The pilot evaluates retrieval using **Recall@10, Recall@50, and Recall@100**.

Recall is calculated as the proportion of relevant passages retrieved within the top \(k\) results, relative to the relevant passages available in the sample corpus for that query.

The BM25 and BM25 + MiniLM configurations are evaluated on the same query sample and corpus to make their results comparable.
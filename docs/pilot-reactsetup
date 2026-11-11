## Retrieval Module

### Overview

The retrieval module `retrieval.py` provides a reusable interface for retrieving relevant passages from the sample Wiki1 corpus using:

- **BM25:** Initial lexical retrieval.
- **BM25 + MiniLM:** Retrieves the BM25 top-100 candidates and reranks them using the `cross-encoder/ms-marco-MiniLM-L-6-v2` model.

The module is intended for integration with the ReAct QA agent.

### Setup

Install the required dependencies:

```bash
pip install datasets rank-bm25 sentence-transformers numpy
```

Ensure that the `wiki1_sample_corpus` directory is accessible and update the corpus path accordingly.

### Usage

Import and initialize the retriever:

```python
from retrieval import TRQARetriever

retriever = TRQARetriever(
    corpus_path="path/to/wiki1_sample_corpus"
)
```

Retrieve the top 5 passages using MiniLM reranking:

```python
results = retriever.retrieve(
    query="Your natural-language question",
    top_k=5,
    method="minilm"
)
```

For BM25-only retrieval:

```python
results = retriever.retrieve(
    query="Your natural-language question",
    top_k=5,
    method="bm25"
)
```

### Interface and Output

`retrieve()` accepts the following parameters:

| Parameter | Description | Default |
|---|---|---|
| `query` | Natural-language search query | Required |
| `top_k` | Number of passages to return | 10 |
| `method` | `"bm25"` or `"minilm"` | `"minilm"` |

Each returned passage is a dictionary containing:

| Field | Description |
|---|---|
| `doc_id` | Unique passage ID |
| `title` | Passage title |
| `text` | Passage contents |
| `score` | Score used for the final ranking |
| `bm25_score` | Original BM25 score (MiniLM only) |
| `rerank_score` | MiniLM cross-encoder score (MiniLM only) |

### Notes

- Initialize the retriever once and reuse it across queries.
- MiniLM reranks only the top 100 BM25 candidates; it does not retrieve from the full corpus independently.
- MiniLM retrieval supports a maximum `top_k` of 100.
- The current corpus is a 10-query development sample, containing available relevant passages and 1,500 distractor passages. Results should not be interpreted as full-corpus retrieval performance.
- The MiniLM checkpoint is downloaded when the model is initialized, so internet access may be required the first time.


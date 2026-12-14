#!/bin/bash

#SBATCH --job-name=trqa_validate
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00

set -e

export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"

cd "$COURSE"
source setup.sh .venv-vllm

python -u - <<'PY'
import os
import json
from pathlib import Path

DATA = Path(os.environ["COURSE"]) / "phase1/data"

for dataset in ["wiki1", "ecommerce"]:

    print(f"\n{'=' * 50}")
    print(f"Dataset: {dataset}")
    print("=" * 50)

    path = DATA / dataset

    # Load validation queries
    with open(path / "validation_queries.jsonl") as f:
        queries = [json.loads(line) for line in f]

    query_ids = {str(q["id"]) for q in queries}

    # Load positive validation qrels
    with open(path / "validation_qrels.jsonl") as f:
        qrels = [json.loads(line) for line in f]

    positive_qrels = [
        q for q in qrels if int(q["relevance"]) > 0
    ]

    relevant_ids = {
        str(q["doc_id"]) for q in positive_qrels
    }

    qrel_query_ids = {
        str(q["query_id"]) for q in positive_qrels
    }

    # Scan entire corpus
    found_ids = set()
    count = 0

    with open(path / "corpus.jsonl") as f:
        for line in f:
            doc = json.loads(line)
            doc_id = str(doc["id"])
            count += 1

            if doc_id in relevant_ids:
                found_ids.add(doc_id)

    missing_ids = relevant_ids - found_ids
    missing_queries = query_ids - qrel_query_ids
    unmatched_qrels = qrel_query_ids - query_ids

    coverage = (
        100 * len(found_ids) / len(relevant_ids)
        if relevant_ids else 0
    )

    print(f"Corpus documents: {count:,}")
    print(f"Validation queries: {len(queries):,}")
    print(f"Total qrels: {len(qrels):,}")
    print(f"Positive qrels: {len(positive_qrels):,}")
    print(f"Unique relevant documents: {len(relevant_ids):,}")
    print(f"Relevant documents found: {len(found_ids):,}")
    print(f"Missing relevant documents: {len(missing_ids):,}")
    print(f"Corpus coverage: {coverage:.2f}%")
    print(f"Queries without positive qrels: {len(missing_queries)}")
    print(f"Qrel query IDs not in queries: {len(unmatched_qrels)}")

    if missing_ids:
        print("Example missing IDs:", sorted(missing_ids)[:10])

PY

#!/bin/bash

#SBATCH --job-name=trqa_corpus
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00

set -e

export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"

cd "$COURSE"
source setup.sh .venv-vllm

DATA="$COURSE/../../shared/trqa/data"
OUTPUT="$COURSE/phase1/data"

# Create dataset directories
mkdir -p "$OUTPUT/wiki1"
mkdir -p "$OUTPUT/ecommerce"

# Link existing E-Commerce corpus
ln -sfn \
    "$DATA/ecommerce/corpus_ecommerce_rewritten.jsonl" \
    "$OUTPUT/ecommerce/corpus.jsonl"

# Link queries and qrels
for dataset in wiki1 ecommerce; do
    for split in validation test; do
        for type in queries qrels; do
            ln -sfn \
                "$DATA/$dataset/${split}_${type}_${dataset}.jsonl" \
                "$OUTPUT/$dataset/${split}_${type}.jsonl"
        done
    done
done

# Download full Wiki partial corpus
python -u - <<'PY'
import os
import json
from pathlib import Path
from datasets import load_dataset

output = Path(os.environ["COURSE"]) / "phase1/data/wiki1/corpus.jsonl"
temp = output.with_suffix(".jsonl.part")

if output.exists():
    print("Wiki corpus already exists. Skipping download.")
else:
    print("Loading Wiki partial corpus...")

    corpus = load_dataset(
        "mahtaa/trqa",
        "corpus",
        split="wiki_partial",
        streaming=True
    )

    count = 0

    with temp.open("w", encoding="utf-8") as f:
        for doc in corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count += 1

            if count % 100000 == 0:
                print(f"Saved {count:,} documents")

    temp.replace(output)
    print(f"Total Wiki documents: {count:,}")

print("Corpus preparation complete.")
PY

ls -lhL "$OUTPUT/wiki1/"
ls -lhL "$OUTPUT/ecommerce/"

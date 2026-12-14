# Deep Research Agents under Low-Resource Constraints

## Project Overview

This project investigates the performance of deep research agents under low-resource constraints. We first reproduce selected experiments from Total Recall QA (TRQA), then investigate whether stage-aware query decomposition can improve the question-answering performance of ReAct agents.

## Research Questions

**RQ1:** When applying a BM25 + MiniLM-L6-based retriever with Qwen and ReAct models on a subset of Wiki1 and E-Commerce data, can we reproduce results similar to those reported in Rafiee et al. (2026)?

**RQ2:** Can stage-aware query decomposition improve the question-answering performance of ReAct with a BM25 + MiniLM-L6-based retriever?

## Project Phases

- **Phase 1:** Reproduce selected TRQA experiments using BM25, MiniLM-L6, Qwen and ReAct.
- **Phase 2:** Implement and evaluate stage-aware query decomposition for ReAct.

## Repository Structure

See the repository folders for documentation, notebooks, source code, configurations and experimental results.

## References

- [TRQA paper and repository](https://github.com/mahta-r/total-recall-qa)
- [TRQA Hugging Face dataset](https://huggingface.co/datasets/mahtaa/trqa)

## Data and Model Storage

Large datasets, retrieval indexes and model checkpoints are not stored in this repository. Refer to the documentation for their locations and access instructions.

## Final Experiments

- `src/total-recall-qa/`: Experimental implementation,
  retrieval pipelines, Slurm scripts and dependencies.
- `src/analysis/cluster/`: Statistical and supplementary
  analysis scripts.
- `src/analysis/local/`: Report tables and visualization code.
- `results/phase1-reproducibility/`: Single-turn retrieval
  and ReAct baseline results.
- `results/phase2-query-decomposition/`: Early-fusion
  results, decomposition logs and statistical analyses.

The experiments were conducted on the Radboud Science
Cluster using Qwen2.5-7B-Instruct, BM25 and MiniLM.

Cluster scripts retain their original environment and
path configurations. These require adaptation when running
on another system. The vLLM launcher depends on the
DRA_Uncertainty framework provided for the course.

Large corpora, indexes and model weights are excluded.
Table 1 additionally requires the original TRQA test-set
evaluation outputs.

The local plotting code was reconstructed from the
original analysis data. End-to-end execution of the
reorganized repository has not been independently verified.

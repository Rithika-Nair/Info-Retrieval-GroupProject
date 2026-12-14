from types import SimpleNamespace

from c5_task_evaluation.src.retrieval_models_local import RerankRetriever
from c5_task_evaluation.src.decomposition_retrievers import DecompRerankRetriever


def build_trqa_retriever(
    corpus_path,
    index_dir,
    output_dir,
    variant="baseline",
    retrieval_depth=1000,
):
    config = SimpleNamespace(
        retriever_name="rerank_l6",
        corpus_path=corpus_path,
        index_dir=index_dir,
        retrieval_topk=retrieval_depth,
        retrieval_query_max_length=64,
        bm25_k1=0.9,
        bm25_b=0.4,
        output_dir=output_dir,
        decomp_max_subqueries=5,
        rerank_honor_num=False,
    )

    if variant == "baseline":
        return RerankRetriever(config)

    if variant == "early":
        return DecompRerankRetriever(config, mode="early")

    raise ValueError(f"Unknown retrieval variant: {variant}")

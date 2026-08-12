from functools import lru_cache
from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker

from rag_engine.config.config import MilvusConfig


@lru_cache(maxsize=1)
def get_milvus_client():
    milvus_client = MilvusClient(
        uri=MilvusConfig.milvus_uri
    )
    return milvus_client


def hybrid_search(collection_name,embedding,ranker=(0.5,0.5),limit=10,output_fields=None,expr=None,expr_params=None,):
    if len(ranker) != 2:
        raise ValueError("ranker 必须包含 dense 和 sparse 两个权重")
    milvus_client = get_milvus_client()

    # 1. Dense 检索请求
    dense_req = AnnSearchRequest(
        data=embedding["dense"],
        anns_field="dense_vector",
        param={
            "metric_type": "COSINE",
        },
        limit=limit,
        expr=expr,
        expr_params=expr_params,
    )

    # 2. Sparse 检索请求
    sparse_req = AnnSearchRequest(
        data=embedding["sparse"],
        anns_field="sparse_vector",
        param={
            "metric_type": "IP",
        },
        limit=limit,
        expr=expr,
        expr_params=expr_params,
    )

    weight_ranker = WeightedRanker(*ranker)
    results = milvus_client.hybrid_search(
        collection_name=collection_name,
        reqs=[dense_req, sparse_req],
        output_fields=output_fields,
        ranker=weight_ranker,
        limit=limit,
    )

    return results

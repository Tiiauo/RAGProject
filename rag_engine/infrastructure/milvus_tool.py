from functools import lru_cache
from pymilvus import MilvusClient

from rag_engine.config.config import MilvusConfig


@lru_cache(maxsize=1)
def get_milvus_client():
    milvus_client = MilvusClient(
        uri=MilvusConfig.milvus_uri
    )
    return milvus_client
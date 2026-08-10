import json

from pymilvus import DataType

from rag_engine.config.config import MilvusConfig
from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.milvus_tool import get_milvus_client
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.to_json_format import to_json


class NodeImportMilvus(NodeBase):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        chunks = state.get("chunks", [])
        file_title = state.get("file_title", "")
        dim = len(chunks[0].get("dense_vector"))
        if not chunks:
            logger.error("chunks为空")
            raise ValueError("chunks为空")
        if not file_title:
            logger.error("file_title为空")
            raise ValueError("file_title为空")

        milvus_client = get_milvus_client()
        collection_name = MilvusConfig.chunks_collection
        if milvus_client is None:
            logger.error("milvus_client初始化失败")
            raise ValueError("milvus_client初始化失败")
        if not milvus_client.has_collection(collection_name):
            schema = milvus_client.create_schema(auto_id=True)
            schema.add_field(
                field_name="id",
                datatype=DataType.INT64,
                is_primary=True,
            ).add_field(
                field_name="file_title",
                datatype=DataType.VARCHAR,
                max_length=100,
            ).add_field(
                field_name="title",
                datatype=DataType.VARCHAR,
                max_length=100,
            ).add_field(
                field_name="content",
                datatype=DataType.VARCHAR,
                max_length=10000,
            ).add_field(
                field_name="content_len",
                datatype=DataType.INT64,
            ).add_field(
                field_name="item_name",
                datatype=DataType.VARCHAR,
                max_length=100,
            ).add_field(
                field_name="part",
                datatype=DataType.INT64,
            ).add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=dim,
            ).add_field(
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    # 高效的稀疏检索算法
                    "normalize": True,
                    # ↑ L2 归一化，让内积 (IP) 等价于余弦相似度
                    "quantization": "none"
                    # ↑ 关闭量化，保持原始精度：模型生成的向量已经压缩的一半的精度了（BGE_FP16=1），这里就不再压缩了
                    # "quantization": "none" → 存储原始向量，不压缩
                    # "quantization": "sq8" → 存储压缩后的向量（8-bit 量化
                }
            )

            milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params
            )

        milvus_client.load_collection(collection_name=collection_name)
        milvus_client.delete(
            collection_name=collection_name,
            filter="file_title == {file_title}",
            filter_params={"file_title": file_title}
        )
        insert_result = milvus_client.insert(
            collection_name=collection_name,
            data=chunks
        )
        for index, chunk in enumerate(chunks):
            chunk["id"] = insert_result.get("ids")[index]

        return {
            "chunks": chunks,
        }


if __name__ == '__main__':
    node = NodeImportMilvus()
    with open(r"D:\Learn_AI\RAGProjectData\T1-hak180产品安全手册\hak180产品安全手册\embedding_chunks.json", "r",
              encoding="utf-8") as f:
        chunks = json.load(f)
    file_title = "hak180产品安全手册"
    init_state = {
        "chunks": chunks,
        "file_title": file_title
    }

    res = node(init_state)
    logger.info(to_json(res))

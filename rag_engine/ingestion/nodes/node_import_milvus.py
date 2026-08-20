import json

from pymilvus import DataType

from rag_engine.config.config import MilvusConfig
from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.milvus_tool import get_milvus_client


class NodeImportMilvus(NodeBase):
    """将带书籍、章节和图片关系的扁平切片写入新版 Milvus Collection。"""

    name = "node_import_milvus"

    @staticmethod
    def _json_list(value) -> str:
        """Milvus VARCHAR 中用 JSON 保存小型字符串数组，读取时可无损还原。"""
        return json.dumps(value or [], ensure_ascii=False)

    @classmethod
    def _to_row(cls, chunk: dict) -> dict:
        """显式选择 schema 字段，禁止临时状态和未知键直接进入数据库。"""
        return {
            "chunk_id": str(chunk.get("chunk_id") or ""),
            "document_id": str(chunk.get("document_id") or ""),
            "book_id": str(chunk.get("book_id") or ""),
            "file_title": str(chunk.get("file_title") or ""),
            "source_filename": str(chunk.get("source_filename") or ""),
            "title": str(chunk.get("title") or ""),
            "heading_path": str(chunk.get("heading_path") or ""),
            "parent_section_id": str(chunk.get("parent_section_id") or ""),
            "section_id": str(chunk.get("section_id") or ""),
            "heading_level": int(chunk.get("heading_level") or 0),
            "content": str(chunk.get("content") or ""),
            "content_len": int(chunk.get("content_len") or 0),
            "item_name": str(chunk.get("item_name") or ""),
            "book_title": str(chunk.get("book_title") or ""),
            "authors": cls._json_list(chunk.get("authors")),
            "content_type": str(chunk.get("content_type") or "book_content"),
            "categories": cls._json_list(chunk.get("categories")),
            "tags": cls._json_list(chunk.get("tags")),
            "image_ids": cls._json_list(chunk.get("image_ids")),
            "part": int(chunk.get("part") or 0),
            "dense_vector": chunk.get("dense_vector"),
            "sparse_vector": chunk.get("sparse_vector"),
        }

    def process(self, state: ImportGraphState):
        chunks = state.get("chunks") or []
        if not chunks:
            raise ValueError("chunks 为空")
        if not state.get("file_title"):
            raise ValueError("file_title 为空")
        dense_vector = chunks[0].get("dense_vector") or []
        if not dense_vector:
            raise ValueError("切片缺少 dense_vector")

        milvus_client = get_milvus_client()
        if milvus_client is None:
            raise RuntimeError("Milvus 客户端初始化失败")
        collection_name = MilvusConfig.book_chunks_collection
        if not milvus_client.has_collection(collection_name):
            self._create_collection(milvus_client, collection_name, len(dense_vector))

        rows = [self._to_row(chunk) for chunk in chunks]
        document_id = rows[0]["document_id"]
        if not document_id:
            raise ValueError("切片缺少 document_id")

        milvus_client.load_collection(collection_name=collection_name)
        # 同一文件重试时只替换自己的切片，不再按标题误删同名书的其他资料。
        milvus_client.delete(
            collection_name=collection_name,
            filter="document_id == {document_id}",
            filter_params={"document_id": document_id},
        )
        insert_result = milvus_client.insert(collection_name=collection_name, data=rows)
        ids = insert_result.get("ids") or []
        if len(ids) != len(chunks):
            raise RuntimeError("Milvus 返回的主键数量与切片数量不一致")
        for chunk, row_id in zip(chunks, ids):
            chunk["id"] = row_id
        return {"chunks": chunks}

    @staticmethod
    def _create_collection(milvus_client, collection_name: str, dim: int) -> None:
        """创建书籍切片 schema；使用新 Collection 避免原有数据无迁移地改字段。"""
        schema = milvus_client.create_schema(auto_id=True)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        for field_name, max_length in (
            ("chunk_id", 150), ("document_id", 100), ("book_id", 100),
            ("file_title", 500), ("source_filename", 500), ("title", 500),
            ("heading_path", 2000), ("parent_section_id", 150), ("section_id", 150),
            ("content", 10000), ("item_name", 500), ("book_title", 500),
            ("authors", 2000), ("content_type", 64), ("categories", 2000),
            ("tags", 2000), ("image_ids", 4000),
        ):
            schema.add_field(field_name=field_name, datatype=DataType.VARCHAR, max_length=max_length)
        schema.add_field(field_name="heading_level", datatype=DataType.INT64)
        schema.add_field(field_name="content_len", datatype=DataType.INT64)
        schema.add_field(field_name="part", datatype=DataType.INT64)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
        )
        milvus_client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )


def _demo():
    """最小自检：数组字段序列化且临时字段不会泄漏到持久化记录。"""
    row = NodeImportMilvus._to_row({
        "chunk_id": "d:s1:c0",
        "document_id": "d",
        "authors": ["作者甲"],
        "image_ids": ["img-1"],
        "dense_vector": [0.1],
        "sparse_vector": {1: 0.2},
        "temporary": "不能入库",
    })
    assert json.loads(row["authors"]) == ["作者甲"]
    assert json.loads(row["image_ids"]) == ["img-1"]
    assert "temporary" not in row


if __name__ == "__main__":
    _demo()
    logger.info("书籍切片持久化自检通过")

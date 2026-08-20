import re

from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger


class NodeBGEEmbedding(NodeBase):
    """把书籍、章节路径和正文组成检索文本，再生成稠密/稀疏混合向量。"""

    name = "node_bge_embedding"

    @staticmethod
    def _embedding_text(chunk: dict) -> str:
        """保留图片描述、移除对象存储 URL，避免无语义地址污染向量。"""
        content = re.sub(r"!\[(.*?)\]\([^)]*\)", r"图片：\1", str(chunk.get("content") or ""))
        authors = "、".join(chunk.get("authors") or [])
        fields = [
            f"书名：{chunk.get('book_title') or chunk.get('item_name') or ''}",
            f"作者：{authors}" if authors else "",
            f"资料类型：{chunk.get('content_type') or 'book_content'}",
            f"章节：{chunk.get('heading_path') or chunk.get('title') or ''}",
            content,
        ]
        return "\n".join(field for field in fields if field)

    def process(self, state: ImportGraphState):
        chunks = state.get("chunks") or []
        if not chunks:
            raise ValueError("chunks 不能为空")

        # 向量服务支持批量输入；一次调用可避免逐切片网络往返。
        embedding_list = embedding_encode([self._embedding_text(chunk) for chunk in chunks])
        dense_vectors = embedding_list.get("dense") or []
        sparse_vectors = embedding_list.get("sparse") or []
        if len(dense_vectors) != len(chunks) or len(sparse_vectors) != len(chunks):
            raise ValueError("向量服务返回数量与切片数量不一致")
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
            chunk["dense_vector"] = dense
            chunk["sparse_vector"] = sparse
        return {"chunks": chunks}


def _demo():
    """最小自检：图片描述保留，存储 URL 不进入向量文本。"""
    text = NodeBGEEmbedding._embedding_text({
        "book_title": "示例书",
        "heading_path": "上篇 / 第一章",
        "content": "见下图 ![人物关系](https://minio.local/a.png)",
    })
    assert "图片：人物关系" in text
    assert "https://" not in text


if __name__ == "__main__":
    _demo()
    logger.info("书籍向量文本自检通过")

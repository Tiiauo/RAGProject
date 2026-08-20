import json

from rag_engine.config.config import MilvusConfig
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState


class NodeSearchEmbedding(NodeBase):
    """在新版书籍切片库中执行混合检索，并完整保留引用所需元数据。"""

    name = "node_search_embedding"
    OUTPUT_FIELDS = [
        "chunk_id", "document_id", "book_id", "file_title", "source_filename",
        "title", "heading_path", "parent_section_id", "section_id", "heading_level",
        "content", "content_len", "item_name", "book_title", "authors",
        "content_type", "categories", "tags", "image_ids", "part",
    ]

    @staticmethod
    def _json_list(value) -> list:
        """新版字段存储为 JSON 字符串；异常旧数据按空数组处理。"""
        if isinstance(value, list):
            return value
        try:
            result = json.loads(value or "[]")
            return result if isinstance(result, list) else []
        except (json.JSONDecodeError, TypeError):
            return []

    @classmethod
    def build_filter(cls, state: QueryGraphState) -> tuple[str | None, dict | None]:
        """按可用条件逐项拼接 Milvus 表达式；没有条件即跨书检索。"""
        clauses = []
        params = {}
        book_ids = state.get("book_ids") or []
        item_names = state.get("item_names") or []
        content_types = state.get("content_types") or []
        if book_ids:
            clauses.append("book_id in {book_ids}")
            params["book_ids"] = book_ids
        elif item_names:
            # 兼容只写了旧 item_name 的过渡状态；正常新数据优先使用稳定 book_id。
            clauses.append("item_name in {item_names}")
            params["item_names"] = item_names
        if content_types:
            clauses.append("content_type in {content_types}")
            params["content_types"] = content_types
        return (" and ".join(clauses), params) if clauses else (None, None)

    @classmethod
    def normalize_hit(cls, hit: dict) -> dict:
        """把 Milvus hit 展平，后续融合和重排不得再丢弃这些引用字段。"""
        entity = dict(hit.get("entity") or {})
        for field in ("authors", "categories", "tags", "image_ids"):
            entity[field] = cls._json_list(entity.get(field))
        entity.update({
            "id": hit.get("id") or entity.get("id"),
            "score": hit.get("distance") or 0,
            "source": "local",
        })
        return entity

    def process(self, state: QueryGraphState):
        rewritten_query = str(state.get("rewritten_query") or "").strip()
        if not rewritten_query:
            return {"embedding_chunks": []}
        expr, params = self.build_filter(state)
        try:
            # 推荐先多召回再按 book_id 去重，普通问题维持原来的 10 条候选。
            limit = 30 if state.get("intent") == "book_recommendation" else 10
            results = hybrid_search(
                collection_name=MilvusConfig.book_chunks_collection,
                embedding=embedding_encode([rewritten_query]),
                ranker=(0.8, 0.2),
                limit=limit,
                output_fields=self.OUTPUT_FIELDS,
                expr=expr,
                expr_params=params,
            )
            return {"embedding_chunks": [self.normalize_hit(hit) for hit in (results[0] if results else [])]}
        except Exception as exc:
            # 查询服务即使暂未创建新版 Collection，也应返回“无本地结果”而不是让 SSE 永久挂起。
            logger.error(f"【{self.name}】执行失败，返回空召回结果: {exc}")
            return {"embedding_chunks": []}


def _demo():
    """最小自检：跨书、按书和按资料类型三种表达式正确生成。"""
    assert NodeSearchEmbedding.build_filter({}) == (None, None)
    expr, params = NodeSearchEmbedding.build_filter({
        "book_ids": ["b1"],
        "content_types": ["reading_note"],
    })
    assert expr == "book_id in {book_ids} and content_type in {content_types}"
    assert params == {"book_ids": ["b1"], "content_types": ["reading_note"]}


if __name__ == "__main__":
    _demo()
    logger.info("书籍混合检索过滤自检通过")

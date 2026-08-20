from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import HYDE_PROMPT
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.nodes.node_search_embedding import NodeSearchEmbedding
from rag_engine.retrieval.state import QueryGraphState


class NodeSearchEmbeddingHyde(NodeBase):
    """用假设答案补充正文型问题的召回；推荐和详情直接跳过该通道。"""

    name = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState):
        rewritten_query = str(state.get("rewritten_query") or "").strip()
        if not rewritten_query or state.get("intent") in {"book_recommendation", "book_detail"}:
            return {"hyde_embedding_chunks": []}

        try:
            llm = init_chat_model(
                model=LLMConfig.model,
                model_provider="openai",
                api_key=LLMConfig.api_key,
                base_url=LLMConfig.base_url,
                temperature=LLMConfig.temperature,
            )
            response = llm.invoke([
                {"role": "user", "content": HYDE_PROMPT.format(rewritten_query=rewritten_query)},
            ])
            merge_query = f"{rewritten_query}\n{response.content}"
            expr, params = NodeSearchEmbedding.build_filter(state)
            results = hybrid_search(
                collection_name=MilvusConfig.book_chunks_collection,
                embedding=embedding_encode([merge_query]),
                ranker=(0.8, 0.2),
                limit=10,
                output_fields=NodeSearchEmbedding.OUTPUT_FIELDS,
                expr=expr,
                expr_params=params,
            )
            chunks = [NodeSearchEmbedding.normalize_hit(hit) for hit in (results[0] if results else [])]
            return {"hyde_embedding_chunks": chunks}
        except Exception as exc:
            logger.error(f"【{self.name}】执行失败，返回空召回结果: {exc}")
            return {"hyde_embedding_chunks": []}


def _demo():
    """最小自检复用普通检索的 JSON 字段还原逻辑。"""
    hit = NodeSearchEmbedding.normalize_hit({
        "id": 1,
        "distance": 0.8,
        "entity": {"authors": '["作者甲"]', "image_ids": "[]"},
    })
    assert hit["authors"] == ["作者甲"] and hit["id"] == 1


if __name__ == "__main__":
    _demo()
    logger.info("HyDE 书籍检索自检通过")

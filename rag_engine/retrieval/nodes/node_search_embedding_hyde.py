from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import HYDE_PROMPT
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.infrastructure.to_json_format import to_json
from rag_engine.infrastructure.logger import logger
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.retrieval.base import NodeBase


class NodeSearchEmbeddingHyde(NodeBase):
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState):
        try:
            rewritten_query = state.get("rewritten_query")
            if not rewritten_query:
                logger.error("No rewritten query found in state")
                raise Exception("No rewritten query found in state")
            item_names = state.get("item_names")
            if not item_names:
                logger.error("No item names found in state")
                raise Exception("No item names found in state")

            llm = init_chat_model(
                model=LLMConfig.model,
                model_provider="openai",
                api_key=LLMConfig.api_key,
                base_url=LLMConfig.base_url,
                temperature=LLMConfig.temperature
            )
            messages = [
                {"role":"user", "content": HYDE_PROMPT.format(rewritten_query=rewritten_query)}
            ]

            response = llm.invoke(input=messages)
            merge_query = f"{rewritten_query} \n {response.content}"

            embeddings = embedding_encode([merge_query])
            collection_name = MilvusConfig.chunks_collection
            results = hybrid_search(
                collection_name=collection_name,
                embedding=embeddings,
                ranker=(0.8, 0.2),
                limit=10,
                output_fields=["id","file_title","title","content","item_name"],
                expr="item_name in {item_names}",
                expr_params={"item_names": item_names}
            )
            hyde_embedding_chunks = [
                {
                    "id": result.get("id"),
                    "file_title": result.get("entity", {}).get("file_title"),
                    "title": result.get("entity", {}).get("title"),
                    "content": result.get("entity", {}).get("content"),
                    "item_name": result.get("entity", {}).get("item_name"),
                    "score": result.get("distance"),
                    "source": "local"
                }
                for result in results[0]
            ]

            return {
                "hyde_embedding_chunks": hyde_embedding_chunks,
            }
        except Exception as e:
            logger.error(f"【{self.name}】执行失败，返回空召回结果: {e}")
            return {"hyde_embedding_chunks": []}

if __name__ == "__main__":
    init_state = {
        "rewritten_query": "关于BrotherHAK180烫金机如何使用",
        "item_names": ["HAK180烫金机"]
    }
    node_search_embedding = NodeSearchEmbeddingHyde()
    result = node_search_embedding(init_state)
    logger.info(to_json(result))
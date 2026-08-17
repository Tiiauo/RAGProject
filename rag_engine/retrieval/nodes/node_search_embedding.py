from rag_engine.config.config import MilvusConfig
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.infrastructure.to_json_format import to_json
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger


class NodeSearchEmbedding(NodeBase):
    """
   节点功能：基于已确认主体名+改写后的用户问题，执行Milvus向量数据库混合检索
   """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding"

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

            embeddings = embedding_encode([rewritten_query])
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

            embedding_chunks = [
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
                "embedding_chunks": embedding_chunks,
            }
        except Exception as e:
            logger.error(f"【{self.name}】执行失败，返回空召回结果: {e}")
            return {"embedding_chunks": []}


if __name__ == "__main__":
    init_state = {
        "rewritten_query": "关于BrotherHAK180烫金机如何使用",
        "item_names": ["HAK180烫金机"]
    }
    node_search_embedding = NodeSearchEmbedding()
    result = node_search_embedding(init_state)
    logger.info(to_json(result))
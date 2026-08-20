from tavily import TavilyClient

from rag_engine.config.config import TavilyConfig
from rag_engine.infrastructure.to_json_format import to_json
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger



class NodeWebSearchMcp(NodeBase):
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState):
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        if not TavilyConfig.enabled:
            return {"web_search_docs": []}
        try:
            rewritten_query = state.get("rewritten_query")
            if not rewritten_query:
                logger.error("No rewritten query found in state")
                raise Exception("No rewritten query found in state")

            tavily_client = TavilyClient(api_key=TavilyConfig.api_key)
            response = tavily_client.search(
                query=rewritten_query,
                search_depth="basic",
                topic="general",
                max_results=10,
            )

            web_search_docs = [
                {
                    "title": result.get("title"),
                    "url": result.get("url"),
                    "content": result.get("content"),
                    "source": "web"
                }
                for result in response.get("results") or []
            ]

            return {
                "web_search_docs": web_search_docs
            }
        except Exception as e:
            logger.error(f"【{self.name}】执行失败，返回空 Web 召回结果: {e}")
            return {"web_search_docs": []}

if __name__ == "__main__":

    init_state = {
        "rewritten_query": "关于BrotherHAK180烫金机如何使用"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    logger.info(to_json(result))

from langgraph.graph import StateGraph

from rag_engine.config.config import TavilyConfig
from rag_engine.infrastructure.mongo_client_tool import get_chat_history_repository
from rag_engine.retrieval.nodes.node_answer_output import NodeAnswerOutput
from rag_engine.retrieval.nodes.node_item_name_confirm import NodeItemNameConfirm
from rag_engine.retrieval.nodes.node_rerank import NodeRerank
from rag_engine.retrieval.nodes.node_rrf import NodeRrf
from rag_engine.retrieval.nodes.node_search_embedding import NodeSearchEmbedding
from rag_engine.retrieval.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from rag_engine.retrieval.nodes.node_web_search_mcp import NodeWebSearchMcp
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.to_json_format import to_json


class QueryMainGraphRunner:
    def __init__(self):
        self.history_repo = get_chat_history_repository()
        self.builder = StateGraph(state_schema=QueryGraphState)
        self.add_nodes()
        self.add_edges()
        self.graph = None


    def add_nodes(self):
        self.builder.add_node(NodeItemNameConfirm.name, NodeItemNameConfirm(self.history_repo))
        self.builder.add_node(NodeWebSearchMcp.name, NodeWebSearchMcp())
        self.builder.add_node(NodeSearchEmbeddingHyde.name, NodeSearchEmbeddingHyde())
        self.builder.add_node(NodeSearchEmbedding.name, NodeSearchEmbedding())
        self.builder.add_node(NodeRrf.name, NodeRrf())
        self.builder.add_node(NodeRerank.name, NodeRerank())
        self.builder.add_node(NodeAnswerOutput.name, NodeAnswerOutput(self.history_repo))

    def add_edges(self):
        self.builder.set_entry_point(NodeItemNameConfirm.name)
        self.builder.add_conditional_edges(NodeItemNameConfirm.name, self.after_item_name_confirm_router)
        self.builder.add_edge(NodeWebSearchMcp.name, NodeRrf.name)
        self.builder.add_edge(NodeSearchEmbeddingHyde.name, NodeRrf.name)
        self.builder.add_edge(NodeSearchEmbedding.name, NodeRrf.name)
        self.builder.add_edge(NodeRrf.name, NodeRerank.name)
        self.builder.add_edge(NodeRerank.name, NodeAnswerOutput.name)
        self.builder.set_finish_point(NodeAnswerOutput.name)

    def after_item_name_confirm_router(self, state: QueryGraphState):
        answer = state.get("answer","")
        if answer:
            return NodeAnswerOutput.name
        # 默认仅使用本地书库；只有显式开启 WEB_SEARCH_ENABLED 才增加外网召回。
        targets = [NodeSearchEmbedding.name, NodeSearchEmbeddingHyde.name]
        if TavilyConfig.enabled:
            targets.append(NodeWebSearchMcp.name)
        return targets

    def run(self,state):
        if self.graph is None:
            self.graph = self.builder.compile()
        return self.graph.invoke(state)

    @classmethod
    def create_and_run(cls,state):
        return cls().run(state)

if __name__ == "__main__":
    init_state = {
        "session_id": "test_session",
        "original_query": "烫金机hak180如何使用",
    }
    res = QueryMainGraphRunner.create_and_run(init_state)
    logger.info(to_json(res))

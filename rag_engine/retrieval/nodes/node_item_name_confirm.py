import json

from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import ITEM_NAME_EXTRACT_SYSTEM_PROMPT,ITEM_NAME_EXTRACT_TEMPLATE
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.infrastructure.mongo_client_tool import ChatHistoryRepository,get_chat_history_repository
from rag_engine.infrastructure.to_json_format import to_json
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"

    def __init__(self, history_repo: ChatHistoryRepository):
        super().__init__()
        self.history_repo = history_repo

    def validate_state(self, state: QueryGraphState):
        """校验节点输入并返回会话 ID 和原始问题。"""
        session_id = state.get("session_id", "")
        original_query = state.get("original_query", "")
        if not session_id:
            logger.error("session_id is empty")
            raise ValueError("session_id is empty")
        if not original_query:
            logger.error("original_query is empty")
            raise ValueError("original_query is empty")

        return session_id, original_query

    def prepare_history(self, session_id, original_query):
        """保存当前问题，并将最近的会话历史整理为 LLM 上下文。"""
        message_id = self.history_repo.add_or_update_history(session_id, "user", original_query)
        history = self.history_repo.get_recent_history(session_id)
        history_content = "\n".join(
            f"{message.get('role', '')}: {message.get('text', '')}"
            for message in reversed(history)
        )

        return message_id, history_content

    def extract_item_information(self, history_content, original_query):
        """调用 LLM，从会话中提取商品名称并改写用户问题。"""
        llm = init_chat_model(
            model=LLMConfig.model,
            model_provider="openai",
            api_key=LLMConfig.api_key,
            base_url=LLMConfig.base_url,
            temperature=LLMConfig.temperature,
        )

        messages = [
            {"role": "system", "content": ITEM_NAME_EXTRACT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ITEM_NAME_EXTRACT_TEMPLATE.format(
                    history_text=history_content,
                    original_query=original_query,
                ),
            },
        ]

        response = llm.invoke(input=messages)
        try:
            res_json = response.content
            if res_json.startswith("```json"):
                res_json = res_json[7:-3]
            res_dict = json.loads(res_json)
        except Exception as e:
            logger.warning(f"LLM 返回内容无法解析为 JSON，回退使用原始问题: {e}")
            return [], original_query
        item_names = res_dict.get("item_names", [])
        rewritten_query = res_dict.get("rewritten_query", "")

        if item_names:
            item_names = [
                item_name.replace("\n", "").replace(" ", "").replace("\t", "")
                for item_name in item_names
            ]
            item_names = [item_name for item_name in item_names if item_name]
        else:
            item_names = []
        if not rewritten_query:
            rewritten_query = original_query

        return item_names, rewritten_query

    def search_item_candidates(self, item_names):
        """对提取出的商品名称执行混合检索并整理候选结果。"""
        if not item_names:
            return []

        embedding = embedding_encode(item_names)
        collection_name = MilvusConfig.item_collection
        search_result = hybrid_search(
            collection_name,
            embedding,
            ranker=(0.8, 0.2),
            limit=10,
            output_fields=["item_name"],
        )

        return [
            {
                "original_item_name": original_item_name,
                "search_item_name": hit.get("entity", {}).get("item_name", ""),
                "score": hit.get("distance"),
            }
            for original_item_name, hits in zip(item_names, search_result)
            for hit in hits
        ]

    def resolve_item_candidates(self, search_item_names):
        """根据候选分数确定最终商品名称或生成确认提示。"""
        confirm_item_names = []
        option_item_names = []
        for item in search_item_names:
            score = item.get("score") or 0
            search_item_name = item.get("search_item_name")
            if not search_item_name:
                continue
            if score >= 0.85:
                if search_item_name not in confirm_item_names:
                    confirm_item_names.append(search_item_name)
            elif score >= 0.6:
                if search_item_name not in option_item_names:
                    option_item_names.append(search_item_name)

        if confirm_item_names:
            final_item_names = confirm_item_names
            answer = ""
        elif option_item_names:
            final_item_names = []
            option_text = "\n".join(option_item_names)
            answer = f"请从以下选项中选择一个商品名称进行确认：{option_text}"
        else:
            final_item_names = []
            answer = "无法确认商品名称，请重新描述。"

        return final_item_names, answer

    def save_processing_result(
        self,
        session_id,
        message_id,
        final_item_names,
        rewritten_query,
        answer,
    ):
        """保存助手消息和本次商品确认结果，并返回最新会话历史。"""
        if answer:
            message_id = self.history_repo.add_or_update_history(session_id, "assistant", answer)
        history = self.history_repo.get_recent_history(session_id)
        ids = [message.get("_id") for message in history]
        if ids:
            self.history_repo.update_item_names_and_query(ids, final_item_names, rewritten_query)

        history = self.history_repo.get_recent_history(session_id)
        history = list(reversed(history))

        return message_id, history

    def process(self, state: QueryGraphState):
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        session_id, original_query = self.validate_state(state)
        message_id, history_content = self.prepare_history(session_id, original_query)
        item_names, rewritten_query = self.extract_item_information(
            history_content,
            original_query,
        )
        search_item_names = self.search_item_candidates(item_names)
        final_item_names, answer = self.resolve_item_candidates(search_item_names)
        message_id, history = self.save_processing_result(
            session_id,
            message_id,
            final_item_names,
            rewritten_query,
            answer,
        )

        return {
            "session_id": session_id,
            "message_id": message_id,
            "original_query": original_query,
            "answer": answer,
            "item_names": final_item_names,
            "rewritten_query": rewritten_query,
            "history": history,
        }


if __name__ == '__main__':
    # 模拟会话历史
    repo = get_chat_history_repository()
    session_id = "test_001"
    repo.add_or_update_history(session_id, "user", "咨询下烫金机。")
    repo.add_or_update_history(session_id, "assistant", "您好。请问是哪个型号")
    repo.add_or_update_history(session_id, "user", "hak180")
    repo.add_or_update_history(session_id, "assistant", "具体有什么问题呢？")

    # 初始化图状态
    init_state = {
        "session_id": "test_001",
        "original_query": "咋用？"
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm(repo)
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)
    # 将返回的图状态进行json序列化
    logger.info(to_json(result))

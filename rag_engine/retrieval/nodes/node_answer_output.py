import re

from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig
from rag_engine.config.prompt import ANSWER_PROMPT
from rag_engine.infrastructure.task_utils import put_data
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger



class NodeAnswerOutput(NodeBase):
    """
    节点功能: 答案生成
    """
    def __init__(self, history_repo):
        """
        初始化节点
        """
        super().__init__()
        self.history_repo = history_repo

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_answer_output"

    def process(self, state: QueryGraphState):
        task_id = state.get("task_id")
        answer = state.get("answer")
        if answer:
            put_data(task_id, event="final", data= {"answer": answer})
        else:
            chunks = state.get("reranked_docs")

            content_str = ""
            for idx,chunk in enumerate(chunks, start=1):
                title = chunk.get("title")
                content = chunk.get("content")
                url = chunk.get("url")
                source = chunk.get("source")

                content_str += f"{idx}. {source}\n{url}\n{title}\n{content}\n\n"

            history = self.history_repo.get_recent_history(task_id)
            history_content = "\n".join(
                f"{message.get('role', '')}: {message.get('content', '')}"
                for message in reversed(history)
            )

            item_names = state.get("item_names")
            item_names_str = "\n".join(item_names)
            rewritten_query = state.get("rewritten_query")
            messages = [
                {
                    "role": "user",
                    "content": ANSWER_PROMPT.format(
                        context=content_str,
                        history=history_content,
                        item_names=item_names_str,
                        question=rewritten_query
                    )
                }
            ]

            llm = init_chat_model(
                model=LLMConfig.model,
                model_provider="openai",
                api_key=LLMConfig.api_key,
                base_url=LLMConfig.base_url,
                temperature=LLMConfig.temperature,
            )

            response = llm.stream(input=messages)
            answer = ""
            for res in response:
                put_data(task_id, event="delta", data={"delta":res.content})
                answer += res.content

            seen = set()  # 用于去重，避免同一张图片重复出现
            md_img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
            for i, doc in enumerate(chunks):
                # 检查 text 字段中的 Markdown 图片 (主要针对 Local Chunk)
                text = doc.get("content")
                matches = md_img_pattern.findall(text)  # 找所有的和正则匹配的元素放到列表
                for img_url in matches:
                    img_url = img_url.strip()
                    if img_url and img_url not in seen:
                        seen.add(img_url)
            images = list(seen)

            if answer:
                session_id = state.get("session_id")
                self.history_repo.add_or_update_history(
                    session_id=session_id,
                    role="assistant",
                    text=answer,
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                    img_url=images
                )
            put_data(task_id, "final", {"image_urls": images})

        return {
            "answer": answer
        }





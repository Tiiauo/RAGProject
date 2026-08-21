import json

from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import ITEM_NAME_EXTRACT_SYSTEM_PROMPT, ITEM_NAME_EXTRACT_TEMPLATE
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.milvus_tool import hybrid_search
from rag_engine.infrastructure.mongo_client_tool import ChatHistoryRepository, get_book_repository
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState


class NodeItemNameConfirm(NodeBase):
    """复用旧主体确认节点完成意图识别、书名消歧和独立问题改写。"""

    name = "node_item_name_confirm"
    INTENTS = {
        "book_recommendation", "book_detail", "content_search",
        "reading_note", "faq", "knowledge_qa",
    }
    CONTENT_TYPES = {
        "book_content", "book_intro", "author_intro", "reading_note",
        "recommendation", "review_summary", "faq",
    }
    DEFAULT_TYPES = {
        "book_recommendation": ["book_intro", "recommendation", "review_summary", "book_content"],
        "book_detail": ["book_intro", "author_intro", "book_content"],
        "content_search": ["book_content"],
        "reading_note": ["reading_note"],
        "faq": ["faq"],
    }

    def __init__(self, history_repo: ChatHistoryRepository):
        super().__init__()
        self.history_repo = history_repo
        self.book_repo = get_book_repository()

    @staticmethod
    def _book_view(book: dict) -> dict:
        """只暴露页面需要的书籍字段，避免把 Mongo 内嵌图片和内部字段塞进 SSE。"""
        documents = [
            {
                "document_id": item.get("document_id"),
                "source_filename": item.get("source_filename"),
                "content_type": item.get("content_type"),
            }
            for item in book.get("documents") or []
        ]
        return {
            key: book.get(key)
            for key in (
                "book_id", "book_title", "authors", "isbn", "publisher",
                "publication_date", "categories", "tags", "summary",
            )
        } | {"documents": documents}

    @staticmethod
    def _parse_model_json(content: str, original_query: str) -> dict:
        """在模型格式异常时退回通用问答，保证查询链仍然可运行。"""
        content = str(content or "").strip()
        if content.startswith("```json") and content.endswith("```"):
            content = content[7:-3].strip()
        elif content.startswith("```") and content.endswith("```"):
            content = content[3:-3].strip()
        try:
            result = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return {
                "item_names": [],
                "rewritten_query": original_query,
                "intent": "knowledge_qa",
                "content_types": [],
            }
        if not isinstance(result, dict):
            return {
                "item_names": [],
                "rewritten_query": original_query,
                "intent": "knowledge_qa",
                "content_types": [],
            }
        return result

    def _extract_query(self, history_content: str, original_query: str) -> dict:
        llm = init_chat_model(
            model=LLMConfig.model,
            model_provider="openai",
            api_key=LLMConfig.api_key,
            base_url=LLMConfig.base_url,
            temperature=LLMConfig.temperature,
        )
        response = llm.invoke([
            {"role": "system", "content": ITEM_NAME_EXTRACT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ITEM_NAME_EXTRACT_TEMPLATE.format(
                    history_text=history_content,
                    original_query=original_query,
                ),
            },
        ])
        result = self._parse_model_json(response.content, original_query)

        # LLM 是非可信边界：键名、字符串数组和枚举值均在此处收紧。
        names = result.get("item_names")
        names = names if isinstance(names, list) else []
        names = [name.strip() for name in names if isinstance(name, str) and name.strip()]
        names = list(dict.fromkeys(names))
        intent = str(result.get("intent") or "knowledge_qa")
        intent = intent if intent in self.INTENTS else "knowledge_qa"
        content_types = result.get("content_types")
        content_types = content_types if isinstance(content_types, list) else []
        content_types = [item for item in content_types if item in self.CONTENT_TYPES]
        content_types = list(dict.fromkeys(content_types)) or self.DEFAULT_TYPES.get(intent, [])
        rewritten_query = str(result.get("rewritten_query") or original_query).strip()
        return {
            "item_names": names,
            "rewritten_query": rewritten_query,
            "intent": intent,
            "content_types": content_types,
        }

    @staticmethod
    def _search_title_candidates(item_names: list[str]) -> list[dict]:
        """书名无法精确命中 Mongo 时，复用原主体向量索引做模糊纠错。"""
        if not item_names:
            return []
        try:
            results = hybrid_search(
                MilvusConfig.item_collection,
                embedding_encode(item_names),
                ranker=(0.8, 0.2),
                limit=10,
                output_fields=["item_name"],
            )
        except Exception as exc:
            logger.warning(f"书名候选检索失败，按无候选处理: {exc}")
            return []
        return [
            {
                "original": original,
                "name": hit.get("entity", {}).get("item_name", ""),
                "score": hit.get("distance") or 0,
            }
            for original, hits in zip(item_names, results)
            for hit in hits
        ]

    @staticmethod
    def _resolve_candidates(candidates: list[dict]) -> tuple[list[str], list[str]]:
        """每个原书名只自动采用最高分；中等置信候选交给用户确认。"""
        confirmed = []
        options = []
        grouped = {}
        for candidate in candidates:
            grouped.setdefault(candidate.get("original"), []).append(candidate)
        for group in grouped.values():
            ranked = sorted(group, key=lambda item: item.get("score", 0), reverse=True)
            best = ranked[0] if ranked else {}
            if best.get("name") and best.get("score", 0) >= 0.85:
                if best["name"] not in confirmed:
                    confirmed.append(best["name"])
                continue
            for candidate in ranked:
                name = candidate.get("name")
                if name and candidate.get("score", 0) >= 0.6 and name not in options:
                    options.append(name)
        return confirmed, options

    def process(self, state: QueryGraphState):
        session_id = str(state.get("session_id") or "").strip()
        original_query = str(state.get("original_query") or "").strip()
        if not session_id or not original_query:
            raise ValueError("session_id 和 original_query 不能为空")

        # 先保存本轮用户消息，再按时间正序提供给模型，使“第二本”“它”等指代可被消解。
        user_message_id = self.history_repo.add_or_update_history(session_id, "user", original_query)
        history = self.history_repo.get_recent_history(session_id)
        history_lines = []
        for message in reversed(history):
            text = str(message.get("text") or "")
            recommendations = message.get("recommendations") or []
            if recommendations:
                # 把结构化推荐顺序显式提供给模型，支持用户追问“第二本”。
                order = "；".join(
                    f"{index}.《{item.get('book_title') or ''}》"
                    for index, item in enumerate(recommendations, start=1)
                )
                text = f"{text}\n推荐顺序：{order}"
            history_lines.append(f"{message.get('role', '')}: {text}")
        history_content = "\n".join(history_lines)
        query = self._extract_query(history_content, original_query)

        # 逐个解析书名，避免多书比较时“一本精确命中”掩盖另一本拼写错误。
        books_by_id = {}
        resolved_names = []
        missing_names = []
        for name in query["item_names"]:
            matches = self.book_repo.find_by_titles([name])
            if matches:
                resolved_names.append(matches[0].get("book_title") or name)
                books_by_id.update({book["book_id"]: book for book in matches})
            else:
                missing_names.append(name)

        if missing_names:
            confirmed, options = self._resolve_candidates(self._search_title_candidates(missing_names))
            if confirmed:
                resolved_names.extend(confirmed)
                matches = self.book_repo.find_by_titles(confirmed)
                books_by_id.update({book["book_id"]: book for book in matches})
            elif options:
                answer = "请确认要查询的书籍：\n" + "\n".join(f"- {name}" for name in options)
                return self._finish_early(session_id, user_message_id, original_query, query, answer)
            else:
                answer = f"本地书库中没有找到《{'》《'.join(missing_names)}》，请检查书名或先导入资料。"
                return self._finish_early(session_id, user_message_id, original_query, query, answer)
        query["item_names"] = list(dict.fromkeys(resolved_names))
        books = list(books_by_id.values())

        # 推荐和通用问答允许跨书检索；详情意图没有书名时才必须追问。
        if query["intent"] == "book_detail" and not books:
            return self._finish_early(
                session_id,
                user_message_id,
                original_query,
                query,
                "请告诉我要查看的书名。",
            )

        if query["intent"] == "book_detail" and len(books) > 1:
            options = [
                f"{book.get('book_title')}（{'、'.join(book.get('authors') or []) or '作者未知'}）"
                for book in books
            ]
            return self._finish_early(
                session_id,
                user_message_id,
                original_query,
                query,
                "存在同名书，请确认：\n" + "\n".join(f"- {item}" for item in options),
            )

        book_ids = [book["book_id"] for book in books]
        book_detail = self._book_view(books[0]) if query["intent"] == "book_detail" and books else None
        self.history_repo.add_or_update_history(
            session_id,
            "user",
            original_query,
            rewritten_query=query["rewritten_query"],
            item_names=query["item_names"],
            intent=query["intent"],
            _id=user_message_id,
        )

        print(query["rewritten_query"])
        return {
            "session_id": session_id,
            "message_id": user_message_id,
            "original_query": original_query,
            "rewritten_query": query["rewritten_query"],
            "item_names": query["item_names"],
            "intent": query["intent"],
            "content_types": query["content_types"],
            "book_ids": book_ids,
            "book_detail": book_detail,
            "answer": "",
            "history": list(reversed(self.history_repo.get_recent_history(session_id))),
            "source_scope": "local",
        }

    def _finish_early(
        self,
        session_id: str,
        user_message_id,
        original_query: str,
        query: dict,
        answer: str,
    ) -> dict:
        """统一保存需要用户确认的短路分支，避免两种 final 数据结构分叉。"""
        self.history_repo.add_or_update_history(
            session_id,
            "user",
            original_query,
            rewritten_query=query["rewritten_query"],
            item_names=query["item_names"],
            intent=query["intent"],
            _id=user_message_id,
        )
        assistant_id = self.history_repo.add_or_update_history(
            session_id,
            "assistant",
            answer,
            rewritten_query=query["rewritten_query"],
            item_names=query["item_names"],
            intent=query["intent"],
        )
        return {
            "session_id": session_id,
            "message_id": assistant_id,
            "original_query": original_query,
            "rewritten_query": query["rewritten_query"],
            "item_names": query["item_names"],
            "intent": query["intent"],
            "content_types": query["content_types"],
            "book_ids": [],
            "answer": answer,
            "history": list(reversed(self.history_repo.get_recent_history(session_id))),
            "source_scope": "local",
        }


def _demo():
    """最小自检：模型输出类型、枚举和缺失值均被安全收紧。"""
    parsed = NodeItemNameConfirm._parse_model_json("not-json", "原问题")
    assert parsed["rewritten_query"] == "原问题"
    confirmed, options = NodeItemNameConfirm._resolve_candidates([
        {"original": "三体", "name": "三体", "score": 0.9},
        {"original": "流浪地球", "name": "流浪地球", "score": 0.7},
    ])
    assert confirmed == ["三体"] and options == ["流浪地球"]


if __name__ == "__main__":
    _demo()
    logger.info("查询意图与书名解析自检通过")

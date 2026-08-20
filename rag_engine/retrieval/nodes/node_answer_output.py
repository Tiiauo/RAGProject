from langchain.chat_models import init_chat_model

from rag_engine.config.config import LLMConfig
from rag_engine.config.prompt import ANSWER_PROMPT
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.mongo_client_tool import get_book_repository
from rag_engine.infrastructure.task_utils import put_data
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState


class NodeAnswerOutput(NodeBase):
    """生成答案，并由确定性代码组装引用、图片和书籍卡片数据。"""

    name = "node_answer_output"

    def __init__(self, history_repo):
        super().__init__()
        self.history_repo = history_repo
        self.book_repo = get_book_repository()

    @staticmethod
    def _assemble_citations(docs: list[dict]) -> tuple[list[dict], dict[str, str], list[dict]]:
        """按重排顺序生成稳定引用号；模型只引用编号，不能自行创建来源。"""
        citations = []
        image_to_citation = {}
        search_hits = []
        for index, doc in enumerate(docs, start=1):
            citation_id = f"c{index}"
            chapter = doc.get("heading_path") or doc.get("title") or ""
            excerpt = str(doc.get("content") or "").strip()[:260]
            citation = {
                "citation_id": citation_id,
                "book_id": doc.get("book_id"),
                "book_title": doc.get("book_title") or doc.get("item_name") or doc.get("title"),
                "document_id": doc.get("document_id"),
                "document_type": doc.get("content_type"),
                "source_filename": doc.get("source_filename"),
                "chapter": chapter,
                "chunk_id": doc.get("chunk_id"),
                "excerpt": excerpt,
                "score": doc.get("rerank_score") or doc.get("score") or 0,
                "source": doc.get("source") or "local",
            }
            if doc.get("source") == "web":
                citation["url"] = doc.get("url")
            citations.append(citation)
            search_hits.append({
                "citation_id": citation_id,
                "book_id": citation["book_id"],
                "book_title": citation["book_title"],
                "chapter": chapter,
                "document_type": citation["document_type"],
                "score": citation["score"],
            })
            for image_id in doc.get("image_ids") or []:
                # 同一图片出现在重叠切片时归属第一条、也是排序最高的引用。
                image_to_citation.setdefault(image_id, citation_id)
        return citations, image_to_citation, search_hits

    def _resolve_images(self, docs: list[dict], image_to_citation: dict[str, str]) -> list[dict]:
        """从 Mongo 元数据取图，不再依赖模型答案或 Markdown 正则猜测图片关系。"""
        image_ids = list(image_to_citation)
        book_ids = list(dict.fromkeys(doc.get("book_id") for doc in docs if doc.get("book_id")))
        images = self.book_repo.get_images(book_ids, image_ids)
        return [
            {
                "image_id": image.get("image_id"),
                "citation_id": image_to_citation.get(image.get("image_id")),
                "url": image.get("url"),
                "description": image.get("description") or "",
                "file_name": image.get("file_name") or "",
            }
            for image in images
            if image.get("url")
        ]

    @staticmethod
    def _context(docs: list[dict], citations: list[dict], book_detail: dict | None) -> str:
        """把引用号直接绑定到参考片段，确保答案中的 [cN] 可回溯。"""
        parts = []
        if book_detail:
            parts.append(
                "书籍详情："
                f"书名={book_detail.get('book_title') or ''}；"
                f"作者={'、'.join(book_detail.get('authors') or [])}；"
                f"出版社={book_detail.get('publisher') or ''}；"
                f"出版日期={book_detail.get('publication_date') or ''}；"
                f"ISBN={book_detail.get('isbn') or ''}；"
                f"简介={book_detail.get('summary') or ''}"
            )
        for doc, citation in zip(docs, citations):
            parts.append(
                f"[{citation['citation_id']}] "
                f"书名：{citation.get('book_title') or ''}\n"
                f"章节：{citation.get('chapter') or ''}\n"
                f"资料类型：{citation.get('document_type') or ''}\n"
                f"内容：{doc.get('content') or ''}"
            )
        return "\n\n".join(parts)

    def process(self, state: QueryGraphState):
        task_id = state.get("task_id")
        session_id = state.get("session_id")
        intent = state.get("intent") or "knowledge_qa"
        docs = state.get("reranked_docs") or []
        citations, image_to_citation, search_hits = self._assemble_citations(docs)
        images = self._resolve_images(docs, image_to_citation)
        recommendations = state.get("recommendations") or []
        book_detail = state.get("book_detail")
        source_scope = "local+web" if any(doc.get("source") == "web" for doc in docs) else "local"

        # 书名确认等短路答案已在上游保存；这里仅补齐统一结构，不重复写历史。
        answer = str(state.get("answer") or "")
        should_save = not answer
        if not answer and not docs and not book_detail:
            answer = "本地书库中暂未检索到可以回答该问题的资料。"
        elif not answer:
            history = self.history_repo.get_recent_history(session_id)
            history_content = "\n".join(
                f"{message.get('role', '')}: {message.get('text', '')}"
                for message in reversed(history)
            )
            messages = [{
                "role": "user",
                "content": ANSWER_PROMPT.format(
                    context=self._context(docs, citations, book_detail),
                    history=history_content,
                    item_names="\n".join(state.get("item_names") or []),
                    question=state.get("rewritten_query") or state.get("original_query") or "",
                ),
            }]
            llm = init_chat_model(
                model=LLMConfig.model,
                model_provider="openai",
                api_key=LLMConfig.api_key,
                base_url=LLMConfig.base_url,
                temperature=LLMConfig.temperature,
            )
            for response in llm.stream(input=messages):
                delta = str(response.content or "")
                if delta:
                    put_data(task_id, event="delta", data={"delta": delta})
                    answer += delta

        structured = {
            "answer": answer,
            "intent": intent,
            "recommendations": recommendations,
            "book_detail": book_detail,
            "search_hits": search_hits,
            "citations": citations,
            "images": images,
            "image_urls": [image["url"] for image in images],
            "source_scope": source_scope,
        }
        if should_save:
            self.history_repo.add_or_update_history(
                session_id=session_id,
                role="assistant",
                text=answer,
                rewritten_query=state.get("rewritten_query"),
                item_names=state.get("item_names") or [],
                image_urls=structured["image_urls"],
                intent=intent,
                recommendations=recommendations,
                book_detail=book_detail,
                search_hits=search_hits,
                citations=citations,
                images=images,
                source_scope=source_scope,
            )
        logger.info(f"已生成 {len(citations)} 条引用和 {len(images)} 张关联图片")
        return {**structured, "structured_response": structured}


def _demo():
    """最小自检：引用顺序稳定，重叠图片绑定最高排序引用。"""
    citations, image_map, hits = NodeAnswerOutput._assemble_citations([
        {"chunk_id": "a", "book_title": "书甲", "image_ids": ["i1"], "content": "甲"},
        {"chunk_id": "b", "book_title": "书甲", "image_ids": ["i1", "i2"], "content": "乙"},
    ])
    assert [item["citation_id"] for item in citations] == ["c1", "c2"]
    assert image_map == {"i1": "c1", "i2": "c2"}
    assert len(hits) == 2


if __name__ == "__main__":
    _demo()
    logger.info("结构化引用组装自检通过")

from rag_engine.config.config import RERANK_GAP_ABS, RERANK_GAP_RATIO, RERANK_MAX_TOPK, RERANK_MIN_TOPK
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.mongo_client_tool import get_book_repository
from rag_engine.infrastructure.reranker_tool import text_rerank
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState


class NodeRerank(NodeBase):
    """对候选正文重排，同时保留书籍、章节、图片和引用元数据。"""

    name = "node_rerank"

    @staticmethod
    def _cut_at_score_cliff(results: list[dict]) -> list[dict]:
        """保留原断崖策略，但保护零分除法并限制上下界。"""
        real_max = min(RERANK_MAX_TOPK, len(results))
        real_min = min(RERANK_MIN_TOPK, len(results))
        for index in range(real_min, real_max):
            previous = results[index - 1]["score"]
            current = results[index]["score"]
            gap = abs(current - previous)
            ratio = gap / (abs(previous) + 1e-6)
            if gap > RERANK_GAP_ABS or ratio > RERANK_GAP_RATIO:
                return results[:index]
        return results[:real_max]

    @staticmethod
    def _recommendations(docs: list[dict]) -> list[dict]:
        """每本书只取最高分证据，避免推荐列表被同一本书的多个章节占满。"""
        best_by_book = {}
        for doc in docs:
            book_id = doc.get("book_id")
            if book_id and book_id not in best_by_book:
                best_by_book[book_id] = doc
        if not best_by_book:
            return []

        books = get_book_repository().get_by_ids(list(best_by_book))
        cards = []
        for book in books:
            evidence = best_by_book[book["book_id"]]
            cards.append({
                "book_id": book.get("book_id"),
                "book_title": book.get("book_title"),
                "authors": book.get("authors") or [],
                "categories": book.get("categories") or [],
                "tags": book.get("tags") or [],
                "summary": book.get("summary") or "",
                "reason": str(evidence.get("content") or "")[:180],
                "score": evidence.get("rerank_score") or 0,
            })
        cards.sort(key=lambda item: item["score"], reverse=True)
        return cards[:5]

    def process(self, state: QueryGraphState):
        candidates = (state.get("rrf_chunks") or []) + (state.get("web_search_docs") or [])
        if not candidates:
            logger.info(f"【{self.name}】没有可用于重排的候选文档")
            return {"reranked_docs": [], "recommendations": []}

        # 重排服务只需要文本；返回的 index 再映射到原对象，元数据不会被降维丢失。
        texts = [str(doc.get("content") or "") for doc in candidates]
        results = self._cut_at_score_cliff(
            text_rerank(state.get("rewritten_query") or "", texts, len(texts))
        )
        reranked_docs = []
        for result in results:
            index = result.get("index")
            if not isinstance(index, int) or not 0 <= index < len(candidates):
                logger.warning(f"重排服务返回非法候选下标: {index}")
                continue
            reranked_docs.append({
                **candidates[index],
                "score": result["score"],
                "rerank_score": result["score"],
            })

        recommendations = (
            self._recommendations(reranked_docs)
            if state.get("intent") == "book_recommendation"
            else []
        )
        return {"reranked_docs": reranked_docs, "recommendations": recommendations}


def _demo():
    """最小自检：断崖后至少保留最小结果数，且不会改变原排序对象。"""
    results = [
        {"index": 0, "score": 0.9},
        {"index": 1, "score": 0.85},
        {"index": 2, "score": 0.8},
        {"index": 3, "score": 0.1},
    ]
    assert NodeRerank._cut_at_score_cliff(results) == results[:3]


if __name__ == "__main__":
    _demo()
    logger.info("书籍候选重排自检通过")

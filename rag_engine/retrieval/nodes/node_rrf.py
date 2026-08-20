from collections import Counter

from rag_engine.config.config import K
from rag_engine.infrastructure.logger import logger
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState


class NodeRrf(NodeBase):
    """用倒数排名融合普通向量与 HyDE 两路本地召回。"""

    name = "node_rrf"

    def process(self, state: QueryGraphState):
        channels = []
        embedding_chunks = state.get("embedding_chunks") or []
        hyde_chunks = state.get("hyde_embedding_chunks") or []
        if embedding_chunks:
            channels.append((embedding_chunks, 1))
        if hyde_chunks:
            channels.append((hyde_chunks, 1))
        if not channels:
            logger.info("【node_rrf】所有本地召回通道均为空")
            return {"rrf_chunks": []}

        scores = Counter()
        chunks_by_id = {}
        for chunks, weight in channels:
            for rank, chunk in enumerate(chunks, start=1):
                # chunk_id 在同一资料重复导入后仍稳定；旧结果才回退到 Milvus 主键。
                chunk_id = chunk.get("chunk_id") or chunk.get("id")
                if chunk_id is None:
                    continue
                chunks_by_id.setdefault(chunk_id, chunk)
                scores[chunk_id] += weight / (rank + K)

        # 推荐需要更多候选书做去重，其他问答仍沿用原 Top-10。
        limit = 30 if state.get("intent") == "book_recommendation" else 10
        return {
            "rrf_chunks": [
                {**chunks_by_id[chunk_id], "score": score}
                for chunk_id, score in scores.most_common(limit)
            ]
        }


def _demo():
    """最小自检：重复切片分数融合，元数据保持不变。"""
    node = NodeRrf()
    result = node.process({
        "embedding_chunks": [{"chunk_id": "a", "book_id": "b1"}, {"chunk_id": "b"}],
        "hyde_embedding_chunks": [{"chunk_id": "a", "book_id": "b1"}],
    })["rrf_chunks"]
    assert result[0]["chunk_id"] == "a"
    assert result[0]["book_id"] == "b1"


if __name__ == "__main__":
    _demo()
    logger.info("RRF 融合自检通过")

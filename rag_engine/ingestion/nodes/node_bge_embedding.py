import json

from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.to_json_format import to_json


class NodeBGEEmbedding(NodeBase):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):

        chunks = state.get("chunks", "")
        if not chunks:
            logger.error("chunks不能为空")
            raise ValueError("chunks不能为空")

        content_list = [f"{chunk.get('item_name')}{chunk.get('content')}" for chunk in chunks]
        embedding_list = embedding_encode(content_list)
        for chunk, dense,sparse in zip(chunks, embedding_list.get("dense"),embedding_list.get("sparse")):
            chunk["dense_vector"] = dense
            chunk["sparse_vector"] = sparse


        # with open(r"D:\Learn_AI\RAGProjectData\T1-hak180产品安全手册\hak180产品安全手册\embedding_chunks.json", "w",
        #           encoding="utf-8") as f:
        #     json.dump(chunks, f, ensure_ascii=False, indent=4)



        return {
            "chunks": chunks
        }

if __name__ == '__main__':
    node = NodeBGEEmbedding()
    with open(r"D:\Learn_AI\RAGProjectData\T1-hak180产品安全手册\hak180产品安全手册\item_name_chunks.json", "r",
              encoding="utf-8") as f:
        chunks = json.load(f)
    init_state = {
        "chunks": chunks,
        "file_title": "hak180产品安全手册",
    }

    res = node(init_state)
    logger.info(to_json(res))
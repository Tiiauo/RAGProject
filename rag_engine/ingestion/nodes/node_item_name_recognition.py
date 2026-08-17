import json

from langchain.chat_models import init_chat_model
from pymilvus import DataType

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import ITEM_NAME_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT
from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.milvus_tool import get_milvus_client
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.to_json_format import to_json


class NodeItemNameRecognition(NodeBase):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        chunks = state.get("chunks", [])
        file_title = state.get("file_title", "")
        if not chunks:
            raise ValueError("Chunks不能为空!!!否则无法进行主体识别")
        if not file_title:
            raise ValueError("文件标题不能为空!!!否则无法进行主体识别")

        max_length = 10000
        content_str = "\n"
        for index, chunk in enumerate(chunks, start=1):
            if len(content_str) > max_length:
                logger.warning("内容长度超过限制, 停止添加切片")
                break
            title = chunk.get("title", "")
            content = chunk.get("content", "")
            content_str += f"切片{index}\n{file_title}\n{title}\n{content}\n"
        content_str = content_str[:max_length]

        llm = init_chat_model(
            model=LLMConfig.model,
            model_provider="openai",
            api_key=LLMConfig.api_key,
            base_url=LLMConfig.base_url,
            temperature=LLMConfig.temperature,
        )

        messages = [
            {"role": "system", "content": ITEM_NAME_SYSTEM_PROMPT},
            {"role": "user", "content": ITEM_NAME_USER_PROMPT.format(file_title=file_title, context=content_str)}
        ]

        response = llm.invoke(messages)
        content = response.content.strip()

        if not content:
            raise ValueError("LLM 返回内容为空")

        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]

        content = content.strip()

        try:
            result = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"LLM 返回内容不是合法 JSON: {content!r}"
            ) from e

        item_name = result.get("item_name", "")
        item_name = item_name.replace("\n", "").replace(" ", "").replace("\t", "")

        if not item_name:
            item_name = file_title

        for chunk in chunks:
            chunk["item_name"] = item_name

        milvus_client = get_milvus_client()
        if not milvus_client:
            logger.error("Milvus客户端初始化失败")
            raise Exception("Milvus客户端初始化失败")
        collection_name = MilvusConfig.item_collection
        if not milvus_client.has_collection(collection_name):
            schema = milvus_client.create_schema(auto_id=True)
            schema.add_field(
                field_name="id",
                datatype=DataType.INT64,
                is_primary=True,
            ).add_field(
                field_name="file_title",
                datatype=DataType.VARCHAR,
                max_length=100,
            ).add_field(
                field_name="item_name",
                datatype=DataType.VARCHAR,
                max_length=100,
            ).add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=1024
            ).add_field(
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128, "nprobe": 16}
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    # 高效的稀疏检索算法
                    "normalize": True,
                    # ↑ L2 归一化，让内积 (IP) 等价于余弦相似度
                    "quantization": "none"
                    # ↑ 关闭量化，保持原始精度：模型生成的向量已经压缩的一半的精度了（BGE_FP16=1），这里就不再压缩了
                    # "quantization": "none" → 存储原始向量，不压缩
                    # "quantization": "sq8" → 存储压缩后的向量（8-bit 量化
                }
            )
            milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params
            )

        milvus_client.load_collection(collection_name=collection_name)
        milvus_client.delete(
            collection_name=collection_name,
            filter="item_name == {item_name}",
            filter_params={"item_name": item_name}
        )

        embedding = embedding_encode([item_name])
        data = {
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": embedding.get("dense")[0],
            "sparse_vector": embedding.get("sparse")[0]
        }
        milvus_client.insert(
            collection_name=collection_name,
            data=data
        )

        # with open(r"D:\Learn_AI\RAGProjectData\T1-hak180产品安全手册\hak180产品安全手册\item_name_chunks.json", "w",
        #           encoding="utf-8") as f:
        #     json.dump(chunks, f, ensure_ascii=False, indent=4)

        return {
            "item_name": item_name,
            "chunks": chunks
        }


if __name__ == '__main__':
    node = NodeItemNameRecognition()
    with open(r"D:\Learn_AI\RAGProjectData\T1-hak180产品安全手册\hak180产品安全手册\hak180产品安全手册.json", "r",
              encoding="utf-8") as f:
        chunks = json.load(f)
    init_state = {
        "chunks": chunks,
        "file_title": "hak180产品安全手册",
    }

    res = node(init_state)
    logger.info(to_json(res))

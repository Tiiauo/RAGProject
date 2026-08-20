import json
import time

from langchain.chat_models import init_chat_model
from pymilvus import DataType

from rag_engine.config.config import LLMConfig, MilvusConfig
from rag_engine.config.prompt import BOOK_METADATA_SYSTEM_PROMPT, BOOK_METADATA_USER_PROMPT
from rag_engine.ingestion.base import NodeBase
from rag_engine.ingestion.state import ImportGraphState
from rag_engine.infrastructure.embedding_tool import embedding_encode
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.milvus_tool import get_milvus_client
from rag_engine.infrastructure.mongo_client_tool import get_book_repository


class NodeItemNameRecognition(NodeBase):
    """复用原节点识别书籍元数据，并把书籍身份写回每个正文切片。

    类名和节点名继续沿用旧值，避免改动导入图、任务进度映射和前端上传流程。
    `item_name` 同样保留为书名兼容字段；新增检索逻辑使用更明确的 book_id。
    """

    name = "node_item_name_recognition"
    CONTENT_TYPES = {
        "book_content", "book_intro", "author_intro", "reading_note",
        "recommendation", "review_summary", "faq",
    }

    @staticmethod
    def _string_list(value) -> list[str]:
        """收紧 LLM 输出类型，避免字符串被当成字符数组写入数据库。"""
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]

    @staticmethod
    def _parse_json(content: str) -> dict:
        """兼容模型偶尔附带的 Markdown 代码围栏，但拒绝非 JSON 结果。"""
        content = content.strip()
        if content.startswith("```json") and content.endswith("```"):
            content = content[7:-3].strip()
        elif content.startswith("```") and content.endswith("```"):
            content = content[3:-3].strip()
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM 返回内容不是合法 JSON: {content!r}") from exc
        if not isinstance(result, dict):
            raise ValueError("LLM 返回的书籍元数据必须是 JSON 对象")
        return result

    def process(self, state: ImportGraphState):
        chunks = state.get("chunks") or []
        file_title = str(state.get("file_title") or "").strip()
        if not chunks:
            raise ValueError("chunks 不能为空，否则无法识别书籍元数据")
        if not file_title:
            raise ValueError("文件标题不能为空，否则无法识别书籍元数据")

        # 只抽取有限样本用于元数据识别，避免整本书占满模型上下文。
        context_parts = []
        current_length = 0
        for index, chunk in enumerate(chunks, start=1):
            sample = f"切片{index}\n{chunk.get('heading_path', '')}\n{chunk.get('content', '')}\n"
            if current_length + len(sample) > 10000:
                remaining = 10000 - current_length
                if remaining > 0:
                    context_parts.append(sample[:remaining])
                break
            context_parts.append(sample)
            current_length += len(sample)

        llm = init_chat_model(
            model=LLMConfig.model,
            model_provider="openai",
            api_key=LLMConfig.api_key,
            base_url=LLMConfig.base_url,
            temperature=LLMConfig.temperature,
        )
        response = llm.invoke([
            {"role": "system", "content": BOOK_METADATA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": BOOK_METADATA_USER_PROMPT.format(
                    file_title=file_title,
                    context="\n".join(context_parts),
                ),
            },
        ])
        if not str(response.content or "").strip():
            raise ValueError("LLM 返回内容为空")
        result = self._parse_json(response.content)

        # 书名识别失败时使用文件名保证可入库；其余字段保持空值，不猜测资料中没有的信息。
        book_title = str(result.get("book_title") or file_title).strip()
        authors = self._string_list(result.get("authors"))
        categories = self._string_list(result.get("categories"))
        tags = self._string_list(result.get("tags"))
        content_type = str(result.get("content_type") or "book_content").strip()
        if content_type not in self.CONTENT_TYPES:
            content_type = "book_content"
        metadata = {
            "book_title": book_title,
            "authors": authors,
            "isbn": str(result.get("isbn") or "").strip(),
            "publisher": str(result.get("publisher") or "").strip(),
            "publication_date": str(result.get("publication_date") or "").strip(),
            "categories": categories,
            "tags": tags,
            "summary": str(result.get("summary") or "").strip(),
        }

        # ponytail: 当前上传契约是一任务一文件，直接复用 task_id；支持批量文件时再拆独立 document_id。
        document_id = str(state.get("document_id") or state.get("task_id") or "").strip()
        if not document_id:
            raise ValueError("未提供 document_id/task_id")
        document = {
            "document_id": document_id,
            "source_filename": chunks[0].get("source_filename") or file_title,
            "content_type": content_type,
            "images": state.get("image_assets") or [],
            "created_at": time.time(),
        }
        book_id = get_book_repository().resolve_and_upsert(metadata, document)

        for chunk in chunks:
            # item_name 是旧检索链兼容字段，不能直接删除；新字段用于精确筛选和结构化展示。
            chunk.update({
                "item_name": book_title,
                "book_id": book_id,
                "book_title": book_title,
                "authors": authors,
                "categories": categories,
                "tags": tags,
                "content_type": content_type,
            })

        self._upsert_title_index(file_title, book_title)
        return {
            "document_id": document_id,
            "book_id": book_id,
            "book_title": book_title,
            "item_name": book_title,
            "authors": authors,
            "isbn": metadata["isbn"],
            "publisher": metadata["publisher"],
            "publication_date": metadata["publication_date"],
            "categories": categories,
            "tags": tags,
            "summary": metadata["summary"],
            "content_type": content_type,
            "chunks": chunks,
        }

    @staticmethod
    def _upsert_title_index(file_title: str, book_title: str) -> None:
        """继续写入旧主体名称索引，供查询阶段把自然语言书名解析为标准书名。"""
        # 旧索引字段上限只有 100 字节；长标题仍可写 Mongo 和新版切片库，
        # 这里只放弃可选的模糊纠错，不能让兼容索引阻断整本书入库。
        if len(file_title.encode("utf-8")) > 100 or len(book_title.encode("utf-8")) > 100:
            logger.warning("文件名或书名超过旧主体索引上限，跳过书名模糊索引")
            return
        milvus_client = get_milvus_client()
        if not milvus_client:
            raise RuntimeError("Milvus 客户端初始化失败")
        collection_name = MilvusConfig.item_collection
        if not milvus_client.has_collection(collection_name):
            schema = milvus_client.create_schema(auto_id=True)
            schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
            schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128, "nprobe": 16},
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
            )
            milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )

        milvus_client.load_collection(collection_name=collection_name)
        milvus_client.delete(
            collection_name=collection_name,
            filter="item_name == {item_name}",
            filter_params={"item_name": book_title},
        )
        embedding = embedding_encode([book_title])
        milvus_client.insert(
            collection_name=collection_name,
            data={
                "file_title": file_title,
                "item_name": book_title,
                "dense_vector": embedding["dense"][0],
                "sparse_vector": embedding["sparse"][0],
            },
        )


def _demo():
    """最小自检：类型收紧与 JSON 围栏兼容。"""
    assert NodeItemNameRecognition._string_list("刘慈欣") == []
    assert NodeItemNameRecognition._string_list([" 刘慈欣 ", "", 1]) == ["刘慈欣"]
    assert NodeItemNameRecognition._parse_json('```json\n{"book_title":"三体"}\n```')["book_title"] == "三体"


if __name__ == "__main__":
    _demo()
    logger.info("书籍元数据识别自检通过")

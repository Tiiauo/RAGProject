import time
import re
import uuid
from functools import lru_cache

from pymongo import MongoClient
from rag_engine.config.config import MongoConfig


class MongoManager:
    """Manage the process-wide MongoDB client and default database."""

    def __init__(self) -> None:
        if not MongoConfig.uri:
            raise ValueError("MONGO_URI is not configured")
        if not MongoConfig.db_name:
            raise ValueError("MONGO_DB_NAME is not configured")

        self.client = MongoClient(MongoConfig.uri)
        self.db = self.client[MongoConfig.db_name]

    def get_collection(self, name: str):
        return self.db[name]


def _normalize_book_name(value: str) -> str:
    """生成仅用于匹配的书名/作者键；展示时始终保留原始文本。"""
    return re.sub(r"\s+", "", value or "").casefold()


class BookRepository:
    """最小书籍仓储。

    首期一本书的资料和图片元数据直接内嵌在书籍文档中，正文切片仍放在
    Milvus。这样只增加一个 Mongo Collection，也足够支持推荐、详情和
    引用图片查询；以后需要独立编辑海量资料时再拆 Collection。
    """

    def __init__(self) -> None:
        manager = get_mongo_manager()
        self.collection = manager.get_collection(MongoConfig.books_collection)
        self.collection.create_index("book_id", unique=True)
        self.collection.create_index("isbn", sparse=True)
        self.collection.create_index([
            ("normalized_title", 1),
            ("normalized_authors", 1),
        ])

    @staticmethod
    def _public(document):
        """Mongo 的 ObjectId 不属于 API 契约，统一在仓储边界移除。"""
        if not document:
            return None
        result = dict(document)
        result.pop("_id", None)
        return result

    def resolve_and_upsert(self, metadata: dict, document: dict) -> str:
        """按 ISBN，或规范化书名+作者匹配书籍，并原子替换本次资料。

        document_id 当前复用单文件上传的 task_id，因此同一次处理重试时先
        pull 再 push，避免产生重复资料；不同资料不会被整数组覆盖。
        """
        title = str(metadata.get("book_title") or "").strip()
        authors = [str(item).strip() for item in metadata.get("authors") or [] if str(item).strip()]
        isbn = str(metadata.get("isbn") or "").strip()
        normalized_title = _normalize_book_name(title)
        normalized_authors = [_normalize_book_name(item) for item in authors]

        if not normalized_title:
            raise ValueError("书名不能为空")

        # ISBN 是最稳定的身份；缺失时才退回书名和作者。没有作者的旧资料
        # 只按书名匹配，这是单文件首期方案的已知上限。
        if isbn:
            lookup = {"isbn": isbn}
        elif normalized_authors:
            lookup = {
                "normalized_title": normalized_title,
                "normalized_authors": normalized_authors,
            }
        else:
            # 作者缺失时只能按书名复用记录；同名书的精确消歧留给后续人工元数据维护。
            lookup = {"normalized_title": normalized_title}
        existing = self.collection.find_one(lookup, {"book_id": 1})
        book_id = existing.get("book_id") if existing else str(uuid.uuid4())
        now = time.time()

        values = {
            "book_id": book_id,
            "book_title": title,
            "normalized_title": normalized_title,
            "authors": authors,
            "normalized_authors": normalized_authors,
            "updated_at": now,
        }
        # 空的自动识别结果不覆盖已经确认过的元数据。
        for key in ("isbn", "publisher", "publication_date", "categories", "tags", "summary"):
            value = metadata.get(key)
            if value not in (None, "", []):
                values[key] = value

        self.collection.update_one(
            {"book_id": book_id},
            {
                "$set": values,
                "$setOnInsert": {"created_at": now, "documents": []},
            },
            upsert=True,
        )

        if document:
            # 两次小更新比在应用层读改写整个 documents 数组更安全：并发导入
            # 不会互相覆盖已经存在的其他资料。
            self.collection.update_one(
                {"book_id": book_id},
                {"$pull": {"documents": {"document_id": document["document_id"]}}},
            )
            self.collection.update_one(
                {"book_id": book_id},
                {"$push": {"documents": document}},
            )

        return book_id

    def find_by_titles(self, titles: list[str]) -> list[dict]:
        """按规范化书名返回详情，保留同名书供上层进行消歧。"""
        keys = [_normalize_book_name(title) for title in titles if title]
        if not keys:
            return []
        return [self._public(item) for item in self.collection.find({"normalized_title": {"$in": keys}})]

    def get_by_ids(self, book_ids: list[str]) -> list[dict]:
        if not book_ids:
            return []
        return [self._public(item) for item in self.collection.find({"book_id": {"$in": book_ids}})]

    def list_books(self, page: int, page_size: int) -> tuple[list[dict], int]:
        """分页读取目录字段，不加载内嵌资料和图片。"""
        projection = {
            "_id": 0,
            "book_id": 1,
            "book_title": 1,
            "summary": 1,
            "authors": 1,
            "categories": 1,
            "publisher": 1,
            "updated_at": 1,
        }
        cursor = (
            self.collection.find({}, projection)
            .sort([("updated_at", -1), ("book_id", 1)])
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        return list(cursor), self.collection.count_documents({})

    def get_images(self, book_ids: list[str], image_ids: list[str]) -> list[dict]:
        """从内嵌资料中按稳定 image_id 取图，返回顺序与 image_ids 一致。"""
        wanted = set(image_ids)
        if not wanted:
            return []
        found = {}
        for book in self.get_by_ids(book_ids):
            for document in book.get("documents") or []:
                for image in document.get("images") or []:
                    image_id = image.get("image_id")
                    if image_id in wanted:
                        found[image_id] = image
        return [found[image_id] for image_id in image_ids if image_id in found]

class ChatHistoryRepository:
    def __init__(self) -> None:
        if not MongoConfig.collection_name:
            raise ValueError("MONGO_COLLECTION_NAME is not configured")

        mongo_manager = get_mongo_manager()

        self.collection = mongo_manager.get_collection(MongoConfig.collection_name)

        self.create_indexes()

    def create_indexes(self):
        self.collection.create_index([
            ("session_id", 1),
            ("ts", -1)
        ])

    def get_recent_history(self,session_id,limit=10):
        if limit <= 0:
            raise ValueError("limit必须大于0")

        cursor = self.collection.find({"session_id": session_id}).sort("ts", -1).limit(limit)
        return list(cursor)

    def add_or_update_history(
        self,
        session_id,
        role,
        text,
        rewritten_query=None,
        item_names=None,
        img_url=None,
        image_urls=None,
        ts=None,
        _id=None,
        **structured_fields,
    ):
        data = {
            "session_id": session_id,
            "role": role,
            "text": text,
        }
        if rewritten_query is not None:
            data["rewritten_query"] = rewritten_query

        if item_names is not None:
            data["item_names"] = item_names

        # 新记录统一使用 image_urls；img_url 只作为旧调用的兼容入口。
        final_images = image_urls if image_urls is not None else img_url
        if final_images is not None:
            data["image_urls"] = final_images

        # 推荐卡片、详情和引用必须随历史保存，否则刷新页面后只能恢复纯文本。
        allowed_fields = {
            "intent", "recommendations", "book_detail", "search_hits",
            "citations", "images", "source_scope",
        }
        data.update({
            key: value
            for key, value in structured_fields.items()
            if key in allowed_fields and value is not None
        })

        if _id is None:
            # 新增时自动生成时间
            data["ts"] = time.time() if ts is None else ts

            result = self.collection.insert_one(data)
            return result.inserted_id

        # 更新时只在明确传入 ts 时修改时间
        if ts is not None:
            data["ts"] = ts

        result = self.collection.update_one(
            {"_id": _id},
            {"$set": data},
        )
        if result.matched_count == 0:
            return None

        return _id

    def clear_history(self, session_id):
        result = self.collection.delete_many(
            {"session_id": session_id}
        )

        return result.deleted_count

    def update_item_names_and_query(self,ids,item_names=None,rewritten_query=None):
        data = {}
        if item_names is not None:
            data["item_names"] = item_names
        if rewritten_query is not None:
            data["rewritten_query"] = rewritten_query

        if not data:
            return False

        result = self.collection.update_many(
            {"_id": {"$in": ids}},
            {"$set": data},
        )
        return result.modified_count



@lru_cache(maxsize=1)
def get_mongo_manager():
    return MongoManager()


@lru_cache(maxsize=1)
def get_chat_history_repository():
    return ChatHistoryRepository()


@lru_cache(maxsize=1)
def get_book_repository():
    return BookRepository()

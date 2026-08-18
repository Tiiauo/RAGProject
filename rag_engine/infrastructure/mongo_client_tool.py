import time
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

    def add_or_update_history(self,session_id,role,text,rewritten_query=None,item_names=None,img_url=None,ts=None,_id=None):
        data = {
            "session_id": session_id,
            "role": role,
            "text": text,
        }
        if rewritten_query is not None:
            data["rewritten_query"] = rewritten_query

        if item_names is not None:
            data["item_names"] = item_names

        if img_url is not None:
            data["img_url"] = img_url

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


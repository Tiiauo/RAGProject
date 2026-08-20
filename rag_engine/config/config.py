import os

import torch
from dotenv import load_dotenv

load_dotenv()

RPM = 60
K = 60
RERANK_GAP_ABS = 0.15
RERANK_GAP_RATIO = 0.2
RERANK_MAX_TOPK = 10
RERANK_MIN_TOPK = 3
class MineruConfig:
    mineru_api = os.getenv("MINERU_API")

class VLLMConfig:
    model_name = os.getenv("VL_MODEL_NAME")
    api_key = os.getenv("VL_API_KEY")
    base_url = os.getenv("VL_BASE_URL")
    temperature = float(os.getenv("VL_TEMPERATURE"))

class LLMConfig:
    model = os.getenv("LLM_MODEL_NAME")
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    temperature = float(os.getenv("LLM_TEMPERATURE"))

class MinIoConfig:
    minio_endpoint = os.getenv("MINIO_ENDPOINT")
    minio_access_key = os.getenv("MINIO_ACCESS_KEY")
    minio_secret_key = os.getenv("MINIO_SECRET_KEY")
    minio_bucket_name = os.getenv("MINIO_BUCKET")
    minio_img_dir = os.getenv("MINIO_IMG_DIR")

class EmbeddingConfig:
    bge_m3_path = os.getenv("BGE_M3_PATH")
    bge_m3 = os.getenv("BGE_M3")
    bge_device = os.getenv("BGE_DEVICE")
    bge_fp16 = os.getenv("BGE_FP16", "false").strip().lower() in {"true", "1", "yes", "on"}
    bge_batch_size = int(os.getenv("BGE_BATCH_SIZE", "16"))

class MilvusConfig:
    milvus_uri = os.getenv("MILVUS_URI")
    item_collection = os.getenv("MILVUS_ITEM_COLLECTION")
    chunks_collection = os.getenv("MILVUS_CHUNKS_COLLECTION")
    book_chunks_collection = os.getenv(
        "MILVUS_BOOK_CHUNKS_COLLECTION",
        f"{chunks_collection}_books_v2" if chunks_collection else "rag_book_chunks_v2",
    )

class MongoConfig:
    uri = os.getenv("MONGO_URI")
    db_name = os.getenv("MONGO_DB_NAME")
    collection_name = os.getenv("MONGO_COLLECTION_NAME")
    books_collection = os.getenv("MONGO_BOOKS_COLLECTION", "books")

class TavilyConfig:
    api_key = os.getenv("TAVILY_API_KEY")
    enabled = os.getenv("WEB_SEARCH_ENABLED", "false").strip().lower() in {"true", "1", "yes", "on"}


class RerankerConfig:
    api_key = os.getenv("RERANK_API_KEY")
    base_url = os.getenv("RERANK_BASE_URL")

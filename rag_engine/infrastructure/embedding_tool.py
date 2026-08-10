from functools import lru_cache
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from rag_engine.config.config import EmbeddingConfig
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.to_json_format import to_json


@lru_cache(maxsize=1)
def get_embedding_model():
    embedding_model = BGEM3EmbeddingFunction(
        model_name=EmbeddingConfig.bge_m3_path,
        device=EmbeddingConfig.bge_device,
        use_fp16=EmbeddingConfig.bge_fp16,
        batch_size=EmbeddingConfig.bge_batch_size,
    )
    return embedding_model


def embedding_encode(texts:list[str]):
    embedding_model = get_embedding_model()
    embedding = embedding_model.encode_documents(texts)
    return {
        "dense": [vector.tolist() for vector in embedding["dense"]],
        "sparse": [dict(zip(vector.indices.tolist(), vector.data.tolist())) for vector in embedding["sparse"]]
    }


if __name__ == '__main__':
    text = ["This is a test sentence.", "This is another test sentence."]
    res = embedding_encode(text)
    logger.info(to_json(res))



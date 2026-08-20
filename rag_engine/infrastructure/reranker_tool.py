import dashscope
from http import HTTPStatus

from rag_engine.config.config import RerankerConfig
from rag_engine.infrastructure.logger import logger

dashscope.base_http_api_url = RerankerConfig.base_url
dashscope.api_key = RerankerConfig.api_key


def text_rerank(query,texts,limit=10):
    try:
        resp = dashscope.TextReRank.call(
            model="qwen3-rerank",
            query=query,
            documents=texts,
            top_n=limit,
            return_documents=False,
            instruct="Given a book knowledge query, retrieve relevant passages that answer the query."
        )


        if resp.status_code == HTTPStatus.OK:
            return [
                {
                    "index": item.index,
                    "score": item.relevance_score
                }
                for item in resp.output.results
            ]

        else:
            logger.error("重排序请求有问题")
            raise Exception(f"重排序请求有问题{resp.status_code}")
    except Exception:
        logger.exception("Rerank 请求异常")
        raise


if __name__ == '__main__':
    print(text_rerank("你是谁", ["你是谁", "我是AI", "我是机器人"], 2))

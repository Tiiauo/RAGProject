from typing import TypedDict


class QueryGraphState(TypedDict, total=False):
    """
    查询流程图状态
    包含整个查询流程中传递的所有数据。
    """

    task_id: str  # 任务ID
    session_id: str  # 会话ID
    message_id: str  # 消息ID

    original_query: str  # 用户原始问题

    # 检索过程中的中间数据
    embedding_chunks: list  # 普通向量检索回来的切片
    hyde_embedding_chunks: list  # 已向量化的假设性问题切片
    web_search_docs: list  # 网络搜索回来的文档

    # 排序过程中的数据
    rrf_chunks: list  # RRF 融合排序后的切片
    reranked_docs: list  # 重排序后的最终 Top-K 文档

    # 生成过程中的数据
    prompt: str  # 组装好的 Prompt
    answer: str  # 最终生成的答案

    # 辅助信息
    item_names: list[str]  # 兼容字段：当前书名或主体名称
    rewritten_query: str  # 改写后的问题
    history: list  # 历史对话记录
    intent: str
    content_types: list[str]
    book_ids: list[str]
    citations: list[dict]
    images: list[dict]
    recommendations: list[dict]
    book_detail: dict | None
    search_hits: list[dict]
    structured_response: dict
    source_scope: str

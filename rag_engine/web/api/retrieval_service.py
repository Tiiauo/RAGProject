import json
import uuid

import uvicorn
from fastapi import FastAPI, Path, Body, BackgroundTasks, Query
from langchain.chat_models import init_chat_model
from pydantic import Field, BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from rag_engine.config.config import LLMConfig
from rag_engine.config.prompt import CONVERSATION_TITLE_SYSTEM_PROMPT, CONVERSATION_TITLE_TEMPLATE
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.mongo_client_tool import get_book_repository, get_chat_history_repository
from rag_engine.infrastructure.task_utils import get_data, update_task_status, TASK_STATUS_PROCESSING, \
    TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, create_queue, put_data, get_task_info, cleanup_task
from rag_engine.retrieval.main_query_graph import QueryMainGraphRunner

app = FastAPI(
    title="掌柜智库检索模块",
    description="掌柜智库检索模块api接口服务",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/history/{session_id}")
async def get_history(session_id: str = Path(..., description="会话ID")):
    repo = get_chat_history_repository()
    history_list = repo.get_recent_history(session_id)
    history_list = [
        {
            **item,
            "_id": str(item["_id"]),
            # 新字段统一叫 image_urls；旧聊天记录继续兼容 img_url。
            "image_urls": item.get("image_urls", item.get("img_url", [])),
        }
        for item in reversed(history_list)
    ]
    return {"items": history_list}

@app.delete("/history/{session_id}")
async def delete_history(session_id: str = Path(..., description="会话ID")):
    repo = get_chat_history_repository()
    repo.clear_history(session_id)
    return {"status": "success"}


@app.get("/books")
async def get_books(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(6, ge=1, le=50, description="每页数量"),
):
    """返回书籍目录页面需要的最小字段集合。"""
    books, total = get_book_repository().list_books(page, page_size)
    items = [{
        "book_id": book.get("book_id") or "",
        "book_title": book.get("book_title") or "",
        "summary": book.get("summary") or "",
        "authors": book.get("authors") or [],
        "categories": book.get("categories") or [],
        "publisher": book.get("publisher") or "-",
        "updated_at": book.get("updated_at") or 0,
    } for book in books]
    return {
        "items": items,
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": (total + page_size - 1) // page_size,
    }


class QueryParams(BaseModel):
    query: str = Field(..., description="查询问题")
    session_id: str = Field(..., description="会话ID")


def _normalize_conversation_title(content) -> str:
    """收紧模型输出，避免说明文字或超长标题直接进入页面。"""
    lines = [line.strip() for line in str(content or "").splitlines() if line.strip()]
    title = " ".join(lines[0].split()) if lines else ""
    for prefix in ("会话标题：", "会话名称：", "标题："):
        if title.startswith(prefix):
            title = title[len(prefix):].strip()
            break
    title = title.strip("`#*\"'“”‘’。！!?？ ")
    chars = list(title)
    return "".join(chars[:18]) + ("…" if len(chars) > 18 else "")


def generate_conversation_title(session_id: str) -> str:
    """用本轮完成后的最近十条消息生成标题；失败由调用方降级处理。"""
    repo = get_chat_history_repository()
    history = repo.get_recent_history(session_id, limit=10)
    if not history:
        return ""
    history_text = "\n".join(
        f"{message.get('role', '')}: {message.get('text', '')}"
        for message in reversed(history)
        if message.get("text")
    )
    if not history_text:
        return ""
    llm = init_chat_model(
        model=LLMConfig.model,
        model_provider="openai",
        api_key=LLMConfig.api_key,
        base_url=LLMConfig.base_url,
        temperature=LLMConfig.temperature,
    )
    response = llm.invoke([
        {"role": "system", "content": CONVERSATION_TITLE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": CONVERSATION_TITLE_TEMPLATE.format(history=history_text),
        },
    ])
    return _normalize_conversation_title(response.content)


def run_query_graph(task_id, original_query, session_id):

    create_queue(task_id)

    try:
        init_state = {
            "task_id": task_id,
            "original_query": original_query,
            "session_id": session_id
        }

        update_task_status(task_id, TASK_STATUS_PROCESSING)
        put_data(task_id,"progress",get_task_info(task_id))
        result = QueryMainGraphRunner.create_and_run(init_state)
        final_payload = dict(
            result.get("structured_response")
            or {"answer": result.get("answer", "")}
        )
        # 标题生成失败不能阻断已经完成的答案，前端会继续保留首条消息的临时标题。
        try:
            conversation_title = generate_conversation_title(session_id)
            if conversation_title:
                final_payload["conversation_title"] = conversation_title
        except Exception as title_error:
            logger.warning(f"会话标题生成失败，保留临时标题: {title_error}")
        update_task_status(task_id, TASK_STATUS_COMPLETED)
        put_data(task_id,"progress",get_task_info(task_id))
        # final 只在任务状态完成后由传输层发送，避免节点提前结束前端 SSE。
        put_data(task_id, "final", final_payload)
    except Exception as e:
        update_task_status(task_id, TASK_STATUS_FAILED)
        put_data(task_id,"progress",get_task_info(task_id))
        put_data(task_id, "error", {"message": str(e) or "查询失败"})


@app.post("/query")
async def query(background_tasks: BackgroundTasks,query_params: QueryParams = Body(..., description="查询请求体参数")):
    task_id = str(uuid.uuid4())
    original_query = query_params.query
    session_id = query_params.session_id

    background_tasks.add_task(run_query_graph, task_id, original_query, session_id)

    return {"task_id": task_id}


def generate(task_id):
    item = {}
    try:
        while True:
            # Queue.get 本身会阻塞等待，无需固定轮询 sleep。
            item = get_data(task_id)
            yield f"event: {item['event']}\n"
            yield f"data: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
            if item["event"] in {"final", "error"}:
                break
    finally:
        # ponytail: 客户端在任务处理中断开时保留任务；需要多进程/断线回收时再换 Redis 队列和 TTL。
        if item.get("event") in {"final", "error"}:
            cleanup_task(task_id)


@app.get("/stream/{task_id}")
async def stream(task_id: str = Path(..., description="任务ID")):
    return StreamingResponse(generate(task_id), media_type="text/event-stream")




if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8001)

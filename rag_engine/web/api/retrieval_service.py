import json
import time
import uuid

import uvicorn
from fastapi import FastAPI, Path, Body, BackgroundTasks
from pydantic import Field, BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from rag_engine.infrastructure.mongo_client_tool import ChatHistoryRepository
from rag_engine.infrastructure.task_utils import get_data, update_task_status, TASK_STATUS_PROCESSING, \
    TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, create_queue, put_data, get_task_info
from rag_engine.retrieval.main_query_graph import QueryMainGraphRunner

app = FastAPI(
    title="掌柜智库检索模块",
    description="掌柜智库检索模块api接口服务",
    version="0.1.0",
)

repo = ChatHistoryRepository()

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
    history_list = repo.get_recent_history(session_id)
    history_list = [
        {
            **item,
            "_id": str(item["_id"])
        }
        for item in history_list
    ]
    return {"items": history_list}

@app.delete("/history/{session_id}")
async def delete_history(session_id: str = Path(..., description="会话ID")):
    repo.clear_history(session_id)
    return {"status": "success"}


class QueryParams(BaseModel):
    query: str = Field(..., description="查询问题")
    session_id: str = Field(..., description="会话ID")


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
        QueryMainGraphRunner.create_and_run(init_state)
        update_task_status(task_id, TASK_STATUS_COMPLETED)
        put_data(task_id,"progress",get_task_info(task_id))
    except Exception as e:
        update_task_status(task_id, TASK_STATUS_FAILED)
        put_data(task_id,"progress",get_task_info(task_id))
        raise e


@app.post("/query")
async def query(background_tasks: BackgroundTasks,query_params: QueryParams = Body(..., description="查询请求体参数")):
    task_id = str(uuid.uuid4())
    original_query = query_params.query
    session_id = query_params.session_id

    background_tasks.add_task(run_query_graph, task_id, original_query, session_id)

    return {"task_id": task_id}


def generate(task_id):
    while True:
        time.sleep(0.1)
        item = get_data(task_id)
        yield f"event: {item['event']}\n"
        yield f"data: {json.dumps(item['data'], ensure_ascii=False)}\n\n"


@app.get("/stream/{task_id}")
async def stream(task_id: str = Path(..., description="任务ID")):
    return StreamingResponse(generate(task_id), media_type="text/event-stream")




if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8001)
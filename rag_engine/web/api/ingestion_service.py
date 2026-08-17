import shutil
import uuid
from datetime import datetime
from pathlib import Path

import fastapi
import uvicorn
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from starlette.middleware.cors import CORSMiddleware

from rag_engine.config.config import MinIoConfig
from rag_engine.infrastructure.logger import logger
from rag_engine.infrastructure.minio_tool import get_minio_client
from rag_engine.infrastructure.task_utils import add_running_task, add_done_task, get_task_info, update_task_status, \
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED
from rag_engine.ingestion.main_import_graph import ImportMainGraphRunner

app = FastAPI(
    title="掌柜智库导入模块",
    description="掌柜智库导入模块api接口服务",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def run_graph(task_id: str, local_dir: str, local_file_path: str):
    try:
        init_state = {
            "task_id": task_id,
            "local_dir": local_dir,
            "local_file_path": local_file_path,
        }

        update_task_status(task_id, TASK_STATUS_PROCESSING)
        ImportMainGraphRunner.create_and_run(init_state)
        update_task_status(task_id, TASK_STATUS_COMPLETED)
    except:
        update_task_status(task_id, TASK_STATUS_FAILED)


@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(..., description="上传文件对象")):
    # 第一步生成task_id  uuid
    task_id = str(uuid.uuid4())

    # 添加任务到运行任务列表
    add_running_task(task_id, "upload_file")

    # 接收文件并且保准到指定位置
    local_dir = rf"D:\Learn_AI\RAGProjectData\{datetime.now().strftime('%Y%m%d')}"
    local_dir_obj = Path(local_dir)
    if not local_dir_obj.exists():
        local_dir_obj.mkdir(parents=True, exist_ok=True)
    local_file_path = str(local_dir_obj / file.filename)

    with open(local_file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    logger.info(f"文件上传给成功,保存路径: {local_file_path}")

    # 备份文件到minio
    minio_client = get_minio_client()
    minio_client.fput_object(
        bucket_name=MinIoConfig.minio_bucket_name,
        object_name=f"upload_file/{datetime.now().strftime('%Y%m%d')}/{task_id}/{file.filename}",
        file_path=local_file_path,
    )
    logger.info(
        f"文件上传至minio成功, 保存路径为：upload_file/{datetime.now().strftime('%Y%m%d')}/{task_id}/{file.filename}")

    # 添加任务到已完成任务列表
    add_done_task(task_id, "upload_file")

    # 调用后台任务,执行graph流程
    background_tasks.add_task(run_graph, task_id, local_dir, local_file_path)

    return {"task_id": task_id}


@app.get("/status/{task_id}")
async def get_status(task_id: str = fastapi.Path(..., description="任务ID")):
    return get_task_info(task_id)


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)

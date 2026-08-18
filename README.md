# RAGProject

一个使用 **LangGraph** 编排的 RAG（Retrieval-Augmented Generation，检索增强生成）项目。当前版本的主要功能已基本完成：支持 PDF/Markdown 知识入库、混合向量检索、Web 搜索、RRF 融合、Qwen3-Rerank 精排、流式答案生成，以及配套的导入和问答页面。

## 当前进度

| 模块 | 当前状态 |
| --- | --- |
| 知识入库 Graph | 7 个节点均已实现，可完成 PDF/Markdown 处理、向量化以及 Milvus 写入 |
| 文件导入服务 | 已提供 FastAPI 上传、后台入库、进度查询接口和本地上传页面 |
| 知识检索 Graph | 7 个节点均已实现，已完成主体确认、多路召回、RRF、精排和答案生成 |
| 问答服务 | 已提供查询、SSE 流式输出、历史查询/清理接口和聊天页面 |
| 会话与任务状态 | MongoDB 保存会话历史；进程内任务队列推送节点进度、答案增量和图片结果 |

> 当前项目按现有需求已形成完整闭环，不再规划新增业务功能。README 中的注意事项描述的是当前运行边界，不代表后续功能清单。

## 总体架构

```mermaid
flowchart LR
    Page["上传页面"] --> API["FastAPI 导入服务"]
    API --> Ingestion["知识入库 Graph"]
    Source["PDF / Markdown"] --> Ingestion
    Ingestion --> MinIO[("MinIO 图片与原文件")]
    Ingestion --> ItemDB[("Milvus 主体 Collection")]
    Ingestion --> ChunkDB[("Milvus 切片 Collection")]

    Chat["聊天页面"] --> QueryAPI["FastAPI 问答服务"]
    QueryAPI --> Retrieval["知识检索 Graph"]
    Mongo[("MongoDB 会话历史")] <--> Retrieval
    ItemDB --> Retrieval
    ChunkDB --> Retrieval
    Tavily["Tavily Web Search"] --> Retrieval
    Retrieval --> Rerank["Qwen3-Rerank"]
    Rerank --> Answer["LLM 流式答案与图片"]
    Answer --> QueryAPI
    QueryAPI -->|SSE| Chat
```

## 知识入库 Graph

入口：`rag_engine/ingestion/main_import_graph.py`

```mermaid
flowchart TD
    Start(["开始"]) --> Entry["NodeEntry：校验文件并识别类型"]
    Entry -->|PDF| PDFToMD["NodePDFToMD：MinerU 结构化解析"]
    Entry -->|Markdown| MDImage["NodeMDImg：图片理解与链接替换"]
    PDFToMD --> MDImage
    MDImage --> Split["NodeDocumentSplit：标题分段与长文本切片"]
    Split --> Item["NodeItemNameRecognition：主体识别与主体入库"]
    Item --> Embedding["NodeBGEEmbedding：稠密与稀疏向量化"]
    Embedding --> Milvus["NodeImportMilvus：文档切片入库"]
    Milvus --> End(["结束"])
```

### 节点状态

| 节点 | 职责 | 状态 |
| --- | --- | --- |
| `NodeEntry` | 校验输入文件，识别 PDF/Markdown 并设置路由 | 已实现 |
| `NodePDFToMD` | 调用 MinerU，上传 PDF、轮询、下载和解压 Markdown | 已实现 |
| `NodeMDImg` | 生成图片描述、上传 MinIO 并改写 Markdown 图片引用 | 已实现 |
| `NodeDocumentSplit` | 按 Markdown 标题切段，对长内容递归切片 | 已实现 |
| `NodeItemNameRecognition` | 使用 LLM 识别主体，并维护主体 Collection | 已实现 |
| `NodeBGEEmbedding` | 使用 BGE-M3 生成稠密和稀疏向量 | 已实现 |
| `NodeImportMilvus` | 创建切片 Collection 并替换写入文档切片 | 已实现 |

### PDF 解析与本地产物

`NodePDFToMD` 使用 MinerU API 创建批次、上传 PDF、轮询解析结果、下载 ZIP 并解压。假设输入为 `manual.pdf`、`local_dir=D:\RAGProjectData`，产物为：

```text
D:\RAGProjectData\
├── manual.zip
└── manual\
    ├── manual.md
    └── images\
```

解压目录已存在时会先删除再创建，MinerU 返回的 `full.md` 会重命名为与原 PDF 同名的 Markdown 文件。`task_id` 当前只用于任务进度追踪，不参与上述本地目录命名。

### Markdown 图片处理

`NodeMDImg` 读取 Markdown 同级的 `images/` 目录：

- 支持 `.jpg`、`.jpeg`、`.png`、`.gif`、`.bmp` 和 `.webp`。
- 截取图片引用前后各 300 个字符，辅助视觉模型理解图片。
- 当前限制为 60 RPM，单次请求超时 60 秒，最多重试 3 次。
- 单张图片处理失败时保留原引用，继续处理其他图片。
- 成功图片写入 `MINIO_BUCKET/MINIO_IMG_DIR/`，并改写 Markdown 中的描述和 URL。
- 处理后的全文只写回 `State.md_content`，不会生成 `*_new.md` 或 `*_update.md` 文件。
- 每次处理成功图片前，会清理 `MINIO_IMG_DIR` 前缀下已有的对象。

### 文档切片

`NodeDocumentSplit` 优先读取 `State.md_content`，无有效内容时回退到 `State.md_path`：

- 识别 Markdown H1-H6 标题，代码围栏内的标题不会触发切分。
- `chunk_size=300`、`chunk_overlap=0`，长度按 Python 字符数计算。
- 小于 300 字符的 Section 直接保留；更长内容使用 `RecursiveCharacterTextSplitter` 递归切分。
- 包含小写 `<table` 的长 Section 暂时整段保留。
- `part=0` 表示未二次切分；长 Section 的切片从 1 开始编号。
- `content_len` 记录原 Section 的总长度。
- 当前只将切片写回 `State.chunks`，不生成切片 JSON 备份文件。

### 主体识别与向量入库

`NodeItemNameRecognition` 会整理最多 10,000 字符的上下文，使用通用 LLM 识别 `item_name`，空结果回退到 `file_title`；随后把主体名写入所有切片，为主体生成 BGE-M3 稠密/稀疏向量，并维护主体 Collection。

`NodeBGEEmbedding` 使用 `item_name + content` 为每个切片生成 `dense_vector` 和 `sparse_vector`。`NodeImportMilvus` 按 `file_title` 删除旧切片后批量插入，并将 Milvus 自动主键写回切片的 `id`。

## Milvus 数据结构

### 主体 Collection

| 字段 | 类型/说明 |
| --- | --- |
| `id` | INT64，自动主键 |
| `file_title` | VARCHAR(100) |
| `item_name` | VARCHAR(100) |
| `dense_vector` | FLOAT_VECTOR，固定 1024 维 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |

- 稠密索引：`IVF_FLAT + COSINE`
- 稀疏索引：`SPARSE_INVERTED_INDEX + IP`
- 写入前按 `item_name` 删除已有主体记录。

### 切片 Collection

| 字段 | 类型/说明 |
| --- | --- |
| `id` | INT64，自动主键 |
| `file_title`、`title`、`item_name` | VARCHAR(100) |
| `content` | VARCHAR(10000) |
| `content_len`、`part` | INT64 |
| `dense_vector` | FLOAT_VECTOR，维度从首个切片动态获取 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |

- 稠密索引：`AUTOINDEX + COSINE`
- 稀疏索引：`SPARSE_INVERTED_INDEX + IP`
- 写入前按 `file_title` 删除已有切片记录。

## 知识检索 Graph

入口：`rag_engine/retrieval/main_query_graph.py`

```mermaid
flowchart TD
    Start["task_id + session_id + original_query"] --> Item["NodeItemNameConfirm：历史、主体确认、问题改写"]
    Item --> Decision{"是否已生成主体确认提示？"}
    Decision -->|是| Answer["NodeAnswerOutput：流式答案与图片输出"]
    Decision -->|否| Web["NodeWebSearchMcp：Tavily"]
    Decision -->|否| Vector["NodeSearchEmbedding：普通混合检索"]
    Decision -->|否| HyDE["NodeSearchEmbeddingHyde：HyDE 混合检索"]
    Web --> RRF["NodeRrf：仅融合两路本地召回"]
    Vector --> RRF
    HyDE --> RRF
    RRF --> Rerank["NodeRerank：合并 RRF 与 Web 结果后精排"]
    Rerank --> Answer
    Answer --> End(["结束"])
```

### 节点进度

| 节点 | 当前实现 | 状态 |
| --- | --- | --- |
| `NodeItemNameConfirm` | MongoDB 历史、LLM 主体提取/问题改写、Milvus 主体候选匹配 | 已实现 |
| `NodeWebSearchMcp` | Tavily Web 搜索，最多返回 10 条结果 | 已实现 |
| `NodeSearchEmbedding` | BGE-M3 + Milvus 稠密/稀疏混合检索 | 已实现 |
| `NodeSearchEmbeddingHyde` | LLM 生成 HyDE 文本后执行混合检索 | 已实现 |
| `NodeRrf` | 以 `K=60` 等权融合普通检索与 HyDE，返回 Top 10 | 已实现 |
| `NodeRerank` | 合并本地 RRF 与 Web 文档，调用 DashScope `qwen3-rerank` 精排 | 已实现 |
| `NodeAnswerOutput` | 组装检索上下文，流式生成答案、收集图片并保存助手消息 | 已实现 |

### 主体确认与召回

`NodeItemNameConfirm` 要求输入 `session_id` 和 `original_query`，将当前问题写入 MongoDB，并读取最近 10 条历史消息。LLM 提取商品名称并生成独立的 `rewritten_query` 后，节点使用 Milvus 以稠密/稀疏权重 `0.8/0.2` 搜索主体候选：

- 分数 `>=0.85`：自动确认主体，继续检索。
- 分数 `0.6~0.85`：返回候选主体，请用户确认。
- 分数 `<0.6`：提示用户重新描述。

主体确认后并行执行三路召回。普通检索和 HyDE 失败时分别降级为空列表，Web 搜索失败时同样返回空列表，避免单条召回分支直接中断 Graph。

### RRF 与精排

`NodeRrf` 只对普通本地检索和 HyDE 本地检索执行 Reciprocal Rank Fusion；任一分支为空时自动跳过，两路都为空时返回空结果。Web 搜索结果不参与 RRF，而是在 `NodeRerank` 中与 `rrf_chunks` 合并。

`NodeRerank` 调用 DashScope `qwen3-rerank`，最多保留 10 条、至少检查前 3 条，并使用以下阈值检测相关性分数断崖：

- 绝对差值：`RERANK_GAP_ABS=0.15`
- 相对差值：`RERANK_GAP_RATIO=0.2`

精排结果写入 `reranked_docs`，随后交给答案节点生成最终回答。

### 答案生成与流式输出

`NodeAnswerOutput` 将精排文档的来源、URL、标题和正文整理为参考上下文，并结合主体名称、改写后的问题和会话信息调用通用 LLM：

- LLM 输出通过 `delta` 事件逐段写入任务队列，由 SSE 实时推送到聊天页面。
- 从精排文档中提取 Markdown 图片 URL，去重后通过 `final` 事件返回。
- 完整答案、改写问题、主体名称和图片地址写入 MongoDB 会话历史。
- 主体无法自动确认时，直接通过 `final` 事件返回确认提示，不再执行后续召回。
- 查询节点执行期间通过 `progress` 事件推送运行中节点、已完成节点和任务状态。

## 文件导入服务

服务入口：`rag_engine/web/api/ingestion_service.py`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/upload` | 保存上传文件、备份原文件到 MinIO、生成 `task_id`，并在后台运行入库 Graph |
| `GET` | `/status/{task_id}` | 返回任务状态、运行中节点、已完成节点和各节点耗时 |

启动服务：

```powershell
uv run uvicorn rag_engine.web.api.ingestion_service:app --host 0.0.0.0 --port 8000
```

上传页面位于 `rag_engine/web/page/import.html`，当前固定请求 `http://127.0.0.1:8000`。服务允许跨域访问，但不会自动托管该 HTML，需要单独在浏览器中打开或交由静态文件服务提供。

当前上传文件保存在代码内固定的 `D:\Learn_AI\RAGProjectData\YYYYMMDD` 目录，原文件同时备份到 MinIO 的 `upload_file/YYYYMMDD/{task_id}/{filename}`。任务状态存放在当前 Python 进程内，服务重启后会丢失，多个 Worker 之间也不会共享。

## 知识问答服务

服务入口：`rag_engine/web/api/retrieval_service.py`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 检查问答 API 是否运行 |
| `POST` | `/query` | 接收 `query` 和 `session_id`，创建后台查询任务并返回 `task_id` |
| `GET` | `/stream/{task_id}` | 使用 SSE 推送 `progress`、`delta` 和 `final` 事件 |
| `GET` | `/history/{session_id}` | 获取当前会话最近的历史消息 |
| `DELETE` | `/history/{session_id}` | 清空当前会话历史 |

启动服务：

```powershell
uv run uvicorn rag_engine.web.api.retrieval_service:app --host 0.0.0.0 --port 8001
```

聊天页面位于 `rag_engine/web/page/chat.html`，使用浏览器本地存储维护 `session_id`，当前固定请求 `http://127.0.0.1:8001`。页面支持历史消息加载、会话清空、节点进度展示、流式文字渲染和答案图片展示。问答服务允许跨域访问，但不会自动托管该 HTML。

查询任务的状态和 SSE 数据队列均保存在当前 Python 进程内，因此问答服务应使用单 Worker 运行；进程重启后未完成任务和队列数据会丢失。

## 项目结构

以下仅列出当前未被 Git 忽略的核心代码：

```text
RAGProject/
├── .env.example
├── README.md
├── pyproject.toml
├── uv.lock
└── rag_engine/
    ├── config/
    │   ├── config.py
    │   └── prompt.py
    ├── infrastructure/
    │   ├── download_model.py
    │   ├── embedding_tool.py
    │   ├── milvus_tool.py
    │   ├── minio_tool.py
    │   ├── mongo_client_tool.py
    │   ├── reranker_tool.py
    │   ├── task_utils.py
    │   ├── sliding_window_rate_limiter.py
    │   ├── logger.py
    │   └── to_json_format.py
    ├── ingestion/
    │   ├── base.py
    │   ├── state.py
    │   ├── main_import_graph.py
    │   └── nodes/
    ├── retrieval/
    │   ├── base.py
    │   ├── state.py
    │   ├── main_query_graph.py
    │   └── nodes/
    └── web/
        ├── api/
        │   ├── ingestion_service.py
        │   └── retrieval_service.py
        └── page/
            ├── import.html
            └── chat.html
```

## 环境要求

- Python `>=3.13,<3.14`
- uv
- MinerU API（PDF 入库）
- OpenAI Chat Completions 兼容的通用 LLM 与视觉模型
- MinIO、Milvus、MongoDB
- Tavily API
- DashScope Qwen3-Rerank API
- 可由 `BGE_M3_PATH` 访问的 BGE-M3 模型
- 可选 NVIDIA GPU；当前 PyTorch/TorchVision 使用 CUDA 13.2 软件源

安装依赖：

```powershell
uv sync
```

如果运行环境不适合 CUDA 13.2，需要调整 `pyproject.toml` 中的 PyTorch 软件源或改用 CPU 配置。

## 环境变量

复制示例配置后填写真实值：

```powershell
Copy-Item .env.example .env
```

| 配置组 | 变量 |
| --- | --- |
| MinerU | `MINERU_API` |
| 视觉模型 | `VL_MODEL_NAME`、`VL_API_KEY`、`VL_BASE_URL`、`VL_TEMPERATURE` |
| 通用 LLM | `LLM_MODEL_NAME`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_TEMPERATURE` |
| MinIO | `MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET`、`MINIO_IMG_DIR` |
| BGE-M3 | `BGE_M3_PATH`、`BGE_M3`、`BGE_DEVICE`、`BGE_FP16`、`BGE_BATCH_SIZE` |
| Milvus | `MILVUS_URI`、`MILVUS_ITEM_COLLECTION`、`MILVUS_CHUNKS_COLLECTION` |
| MongoDB | `MONGO_URI`、`MONGO_DB_NAME`、`MONGO_COLLECTION_NAME` |
| Tavily | `TAVILY_API_KEY` |
| Qwen3-Rerank | `RERANK_API_KEY`、`RERANK_BASE_URL` |

完整模板见 [`.env.example`](.env.example)。`VL_TEMPERATURE` 和 `LLM_TEMPERATURE` 在模块导入时直接转换为浮点数，不能省略；`BGE_M3` 当前为预留字段，向量代码实际使用 `BGE_M3_PATH`。

## 运行方式

### 直接运行入库 Graph

```python
from rag_engine.ingestion.main_import_graph import ImportMainGraphRunner

state = {
    "task_id": "ingestion-001",
    "local_file_path": r"D:\documents\manual.pdf",
    "local_dir": r"D:\RAGProjectData",
}

result = ImportMainGraphRunner.create_and_run(state)
```

- `local_file_path` 支持 `.pdf` 和 `.md`。
- PDF 输入必须提供 `local_dir` 和有效的 `MINERU_API`。
- `task_id` 用于查询节点进度；直接调用时应自行生成非空、唯一值。
- Runner 创建 `NodeMDImg` 时会初始化 MinIO，因此完整入库 Graph 始终需要有效的 MinIO 配置。

### 直接运行检索 Graph

```python
from uuid import uuid4

from rag_engine.infrastructure.task_utils import create_queue
from rag_engine.retrieval.main_query_graph import QueryMainGraphRunner

task_id = str(uuid4())
create_queue(task_id)

state = {
    "task_id": task_id,
    "session_id": "session-001",
    "original_query": "HAK180 烫金机如何使用？",
}

result = QueryMainGraphRunner.create_and_run(state)
```

检索 Runner 初始化时会连接 MongoDB；完整链路还需要通用 LLM、BGE-M3、Milvus、Tavily 和 Qwen3-Rerank。查询节点会向任务队列写入进度和答案事件，因此直接调用前必须先为 `task_id` 创建队列。实际交互建议使用问答 API 和 SSE 接口。

## 已完成功能

- [x] 建立 PDF/Markdown 知识入库 Graph
- [x] 接入 MinerU、视觉模型、MinIO、BGE-M3 和 Milvus
- [x] 实现主体识别、标题分段、长文本切片和向量写入
- [x] 建立知识检索 Graph 和 MongoDB 会话历史
- [x] 实现主体确认、问题改写、普通检索、HyDE 和 Tavily Web 搜索
- [x] 对齐检索 State 字段并实现本地双路 RRF
- [x] 接入 DashScope Qwen3-Rerank，并合并本地与 Web 结果
- [x] 实现基于检索上下文的流式答案生成、图片提取和助手消息持久化
- [x] 提供文件上传、后台入库、进度查询 API 和上传页面
- [x] 提供查询、SSE 流式输出、历史管理 API 和聊天页面

当前项目已按既定需求完成。

## 技术栈

- **LangGraph**：入库与检索工作流编排
- **LangChain**：LLM、视觉模型和文本切分组件
- **MinerU**：PDF 结构化解析
- **BGE-M3 / PyMilvus Model**：稠密与稀疏向量化
- **Milvus**：主体和文档切片的向量存储与混合检索
- **MongoDB / PyMongo**：会话历史
- **Tavily**：Web 搜索
- **DashScope Qwen3-Rerank**：候选文档精排
- **MinIO**：图片与原始上传文件存储
- **FastAPI / Uvicorn / SSE**：文件导入、知识问答与流式输出接口
- **PyTorch / TorchVision**：本地向量模型运行
- **uv**：依赖与环境管理

## 注意事项

- MinIO 客户端当前固定使用非 TLS 连接，并将 Bucket 设置为公开读取；生产环境应改用 HTTPS、私有 Bucket 和签名 URL。
- 图片节点每次会清理整个 `MINIO_IMG_DIR` 前缀，不按文档或 `task_id` 隔离，连续导入可能删除此前文档的图片。
- 图片上传路径和公开 URL 均包含 `MINIO_IMG_DIR/{filename}`。
- PDF 解析会覆盖 `local_dir` 下同名文件的 ZIP 和解压目录。
- Milvus 主体与切片更新采用“先删后插”，不是事务；插入失败时可能暂时丢失旧数据。
- `/upload` 当前未限制文件扩展名，非 PDF/Markdown 文件会在后台入库阶段失败。
- 后台任务捕获异常后只更新为 `failed`，当前状态接口不会返回具体错误原因。
- 导入和问答服务的任务状态均保存在进程内存中，不适合多 Worker 共享，也不会跨重启保留。
- 上传目录以及两个前端页面的 API 地址当前为代码中的固定值，部署到其他机器时需要同步调整。

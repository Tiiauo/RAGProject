# RAGProject

一个使用 **LangGraph** 编排的 RAG（Retrieval-Augmented Generation，检索增强生成）项目，包含相互独立的知识入库 Graph 和知识查询 Graph。

当前完成情况：

- **知识入库 Graph**：PDF/Markdown 路由、MinerU 解析、图片理解、文档切片、主体识别、BGE-M3 混合向量化和 Milvus 写入均已有实际实现。
- **知识查询 Graph**：State、节点基类、七个查询节点和并行检索路由已经建立，但节点内部仍以 TODO 或空结果为主，尚不能完成真实检索问答。
- **服务层**：FastAPI 已加入依赖，但尚未提供正式的入库或查询接口。

> “已实现”表示代码逻辑已经接入主 Graph，不代表所有外部服务组合都已完成自动化集成测试或达到生产可用标准。

## 总体架构

```mermaid
flowchart LR
    Source["PDF / Markdown"] --> ImportGraph["知识入库 Graph<br/>已实现代码链路"]
    ImportGraph --> MinIO[("MinIO 图片存储")]
    ImportGraph --> ItemCollection[("Milvus 主体 Collection")]
    ImportGraph --> ChunkCollection[("Milvus 切片 Collection")]

    Query["用户问题"] --> QueryGraph["知识查询 Graph<br/>骨架已建立"]
    ItemCollection --> QueryGraph
    ChunkCollection --> QueryGraph
    QueryGraph -.-> Web["Web Search MCP"]
    QueryGraph --> Answer["最终答案"]

    classDef ready fill:#dff7e5,stroke:#24924d,color:#163d24
    classDef building fill:#fff5d6,stroke:#c28b16,color:#4d3908,stroke-dasharray:5 5
    class ImportGraph,MinIO,ItemCollection,ChunkCollection ready
    class QueryGraph,Web,Answer building
```

两条 Graph 使用各自独立的 State 和节点基类，通过 Milvus 中的主体数据和文档切片数据衔接。

## 知识入库 Graph

### 工作流

```mermaid
flowchart TD
    Start(["开始"]) --> Entry["NodeEntry<br/>校验文件并识别类型"]
    Entry -->|PDF| PDFToMD["NodePDFToMD<br/>MinerU 结构化解析"]
    Entry -->|Markdown| MDImage["NodeMDImg<br/>图片理解与链接替换"]
    PDFToMD --> MDImage
    MDImage --> Split["NodeDocumentSplit<br/>标题分段与长文本切片"]
    Split --> Item["NodeItemNameRecognition<br/>主体识别与主体入库"]
    Item --> Embedding["NodeBGEEmbedding<br/>稠密 + 稀疏向量化"]
    Embedding --> Milvus["NodeImportMilvus<br/>文档切片入库"]
    Milvus --> End(["结束"])
```

### 节点完成状态

| 节点 | 当前职责 | 状态 |
| --- | --- | --- |
| `NodeEntry` | 校验输入文件，识别 PDF/Markdown 并设置条件路由字段 | 已实现 |
| `NodePDFToMD` | 上传 PDF 到 MinerU，轮询解析结果，下载并解压 Markdown | 已实现 |
| `NodeMDImg` | 识别 Markdown 图片、生成描述、上传 MinIO 并替换图片链接 | 已实现 |
| `NodeDocumentSplit` | 按 Markdown 标题切段，并对长文本递归切片 | 已实现 |
| `NodeItemNameRecognition` | 使用 LLM 识别主体名称，写入切片并维护主体 Collection | 已实现 |
| `NodeBGEEmbedding` | 使用本地 BGE-M3 为切片生成稠密向量和稀疏向量 | 已实现 |
| `NodeImportMilvus` | 创建切片 Collection、替换同名文档数据并写入切片 | 已实现 |

### PDF 解析

`NodePDFToMD` 通过 MinerU API 完成以下流程：

```mermaid
flowchart LR
    Check["校验 pdf_path、local_dir、Token"] --> Batch["创建 MinerU 批次"]
    Batch --> Upload["上传 PDF"]
    Upload --> Poll["按 batch_id 轮询"]
    Poll --> Download["下载结果 ZIP"]
    Download --> Unzip["解压到 local_dir/task_id/文件名/"]
    Unzip --> Rename["full.md 重命名为 原文件名.md"]
    Rename --> State["写回 State.md_path"]
```

假设 `task_id=T1-manual`、输入文件为 `manual.pdf`、`local_dir=D:\\RAGProjectData`，主要本地产物为：

```text
D:\RAGProjectData\
└── T1-manual\
    ├── manual.zip
    └── manual\
        ├── manual.md
        └── images\                 # MinerU 解析出的图片
```

重新处理相同 `task_id` 下的同名 PDF 时，`local_dir/task_id/文件名/` 会先被删除再重新解压。

### Markdown 图片处理

`NodeMDImg` 读取 Markdown 同级的 `images/` 目录：

```mermaid
flowchart LR
    Read["读取 Markdown"] --> Images{"存在可处理图片？"}
    Images -->|否| Original["返回原始 md_content"]
    Images -->|是| Match["匹配 Markdown 图片引用"]
    Match --> Context["获取图片前后各 300 字符"]
    Context --> Vision["视觉模型生成中文描述"]
    Vision --> Upload["上传到 MinIO task_id 前缀"]
    Upload --> Replace["替换 alt 文本和图片 URL"]
    Replace --> State["写回 State.md_content"]
```

当前行为：

- 支持 `.jpg`、`.jpeg`、`.png`、`.gif`、`.bmp` 和 `.webp`。
- 使用 OpenAI Chat Completions 兼容的视觉模型，当前限流为 `60 RPM`。
- 单次模型调用超时为 60 秒，最多重试 3 次；单图失败不会中断其他图片。
- 成功图片上传到 `MINIO_BUCKET/{task_id}/`，Markdown 中的本地引用被替换为 MinIO HTTP URL。
- 如果没有图片或全部处理失败，返回原始 `md_content`。
- 当前不会生成新的 Markdown 文件；处理结果只通过 `State.md_content` 传给下游节点。
- 每次上传前会清理当前 `task_id` 前缀下的已有对象，同一任务重新运行会覆盖历史图片。

### 文档切片

`NodeDocumentSplit` 优先读取 `State.md_content`，不存在有效内容时回退读取 `State.md_path`。

```mermaid
flowchart LR
    Content["md_content / md_path"] --> Normalize["统一换行符"]
    Normalize --> Section["按 H1-H6 标题切分"]
    Section --> Decision{"正文长度 ≥ 300？"}
    Decision -->|否| Keep["保留完整 Section"]
    Decision -->|包含 HTML table| KeepTable["表格 Section 保持完整"]
    Decision -->|是| Recursive["按段落、句子和空格递归切分"]
    Keep --> Chunks["State.chunks"]
    KeepTable --> Chunks
    Recursive --> Chunks
```

当前策略：

- 支持 Markdown `#` 至 `######` 标题，代码围栏内的 `#` 不视为标题。
- `chunk_size=300`、`chunk_overlap=0`，长度按 Python 字符数计算。
- 长 Section 使用 `RecursiveCharacterTextSplitter`。
- 含 `<table` 的 Section 暂不继续拆分，避免破坏 HTML 表格。
- 切片包含 `title`、`content`、`file_title`、`part` 和 `content_len`；`part=0` 表示没有二次拆分，长切片从 1 开始编号，`content_len` 表示原 Section 的总长度。
- `backup_chunks()` 方法仍保留，但主流程中的调用目前已注释，因此不会生成 JSON 备份，也不会写入 `chunks_json_path`。

`tests/node_document_split_v2.py` 是未接入主 Graph 的实验版本，用于探索原子块、Markdown/HTML 表格和更严格的长度预算。

### 主体识别与主体 Collection

`NodeItemNameRecognition`：

1. 从切片中截取最多 10,000 字符的上下文。
2. 使用通用 LLM 和专用 Prompt，要求返回 JSON 格式的 `item_name`。
3. 识别失败或结果为空时回退使用 `file_title`。
4. 将 `item_name` 写入每一个切片。
5. 为主体名称生成 BGE-M3 稠密/稀疏向量，并写入 Milvus 主体 Collection。
6. 写入前按 `item_name` 删除旧记录，实现同主体替换。

### 切片向量化与入库

`NodeBGEEmbedding` 将每个切片的 `item_name + content` 作为输入，通过本地 BGE-M3 生成：

- `dense_vector`：稠密向量。
- `sparse_vector`：稀疏词项权重向量。

`NodeImportMilvus` 随后创建或复用切片 Collection，按 `file_title` 删除旧数据，批量插入新切片，并把 Milvus 返回的主键写回各切片的 `id`。

## Milvus 数据结构

项目当前维护两个 Collection，名称由环境变量决定。

### 主体 Collection

| 字段 | 类型/说明 |
| --- | --- |
| `id` | INT64，自动主键 |
| `file_title` | VARCHAR(100) |
| `item_name` | VARCHAR(100) |
| `dense_vector` | FLOAT_VECTOR，当前固定 1024 维 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |

- 稠密索引：`IVF_FLAT + COSINE`。
- 稀疏索引：`SPARSE_INVERTED_INDEX + IP`。

### 切片 Collection

| 字段 | 类型/说明 |
| --- | --- |
| `id` | INT64，自动主键 |
| `file_title` | VARCHAR(100) |
| `title` | VARCHAR(100) |
| `content` | VARCHAR(10000) |
| `content_len` | INT64 |
| `item_name` | VARCHAR(100) |
| `part` | INT64 |
| `dense_vector` | FLOAT_VECTOR，维度从当前切片向量动态获取 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |

- 稠密索引：`AUTOINDEX + COSINE`。
- 稀疏索引：`SPARSE_INVERTED_INDEX + IP`。

## 知识查询 Graph

查询侧已建立独立的 `QueryGraphState`、节点基类和 Graph 路由：

```mermaid
flowchart TD
    Start(["用户问题"]) --> Item["NodeItemNameConfirm<br/>确认核心主体"]
    Item --> Decision{"已有可直接返回的 answer？"}
    Decision -->|是| Answer["NodeAnswerOutput"]
    Decision -->|否| Web["NodeWebSearchMcp"]
    Decision -->|否| Vector["NodeSearchEmbedding"]
    Decision -->|否| HyDE["NodeSearchEmbeddingHyde"]
    Web --> RRF["NodeRrf<br/>多路结果融合"]
    Vector --> RRF
    HyDE --> RRF
    RRF --> Rerank["NodeRerank"]
    Rerank --> Answer
    Answer --> End(["结束"])
```

### 查询节点状态

| 节点 | 规划职责 | 当前状态 |
| --- | --- | --- |
| `NodeItemNameConfirm` | 确认用户问题中的核心商品名称 | 骨架，返回原 State |
| `NodeWebSearchMcp` | 调用外部搜索补充信息 | 骨架，返回空列表 |
| `NodeSearchEmbedding` | 执行 Milvus 普通混合检索 | 骨架，返回空列表 |
| `NodeSearchEmbeddingHyde` | 通过 HyDE 扩展查询并检索 | 骨架，返回空列表 |
| `NodeRrf` | 使用 Reciprocal Rank Fusion 融合多路召回 | TODO |
| `NodeRerank` | 使用 Cross-Encoder 重排 | TODO |
| `NodeAnswerOutput` | 组装上下文并生成最终答案 | TODO |

查询 Graph 的路由和连接关系可以编译，但当前结果不代表真实检索或回答能力。

### Query State

| 阶段 | 字段 |
| --- | --- |
| 会话 | `session_id`、`message_id`、`history` |
| 问题处理 | `original_query`、`rewritten_query`、`item_names` |
| 多路召回 | `embedding_chunks`、`hyde_embedding_chunks`、`web_search_docs` |
| 融合重排 | `rrf_chunks`、`reranked_docs` |
| 回答生成 | `prompt`、`answer` |

## 项目结构

```text
RAGProject/
├── pyproject.toml
├── uv.lock
├── .env.example
├── models/
│   └── bge-m3/                          # 本地模型，已被 Git 忽略
├── tests/                               # 本地实验，已被 Git 忽略
│   ├── gpu_test.py
│   └── node_document_split_v2.py
└── tiiauo/
    ├── config/
    │   ├── config.py                    # 外部服务与模型配置
    │   └── prompt.py                    # 主体识别 Prompt
    ├── import_process/
    │   ├── base.py
    │   ├── state.py
    │   ├── main_import_graph.py         # 入库 Graph 入口
    │   └── nodes/
    │       ├── node_entry.py
    │       ├── node_pdf_to_md.py
    │       ├── node_md_img.py
    │       ├── node_document_split.py
    │       ├── node_item_name_recognition.py
    │       ├── node_bge_embedding.py
    │       └── node_import_milvus.py
    ├── query_process/
    │   ├── base.py
    │   ├── state.py
    │   ├── main_query_graph.py          # 查询 Graph 入口
    │   └── nodes/
    │       ├── node_item_name_confirm.py
    │       ├── node_web_search_mcp.py
    │       ├── node_search_embedding.py
    │       ├── node_search_embedding_hyde.py
    │       ├── node_rrf.py
    │       ├── node_rerank.py
    │       └── node_answer_output.py
    └── tool/
        ├── download_model.py
        ├── embedding_tool.py
        ├── milvus_tool.py
        ├── minio_tool.py
        ├── sliding_window_rate_limiter.py
        ├── logger.py
        └── to_json_format.py
```

`rag_engine/ingestion/nodes_back/` 是本地备份目录，不属于当前主流程。

## State 数据流

入库 Graph 的主要字段：

| 类别 | 字段 | 用途 |
| --- | --- | --- |
| 任务 | `task_id` | 隔离本地文件和 MinIO 对象 |
| 路由 | `is_md_read_enabled`、`is_pdf_read_enabled` | 选择 PDF 或 Markdown 分支 |
| 路径 | `local_file_path`、`local_dir`、`pdf_path`、`md_path` | 输入文件与解析产物路径 |
| 文档 | `file_title`、`md_content` | 标题和处理后的 Markdown 全文 |
| 切片 | `chunks` | 切片及其主体、向量和 Milvus ID |
| 主体 | `item_name` | 当前文档识别出的主要商品/对象名称 |

`ImportGraphState` 中仍声明了 `chunks_json_path` 和 `embeddings_content`，但当前主流程没有写入这两个字段；实际向量直接保存在 `chunks` 的 `dense_vector`、`sparse_vector` 中。

## 环境要求

- Python `>=3.13,<3.14`
- 推荐使用 uv 管理环境和锁定依赖
- MinerU API
- 支持图片输入的 OpenAI 兼容视觉模型
- OpenAI 兼容通用 LLM
- MinIO
- Milvus
- 本地 BGE-M3 模型
- 可选 NVIDIA GPU；项目当前将 PyTorch/TorchVision 指向 CUDA 13.2 软件源

## 安装依赖

```powershell
uv sync
```

如果当前机器不适合 CUDA 13.2，需要先调整 `pyproject.toml` 中的 PyTorch 软件源或选择 CPU 版本。

## 下载 BGE-M3

项目提供 ModelScope 下载脚本：

```powershell
uv run python -m tiiauo.tool.download_model
```

默认下载到：

```text
models/bge-m3/
```

模型文件体积较大，`models/` 已被 `.gitignore` 忽略。可以运行以下脚本检查 PyTorch 和 CUDA：

```powershell
uv run python tests/gpu_test.py
```

## 环境变量

在项目根目录创建 `.env`。当前代码实际使用的配置如下：

```dotenv
# MinerU PDF 解析
MINERU_API=your_mineru_api_token

# 视觉模型：Markdown 图片理解
VL_MODEL_NAME=your_vision_model_name
VL_API_KEY=your_vision_model_api_key
VL_BASE_URL=https://your-vision-provider.example/v1
VL_TEMPERATURE=0

# 通用 LLM：主体名称识别
LLM_MODEL_NAME=your_llm_model_name
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://your-llm-provider.example/v1
LLM_TEMPERATURE=0

# MinIO
MINIO_ENDPOINT=127.0.0.1:9000
MINIO_ACCESS_KEY=your_minio_access_key
MINIO_SECRET_KEY=your_minio_secret_key
MINIO_BUCKET=rag-images

# BGE-M3
BGE_M3_PATH=./models/bge-m3
BGE_DEVICE=cuda
BGE_FP16=true
BGE_BATCH_SIZE=16

# Milvus
MILVUS_URI=http://127.0.0.1:19530
MILVUS_ITEM_COLLECTION=rag_items
MILVUS_CHUNKS_COLLECTION=rag_chunks
```

说明：

- `BGE_DEVICE` 可按运行环境设置为 `cuda` 或 `cpu`；使用 CPU 时建议将 `BGE_FP16=false`。
- `MINIO_ENDPOINT` 当前应填写不带 `http://` 或 `https://` 的地址。
- 当前 `.env.example` 仍只包含 MinerU 和视觉模型的基础示例；运行完整入库链路时，应以本节列出的实际配置为准。
- `.env` 已被 Git 忽略，不要提交真实 Token、API Key、数据库地址或存储凭据。

## 运行知识入库 Graph

当前入口包含本地调试路径，直接运行前需先修改示例状态：

```powershell
uv run python -m tiiauo.import_process.main_import_graph
```

也可以在代码中调用：

```python
from rag_engine.ingestion.main_import_graph import ImportMainGraphRunner

initial_state = {
    "task_id": "T1-example",
    "local_file_path": r"D:\\documents\\manual.pdf",
    "local_dir": r"D:\\RAGProjectData",
}

result = ImportMainGraphRunner.create_and_run(initial_state)
print(result)
```

运行说明：

- `local_file_path` 支持 `.pdf` 和 `.md`。
- PDF 输入还需要 `local_dir` 和 `MINERU_API`；Markdown 输入会跳过 MinerU。
- `task_id` 用于本地产物与 MinIO 对象隔离，是完整入库流程的必填业务字段，应使用稳定且唯一、不含路径分隔符的值。
- 创建 `ImportMainGraphRunner` 时会初始化 MinIO 客户端，因此即使当前文档没有图片，也需要正确配置并启动 MinIO。
- 完整链路还需要视觉模型、通用 LLM、本地 BGE-M3 和 Milvus 可用。

## 运行知识查询 Graph

```powershell
uv run python -m tiiauo.query_process.main_query_graph
```

当前入口仅用于验证查询 Graph 的节点连接和路由。各查询节点尚未实现真实业务逻辑，请勿把运行结果视为有效检索答案。

## 开发约定

- 入库节点继承 `tiiauo.import_process.base.NodeBase`。
- 查询节点继承 `tiiauo.query_process.base.NodeBase`。
- 节点需要设置唯一的 `name` 并实现 `process(state)`。
- 新节点需在对应 Graph 的 `add_nodes()` 中注册，并在 `add_edges()` 中声明连接关系。
- 外部服务地址和密钥通过环境变量提供，不在节点中硬编码。
- 节点输入输出应保持可序列化，方便日志、重试和后续持久化。

## Roadmap

- [x] 建立知识入库 Graph 与统一节点接口
- [x] 支持 PDF/Markdown 条件路由
- [x] 接入 MinerU PDF 解析
- [x] 实现视觉模型图片理解与 MinIO 上传
- [x] 实现 Markdown 标题分段与长文本切片
- [x] 实现 LLM 主体识别和主体 Collection
- [x] 接入本地 BGE-M3 稠密/稀疏向量化
- [x] 实现 Milvus 切片 Collection 与文档替换写入
- [x] 建立知识查询 Graph、State 和并行检索路由骨架
- [ ] 实现查询主体确认与问题改写
- [ ] 实现 Milvus 普通混合检索
- [ ] 实现 HyDE 检索
- [ ] 接入 Web Search MCP
- [ ] 实现 RRF 融合与 Cross-Encoder 重排
- [ ] 实现带引用的答案生成
- [ ] 增加入库与查询 Graph 的单元测试、集成测试和失败恢复
- [ ] 决定是否恢复切片 JSON 备份，并清理未使用的 State 字段
- [ ] 增加配置校验、命令行参数或 FastAPI 服务
- [ ] 完善 MinIO 私有访问、对象生命周期和并发隔离

## 技术栈

- **LangGraph**：入库与查询工作流编排
- **LangChain**：LLM/视觉模型接入与文本组件
- **MinerU**：PDF 结构化解析
- **BGE-M3 / PyMilvus Model**：稠密和稀疏向量化
- **Milvus**：主体与文档切片向量存储
- **MinIO**：文档图片对象存储
- **PyTorch / TorchVision（CUDA 13.2）**：本地模型运行基础
- **ModelScope**：BGE-M3 模型下载
- **FastAPI（尚未接入入口）**：后续服务层
- **uv**：依赖与虚拟环境管理

## 注意事项

- MinIO 客户端当前固定使用非 TLS 连接，并会把 Bucket 设置为公开读取；不要存放敏感图片，生产环境应改为私有 Bucket、HTTPS 和签名 URL。
- 图片节点以未经尾部 `/` 限定的 `task_id` 作为 MinIO 删除前缀；空值可能清空整个 Bucket，相近前缀也可能互相影响。当前必须保证 `task_id` 非空、唯一且前缀不冲突。
- PDF 解析会覆盖相同 `task_id` 和文件名对应的解压目录。
- 主体写入前按 `item_name` 删除旧记录；切片写入前按 `file_title` 删除旧记录。该“先删后插”流程不是事务，写入失败时可能暂时丢失旧数据。
- 本地 `models/`、`tests/` 和 `nodes_back/` 当前均被 `.gitignore` 忽略。
- 当前没有被 Git 跟踪的自动化测试套件；本地 `tests/` 主要用于 GPU 检查和切片 V2 实验。
- 查询 Graph 目前是架构骨架，不具备真实搜索、融合、重排或答案生成能力。

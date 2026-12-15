# Doc RAG Workbench

基于 **FastAPI + PostgreSQL (pgvector) + Redis (Arq) + SentenceTransformers** 构建的异步文档知识库与 RAG（检索增强生成）问答工作台。

## 核心特性

- **异步文档入库流水线**：上传接口接收文件后落盘入库并推送 Redis/Arq 后台任务，立即返回 `202 Accepted`，避免大文件解析与向量推理阻塞 HTTP 请求。
- **多格式解析与滑动窗口切块**：支持 `.pdf`（PyMuPDF 按页提取）、`.txt`、`.md`，按可配置的 `chunk_size` 与 `chunk_overlap` 滑动窗口分块，保留页码与偏移量元数据。
- **本地向量化与 pgvector 存储**：使用 `SentenceTransformer`（默认 `Orange/orange-nomic-v1.5-1536`，1536 维归一化向量）在独立线程池中生成向量并持久化至 PostgreSQL `pgvector`。
- **语义检索与带引用问答**：支持全库或单文档维度的余弦相似度 Top-K 召回；接入任意 OpenAI 兼容大模型 API，生成带 `[1]`、`[2]` 页码角标的回答并返回原文证据。
- **内置 Web 工作台**：零构建依赖，随 FastAPI 自动托管，支持拖拽上传、进度轮询、文档管理、语义检索与智能问答可视化演示。

## 系统架构

```text
Web 工作台 / HTTP API (FastAPI)
   ├── POST /api/documents/upload ──► 保存本地文件 + 写入 documents(pending) + 推入 Redis 队列
   │                                          │
   │                                          ▼
   │                                   Arq Worker 后台消费
   │                                   ├── PyMuPDF / 文本解析 + 滑动窗口切块
   │                                   ├── SentenceTransformer 1536 维向量化
   │                                   └── 写入 PostgreSQL (pgvector) document_chunks
   │
   ├── POST /api/rag/search       ──► 问题向量化 ──► pgvector 余弦相似度 Top-K 召回
   └── POST /api/rag/ask          ──► Top-K 召回 ──► 组装带来源编号 Prompt ──► LLM 生成带引用回答
```

## 快速启动

### 1. 启动 PostgreSQL (`pgvector`) 与 Redis
```bash
docker compose up -d
```

### 2. 配置环境变量
进入 `backend` 目录，复制环境变量模板并填入你的大模型 API Key（兼容 DeepSeek / 智谱 / 通义千问 / OpenAI 等）：
```bash
cd backend
cp .env.example .env
# 编辑 .env，填写 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL
```

### 3. 安装依赖并启动服务
```bash
uv sync
```
分别在两个终端启动后端 Web 服务与后台任务 Worker：
```bash
# 终端 1：启动 FastAPI（含内置 Web 工作台）
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2：启动 Arq 后台 Worker
uv run arq app.worker.WorkerSettings
```

### 4. 访问工作台
- **Web 工作台**：`http://127.0.0.1:8000`
- **Swagger API 文档**：`http://127.0.0.1:8000/docs`

## 主要 API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/documents/upload` | 上传 `.pdf` / `.txt` / `.md` 并触发后台异步入库 |
| `GET` | `/api/documents` | 获取文档列表及分块统计 |
| `GET` | `/api/documents/{id}` | 查询单个文档处理状态、页数与分块数 |
| `DELETE` | `/api/documents/{id}` | 删除文档及其关联分块和本地文件 |
| `POST` | `/api/rag/search` | 基于 `pgvector` 的向量语义相似度检索 |
| `POST` | `/api/rag/ask` | 完整 RAG 问答（返回回答与原文页码引用） |
| `GET` | `/health` | 服务健康检查 |

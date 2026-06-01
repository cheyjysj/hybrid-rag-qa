# 基于 LangGraph 的多领域自适应 RAG 问答系统

基于 LangGraph 构建状态化 Agent 工作流，支持"人大招生领域库"与"维基百科通用库"的自动路由。采用**双路径意图识别**（轻量分类器 + LLM 兜底）、**混合检索**（BM25+Vector+RRF）与 **BGE-Reranker 重排序**，并结合**多查询重写**处理用户模糊表述。通过 **Vercel AI SDK + Next.js** 构建流式前端，**Docker Compose** 编排部署。

`LangGraph` `RAGAS` `Hybrid Search` `BGE-Reranker` `ChromaDB` `FastAPI` `Vercel AI SDK` `Next.js` `Redis` `Docker`

**GitHub**: [https://github.com/cheyjysj/hybrid-rag-qa](https://github.com/cheyjysj/hybrid-rag-qa)

---

## 🔍 项目简介

本项目实现了一个**双知识库智能问答助手**，核心设计思路：

1. **意图识别**：用户问题进来后，先判断属于"人大招生领域"还是"维基百科通用知识"
2. **查询重写**：将模糊口语化查询扩展为多个明确变体
3. **混合检索**：每个变体执行 BM25 + 向量双路召回 + RRF 融合 + CrossEncoder 精排
4. **多查询融合**：所有变体的检索结果再次 RRF 融合，取 Top-5 作为上下文
5. **生成答案**：DeepSeek 严格基于检索文档回答问题

系统在 DomainRAG 485 条测试集上取得 **MRR 0.695**（相对纯向量检索提升 **+40.2%**），在 31 条 RAGAS 评测集上查询重写后 **Faithfulness 提升 7.3%**。

---

## 🚀 核心特性

### 1️⃣ 双路径意图识别（显式 + 隐式）

- **显式路径**：轻量级分类器（复用 BGE embedding 挂载 Linear 分类头），置信度 ≥ 0.7 时直接路由
- **隐式路径**：分类器置信度不足时降级到 DeepSeek 语义分析兜底
- 训练集：485 条 domain 问题 + 300 条 wiki 采样 + 30+ 条人工标注边界案例
- 效果：路由准确率 >95%，95% 以上请求走快速路径
- 来源：`classifier/collect_training_data.py`

### 2️⃣ 混合检索架构

```
用户查询 → Vector Search (BGE, top_k=8) + BM25 Search (rank_bm25, top_k=8)
        → RRF 融合 (K=60, top_k=20)
        → CrossEncoder Rerank (bge-reranker-large) → top_5
```

- **向量检索**：ChromaDB + `bge-small-zh-v1.5`（余弦相似度）
- **关键词检索**：`rank_bm25` + jieba（中文）/ 空格分词（英文）
- **重排序**：`bge-reranker-large` 交叉编码器二次排序
- **多查询融合**：原始查询 + N 个重写变体 → 第二层 RRF 融合

### 3️⃣ 模糊查询处理（查询重写）

用户口语化表通过 LLM 扩展为 1-3 个语义变体（如"三试费是多少"、"复试费用"、"专硕报名费"）。所有变体执行独立检索后再 RRF 融合，有效解决用户输入模糊、表达不清的问题。

### 4️⃣ 全栈流式前端（Vercel AI SDK + Next.js 16）

- **Vercel AI SDK `useChat`**：开箱即用的消息列表、输入状态、加载态、错误重试管理
- **SSE 流式代理**：Next.js API Route 解析 Python 后端 SSE 流，过滤 `type: "text"` 事件转发
- **中文乱码处理**：ReadableStream 中维护 buffer，拼接不完整字节后再解码
- **打字机效果**：实时逐 token 展示

### 5️⃣ 分层记忆架构（Redis + MemorySaver）

通过 `MEMORY_BACKEND` 环境变量切换：

| 后端 | 对话历史 | LangGraph Checkpointer | 适用场景 |
|------|----------|----------------------|----------|
| `memory`（默认） | InMemoryMemory（6 轮） | MemorySaver | 本地开发、单容器 |
| `redis` | RedisMemory（TTL 1h） | RedisCheckpointerSaver（TTL 24h） | 生产部署、多容器共享 |

Redis 模式下对话 1 小时、checkpoint 24 小时自动过期，避免存储膨胀。

### 6️⃣ 工程落地

- 30 万+ 文档（14,406 条人大招生 + 28 万+ 维基百科）清洗、标注领域标签、写入 ChromaDB
- 10 个领域独立 BM25 索引预构建 + 全量兜底索引，按需加载
- Embedding 模型单例加载，共享给双检索器，避免内存翻倍
- Docker 多阶段构建 + `.dockerignore`，镜像体积压缩 60%+


---

## 🧪 评估结果

### 检索质量评估（FlashRAG DomainRAG 测试集，485 条）

| 方法 | Hit@1 | Hit@5 | MRR | 相对 Vector 提升 |
|------|-------|-------|-----|-----------------|
| Vector Only | 0.4247 | 0.6124 | 0.4954 | — |
| BM25 Only | 0.4763 | 0.5732 | 0.5092 | +2.78% |
| Hybrid (RRF) | 0.4825 | 0.6825 | 0.5592 | +12.89% |
| **Hybrid + Rerank** | **0.6598** | **0.7443** | **0.6947** | **+40.23%** |

### 查询重写效果评估（RAGAS，31 条混合问答对）

评测框架：RAGAS（Retrieval Augmented Generation Assessment），Judge LLM = DeepSeek，Embedding = BGE

| 指标 | 含义 | 基线 | 查询重写后 | 提升 |
|------|------|------|-----------|------|
| **Faithfulness** | 答案忠实于检索文档的程度 | **0.776** | **0.847** | **+7.3%** |
| **Answer Correctness** | 答案与 ground truth 的语义正确性 | **0.410** | **0.451** | **+10.0%** |
| Context Precision | 检索片段中相关比例 | 0.469 | 0.473 | +0.9% |

> 查询重写对 Faithfulness 和 Answer Correctness 提升显著，说明多查询扩展帮助召回更相关文档，减少了幻觉和错误回答。

### 评测集构建

从两个知识库人工抽选 31 条真实问答对（`test_queries.jsonl`）：

| 来源 | 数量 | 语言 |
|------|------|------|------|
| domainrag（人大招生） | 16 | 中文 |
| wiki30k（维基百科） | 15 | 英文 |

---

## 🛠️ 技术栈

| 组件 | 技术选型 |
|------|---------|
| 问答流程编排 | LangGraph + StateGraph |
| 向量数据库 | ChromaDB (PersistentClient) |
| Embedding 模型 | BAAI/bge-small-zh-v1.5（本地） |
| Rerank 模型 | BAAI/bge-reranker-large（本地） |
| 关键词检索 | rank_bm25 + jieba（中文）/ 正则（英文） |
| 意图分类器 | Embedding + Linear Head（复用 BGE） |
| LLM 生成 | DeepSeek Chat API |
| 后端框架 | FastAPI + SSE |
| 前端框架 | Next.js 16 + React 19 + Tailwind CSS |
| 前端 AI SDK | Vercel AI SDK (`ai` v4) — `useChat` |
| 会话记忆 | MemorySaver / Redis（TTL 自动过期） |
| 评估框架 | RAGAS (Faithfulness, Answer Correctness, Context Precision) |
| 容器化 | Docker + Docker Compose (3 服务：backend + frontend + redis) |

---

## 📂 项目结构

```
RAG_project/
├── agent/                       # LangGraph Agent 核心
│   ├── agent_core.py            # 图定义（router → rewrite → retrieve → generate）
│   └── run_agent.py             # 离线 Agent 测试入口
├── knowledge_base/              # 检索器实现
│   ├── hybrid_retriever.py      # 基础混合检索（domainrag）
│   ├── wiki_hybrid_retriever.py # 领域感知检索（维基百科）
│   ├── build_wiki_bm25_indexes.py
│   └── splitdata.py             # 文本切分
├── classifier/                  # 意图分类器
│   ├── collect_training_data.py # 训练数据收集（domain + wiki + 边界案例）
│   ├── train_classifier.py      # 训练 Embedding + Linear 分类头
│   ├── infer.py                 # 在线推理
│   └── data/                    # 训练数据输出
├── memory.py                    # 分层记忆架构（InMemory + Redis）
├── frontend/                    # Next.js 流式前端
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx         # 聊天页面
│   │   │   ├── layout.tsx       # 根布局
│   │   │   └── api/chat/
│   │   │       └── route.ts     # SSE 代理接口
│   │   └── components/
│   │       └── Chat.tsx         # useChat 聊天组件
│   └── package.json
├── etl/                         # 数据处理
│   ├── Wiki/
│   └── convert_flashrag_to_parquet.py
├── data/                        # BM25 预构建索引 + Parquet
│   ├── bm25_indexes/            # science/history/.../all_bm25.pkl
│   └── processed/
├── local_models/                # 本地模型（不提交 Git）
│   ├── bge-small-zh-v1.5/
│   └── bge-reranker-large/
├── scripts/                     # 检索效果评估
│   ├── evaluate_all_retrievers.py
│   └── evaluate_domainrag.py
├── chroma_db_rag/               # ChromaDB 向量库（不提交 Git）
├── checkpoints.db               # LangGraph SQLite 会话状态（自动生成）
├── evaluate_rag_baseline.py     # RAGAS 基线评估（无查询重写）
├── evaluate_reask_rag.py        # RAGAS 查询重写评估
├── test_queries.jsonl           # 31 条混合评测集（16 domain + 15 wiki）
├── rag_baseline_results.json    # 基线评估结果
├── rag_eval_results.json        # 重写评估结果
├── api.py                       # FastAPI 后端（SSE / sync 双端点）
├── ui.py                        # Streamlit 备用前端
├── requirements.txt             # Python 依赖
├── Dockerfile                   # 后端多阶段构建
├── docker-compose.yml           # 服务编排（backend + frontend + redis）
└── .env                         # 环境变量
```

---

## 🧠 核心工作流（LangGraph）

```mermaid
graph TD
    A[用户输入] --> B[router_node]
    B --> C{router_decision}
    C -->|分类器≥0.7| D[快速路由]
    C -->|分类器<0.7| E[LLM 语义兜底]
    D --> F[rewrite_node]
    E --> F
    F --> G[查询重写: 1-3 个变体]
    G --> H[retrieve_node]
    H --> I[每个变体: Vector + BM25 + RRF + Rerank]
    I --> J[多查询 RRF 融合 → Top-5]
    J --> K[generate_node]
    K --> L[DeepSeek 生成答案]
    L --> M[返回用户]
```

### 节点详解

| 节点 | 功能 | 输入 | 输出 |
|------|------|------|------|
| **router_node** | 双路径意图识别 | 用户查询 | `domain` / `wiki` |
| **rewrite_node** | 查询重写（LLM 扩展变体） | 原始查询 | 原始 + 1-3 个变体 |
| **retrieve_node** | 混合检索 + 多查询 RRF 融合 | 查询列表 | Top-5 文档片段 |
| **generate_node** | 基于文档生成答案 | 上下文 + 查询 | 最终答案 |

> **为什么不用 ReAct？** 固定流水线只需一次分类 + 一次生成，token 消耗更低，响应更快，且逐节点可追踪排查。

---

## ⚙️ 快速开始

### 1. 环境准备

- Python 3.10+
- 下载本地模型（BGE）到 `local_models/` 目录
- 构建向量库：
  ```bash
  python knowledge_base/build_vectorstore.py       # domainrag
  python knowledge_base/build_wiki_vectorstore.py  # 维基百科
  ```
- 构建 BM25 索引：
  ```bash
  python knowledge_base/build_wiki_bm25_indexes.py
  ```

### 2. 训练分类器（可选）

```bash
# 收集训练数据（domain 485 条 + wiki 300 条 + 边界案例 30+ 条）
python classifier/collect_training_data.py --wiki_max 300

# 训练 Embedding + Linear 分类头
python classifier/train_classifier.py
```

训练后的模型保存为 `classifier/model.pt`，服务启动时自动加载。

### 3. 本地运行

```bash
# 启动后端
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# 新终端启动 Streamlit 前端（备用）
streamlit run ui.py

# 或启动 Next.js 前端
cd frontend && npm run dev
```

- Streamlit 前端：`http://localhost:8501`
- Next.js 前端：`http://localhost:3000`

### 4. 离线测试 Agent

```bash
python agent/run_agent.py
```

自动测试 4 条混合问题（domain + wiki），验证路由、检索、生成全链路：

```
用户: Horse Mesa Dam 是什么类型的坝?            → 路由至 wiki
用户: 数字经济专硕的人才培养有哪些要求？           → 路由至 domain
```

### 5. Docker 部署

```bash
docker compose build
docker compose up -d
```

Docker Compose 编排三个服务：

| 服务 | 端口 | 说明 |
|------|------|------|
| backend | 8000 | FastAPI 后端（uvicorn） |
| frontend | 8501 | Streamlit 前端 |
| redis | 6379 | 会话记忆存储（可选） |

### 6. 运行 RAGAS 评估

```bash
# 基线评估（关闭查询重写）
python evaluate_rag_baseline.py --test_file test_queries.jsonl --output rag_baseline_results.json

# 查询重写评估
python evaluate_reask_rag.py --test_file test_queries.jsonl --output rag_eval_results.json
```

---

## 🌐 API 端点文档

后端 FastAPI 提供以下接口：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/chat` | POST | 同步问答（LangGraph invoke，一次性返回） |
| `/chat/stream` | POST | 流式问答（SSE，供前端打字机效果） |
| `/health` | GET | 健康检查 |

### `/chat/stream` SSE 事件格式

```text
data: {"type":"status","phase":"router","data":"domain"}
data: {"type":"status","phase":"rewrite","data":["变体1","变体2"]}
data: {"type":"context","documents":"【片段1】\n..."}
data: {"type":"text","content":"答"}
data: {"type":"text","content":"案"}
data: {"type":"done"}
```

Next.js API Route 代理仅透传 `type: "text"` 事件给 `useChat`，其余事件用于前端状态展示。



## 📝 环境变量（`.env`）

```ini
DEEPSEEK_API_KEY=your_deepseek_api_key
RAG_BACKEND=wiki                # 可选 domainrag 或 wiki
MEMORY_BACKEND=memory           # 可选 memory（默认）或 redis
REDIS_URL=redis://localhost:6379/0  # Redis 连接地址
MAX_HISTORY_TURNS=6             # 记忆保留轮数
RAG_CLASSIFIER_THRESHOLD=0.7    # 分类器置信度阈值
```




## 🙏 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph)
- [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG) (DomainRAG 数据集)
- [DeepSeek](https://www.deepseek.com/) (LLM API)
- [Vercel AI SDK](https://sdk.vercel.ai/docs) (前端聊天 SDK)
- [BGE Models](https://github.com/FlagOpen/FlagEmbedding) by BAAI

## 📄 许可证

MIT License

# 多领域 RAG 智能问答系统

基于 LangGraph 的混合检索问答系统，支持数字经济/专硕领域与维基百科通用知识的自动路由，通过 BM25 + 向量检索 + Rerank 显著提升检索精度。

---

## 项目简介

本项目实现了一个**双知识库智能问答助手**，能够根据用户问题自动判断应该从**数字经济/专业学位教育领域**（domainrag）还是**维基百科通用知识**（wiki）中检索信息。系统采用 **混合检索（Hybrid Search）** 与 **重排序（Rerank）** 技术，在 DomainRAG 测试集上取得了 **MRR 0.695**（相对纯向量检索提升 40%）的优异效果。

---

## 🚀 核心特性

- **双知识库自动路由**：通过 LLM 判断用户意图，自动切换至领域库或百科库。
- **混合检索架构**：
  - 向量检索（ChromaDB + `bge-small-zh-v1.5`）
  - BM25 关键词检索（`rank_bm25` + 中文/英文分词）
  - RRF（倒数排名融合）融合双路结果
- **重排序精排**：`bge-reranker-large` 交叉编码器对候选文档二次排序，大幅提升首位命中率。
- **LangGraph 状态管理**：基于图的工作流（路由 → 检索 → 生成），支持 SQLite 持久化多轮对话记忆。
- **离线部署**：所有模型本地加载，无需联网调用外部 API（除 DeepSeek LLM 外）。
- **前后端分离**：FastAPI 后端 + Streamlit 前端，支持 Docker Compose 一键部署。

---

## 🧪 评估结果（DomainRAG 测试集）

| 方法                  | Hit@1   | Hit@5   | MRR    | MRR 提升（相对 Vector） |
|----------------------|---------|---------|--------|-------------------------|
| Vector Only          | 0.4247  | 0.6124  | 0.4954 | –                       |
| BM25 Only            | 0.4763  | 0.5732  | 0.5092 | +2.78%                  |
| Hybrid (RRF)         | 0.4825  | 0.6825  | 0.5592 | +12.89%                 |
| Hybrid + Rerank      | **0.6598** | **0.7443** | **0.6947** | **+40.23%** |

---

## 🛠️ 技术栈

| 组件               | 技术选型                          |
|------------------|-------------------------------|
| 问答流程编排        | LangGraph + StateGraph        |
| 向量数据库         | ChromaDB (PersistentClient)   |
| Embedding 模型    | BAAI/bge-small-zh-v1.5 (本地)   |
| Rerank 模型       | BAAI/bge-reranker-large (本地)  |
| 关键词检索         | rank_bm25 + jieba（中文）/ 空格（英文） |
| LLM 生成          | DeepSeek Chat API             |
| 后端框架           | FastAPI                       |
| 前端界面           | Streamlit                     |
| 容器化             | Docker + Docker Compose       |

---

## 📂 项目结构

```
RAG_project/
├── agent/                   # LangGraph Agent 核心
│   ├── agent_core.py        # 图定义（router → retrieve → generate）
│   └── tools.py             # 知识库工具（备用）
├── knowledge_base/          # 检索器实现
│   ├── hybrid_retriever.py           # 基础混合检索（domainrag）
│   └── wiki_hybrid_retriever.py      # 领域感知检索（维基百科）
│   ├── build_wiki_bm25_indexes.py    # 维基百科索引
│   └── splitdata.py                  # 文本切分
|   ├── build_vectorstore.py          # domainrag向量
│   └── build_wiki_vectorstore.py     # 维基百科向量
├── etl/                              # 数据处理
│   ├── Wiki/                         # 维基百科
│   └── convert_flashrag_to_parquet.py      # domainrag
├── data/                    # BM25 预构建索引
│   └── bm25_indexes/        # science/history/.../all_bm25.pkl
|   └── processed/           # *parquet
|   └── raw
├── local_models/            # 本地模型（不提交 Git）
│   ├── bge-small-zh-v1.5/
│   └── bge-reranker-large/
├── scripts/                 # 评价混合检索效果
│   ├── evaluate_all_retrievers.py
│   └── evaluate_domainrag.py
├── chroma_db_rag/           # ChromaDB 向量库（不提交 Git）
├── api.py                   # FastAPI 后端
├── ui.py                    # Streamlit 前端
├── requirements.txt         # Python 依赖
├── Dockerfile               # 多阶段构建
├── docker-compose.yml       # 服务编排
└── .env                     # 环境变量（DEEPSEEK_API_KEY）
```

---

## ⚙️ 快速开始

### 1. 环境准备

- Python 3.10+
- 下载本地模型（BGE）到 `local_models/` 目录
- 构建向量库（若需重新构建）：
  ```bash
  python knowledge_base/build_vectorstore.py      # domainrag
  python knowledge_base/build_wiki_vectorstore.py # 维基百科（30万条）
  ```
- 构建 BM25 索引（维基百科）：
  ```bash
  python knowledge_base/build_domain_bm25_indexes.py
  ```

### 2. 本地运行

```bash
# 启动后端
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# 新终端启动前端
streamlit run ui.py
```

访问 `http://localhost:8501` 开始问答。

### 3. Docker 部署

```bash
docker-compose build --no-cache
docker-compose up -d
```

- 后端：`http://localhost:8000`
- 前端：`http://localhost:8501`

---

## 🧠 核心工作流（LangGraph）

```mermaid
graph TD
    A[用户输入] --> B[router_node]
    B -->|分类| C{router_decision}
    C -->|domain| D[HybridRetriever]
    C -->|wiki| E[DomainAwareHybridRetriever]
    D --> F[generate_node]
    E --> F
    F --> G[返回答案]
```

- **router_node**：使用 LLM（DeepSeek）判断问题属于 domain 还是 wiki。
- **retrieve_node**：调用对应的检索器，执行混合检索（向量 + BM25 + RRF + 可选 Rerank），返回 Top-3 文档片段。
- **generate_node**：基于检索到的文档生成最终答案（严格遵循文档，禁止幻觉）。

---

## 📊 关键优化点

| 问题 | 解决方案 |
|------|----------|
| 两种检索器重复加载 Embedding 模型 | 在 `agent_core.py` 共享模型实例，传递 `embedding_model` 参数 |
| LangGraph 状态缓存旧系统提示 | 使用 `get_fresh_checkpointer` 强制重置 + 动态 `thread_id` |
| Docker 构建上下文过大 | `.dockerignore` 排除 `local_models/`、`chroma_db_rag/` |
| 依赖版本冲突 | 移除精确版本号，使用国内镜像源（阿里云） |
| BM25 内存占用过高 | 预构建领域索引（`*.pkl`），按需加载 |

---

## 📝 环境变量（`.env`）

```ini
DEEPSEEK_API_KEY=your_deepseek_api_key
RAG_BACKEND=wiki   # 可选 domainrag 或 wiki
```

---

## 📄 许可证

MIT License

---

## 🙏 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph)
- [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG) (DomainRAG 数据集)
- [DeepSeek](https://www.deepseek.com/) (LLM API)



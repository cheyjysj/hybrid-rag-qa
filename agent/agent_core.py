# agent/agent_core.py
import os

# 强制离线（避免模型加载时联网）
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
import sqlite3
import atexit
import logging
from typing import Tuple, List, Dict, Any
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_openai import ChatOpenAI

# 导入两个检索器
from knowledge_base.hybrid_retriever import HybridRetriever
from knowledge_base.wiki_hybrid_retriever import DomainAwareHybridRetriever

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

load_dotenv()

logger = logging.getLogger(__name__)


# ================= 定义 State =================
class AgentState(Dict[str, Any]):
    """LangGraph 状态结构"""
    messages: List[Any]  # 对话历史
    router_decision: str  # 路由结果: "domain" 或 "wiki"
    retrieved_docs: str  # 检索到的文档内容（格式化后的字符串）


# ================= 强制重置 Checkpointer =================
def get_fresh_checkpointer(checkpoints_db_path: str) -> SqliteSaver:
    # 不再删除旧文件，仅建立连接
    conn = sqlite3.connect(checkpoints_db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    saver = SqliteSaver(conn=conn)
    # 注意：新版本 LangGraph 不需要 create_tables()
    atexit.register(conn.close)
    return saver


# ================= 路由节点 =================
def router_node(state: AgentState, model: ChatOpenAI) -> AgentState:
    """分析用户问题，决定使用哪个知识库"""
    last_message = state["messages"][-1]
    query = last_message.content

    # 使用轻量级 prompt 让 LLM 分类
    classification_prompt = f"""你是一个路由分类器。判断用户问题属于以下哪一类：
**domain 知识库**（中国人民大学招生网站内容）包含以下方面的专门信息：
- 数字经济专业学位：设立背景、培养目标、课程体系。
- 数字经济专业学位研究生教育
- 数字经济教指委（成立大会、委员、工作会议、领导讲话）
- 数字经济专硕的人才培养、课程、教材、教学大纲、学位基本要求、产教融合
- 相关政策文件（国务院、教育部、人社部联合通知）
- 具体人物（林尚立、任友群、江小涓等）
- 具体事件（2023年12月16日成立大会）
- 关键词：数字经济、专硕、教指委、培养方案、学位、教材、产教融合、学科建设

**wiki 知识库**（维基百科）包含通用知识：
- 历史、地理、科学、艺术、体育、人物传记（非上述特定人物）、技术、经济（非专硕）等

规则：
- 如果问题涉及任何人名（林尚立、任友群等）、事件（成立大会）、专硕培养 → "domain"

用户问题: {query}
分类结果:"""

    response = model.invoke([HumanMessage(content=classification_prompt)])
    decision = response.content.strip().lower()
    if decision not in ["domain", "wiki"]:
        decision = "wiki"  # 默认使用 wiki
    state["router_decision"] = decision
    print(f"[路由决策] 使用知识库: {decision}")
    return state


# ================= 检索节点 =================
def retrieve_node(state: AgentState, retrievers: Dict[str, Any]) -> AgentState:
    """根据路由决策，调用对应的检索器"""
    decision = state["router_decision"]
    retriever = retrievers[decision]
    query = state["messages"][-1].content

    # 执行混合检索（返回 Top-3 文档）
    try:
        results = retriever.hybrid_search(query, top_k=3)
        if not results:
            doc_text = "未找到相关信息。"
        else:
            formatted = []
            for i, (doc_id, text, meta, score) in enumerate(results, 1):
                formatted.append(f"【片段{i}】\n{text}")
            doc_text = "\n\n".join(formatted)
    except Exception as e:
        doc_text = f"检索失败：{str(e)}"

    state["retrieved_docs"] = doc_text
    return state


# ================= 生成节点 =================
def generate_node(state: AgentState, model: ChatOpenAI) -> AgentState:
    """根据检索到的文档生成最终答案"""
    query = state["messages"][-1].content
    context = state["retrieved_docs"]

    prompt = f"""你是一个知识丰富的助手。根据以下检索到的文档内容回答用户的问题。
    **严格规则**：
    - 只基于文档内容回答，不要编造任何信息，只基于文档内容回答，不要编造任何信息，也不要补充文档外的常识。
    - 如果文档中没有明确给出答案（例如年份、具体数据），请明确说“文档中未提供”，不要额外解释。
    - 可以在回答末尾补充常识，但要明确区分。
  

    【检索到的文档】
    {context}

    【用户问题】
    {query}
    """

    response = model.invoke([HumanMessage(content=prompt)])
    answer = response.content
    state["messages"].append(AIMessage(content=answer))
    return state


# ================= 构建 LangGraph 图 =================
def create_agent_instance() -> Tuple[StateGraph, sqlite3.Connection]:
    base_dir = os.path.dirname(os.path.dirname(__file__))
    CHROMA_PERSIST_DIR = os.path.join(base_dir, "chroma_db_rag")
    BM25_INDEX_DIR = os.path.join(base_dir, "data", "bm25_indexes")
    MODEL_NAME = os.path.join(base_dir, "local_models", "bge-small-zh-v1.5")  # 添加这一行
    # ****************************************************************
    # 核心优化：在最外层统一加载一次 Embedding 模型
    # 这样两个检索器会共享同一份内存中的模型权重
    # ****************************************************************
    print("正在加载共享 Embedding 模型 (bge-small-zh-v1.5) ...")
    shared_embedding_model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    print("共享模型加载完成，准备初始化检索器...")

    # 2. 配置 LLM
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    if not DEEPSEEK_API_KEY:
        raise ValueError("请设置环境变量 DEEPSEEK_API_KEY")
    model = ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=DEEPSEEK_API_KEY,
        temperature=0.5,
        max_tokens=1024,
    )

    # 3. 创建图
    workflow = StateGraph(AgentState)

    retrievers = {
        "domain": HybridRetriever(
            chroma_persist_dir=CHROMA_PERSIST_DIR,
            collection_name="knowledge_rag_collection",
            use_rerank=True,
            embedding_model=shared_embedding_model
        ),
        "wiki": DomainAwareHybridRetriever(
            chroma_persist_dir=CHROMA_PERSIST_DIR,
            collection_name="wiki_collection",
            bm25_index_dir=BM25_INDEX_DIR,
            use_rerank=True,
            embedding_model=shared_embedding_model
        )
    }
    # 添加节点（使用 lambda 闭包传递 model 和 retrievers）
    workflow.add_node("router", lambda s: router_node(s, model))
    workflow.add_node("retrieve", lambda s: retrieve_node(s, retrievers))
    workflow.add_node("generate", lambda s: generate_node(s, model))

    # 设置边
    workflow.set_entry_point("router")
    workflow.add_edge("router", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)


    # 4. 编译图（带检查点）
    db_path = os.path.join(base_dir, "checkpoints.db")
    checkpointer = get_fresh_checkpointer(db_path)
    app = workflow.compile(checkpointer=checkpointer)

    # 返回 app 和 connection（用于关闭）
    return app, checkpointer.conn
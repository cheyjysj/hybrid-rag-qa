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
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_openai import ChatOpenAI

# 导入两个检索器
from knowledge_base.hybrid_retriever import HybridRetriever
from knowledge_base.wiki_hybrid_retriever import DomainAwareHybridRetriever

# 导入轻量级分类器
from classifier.classifier_model import QueryClassifier, MONITOR, CLASSIFIER_GLOBAL_THRESHOLD

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

load_dotenv()

logger = logging.getLogger(__name__)

# ================= 定义 State =================
class AgentState(Dict[str, Any]):
    """LangGraph 状态结构"""
    messages: List[Any]  # 对话历史
    router_decision: str  # 路由结果: "domain" 或 "wiki"
    rewritten_queries: List[str]  # 查询重写后的多查询列表
    retrieved_docs: str  # 检索到的文档内容（格式化后的字符串）


# ================= 可切换的 Checkpointer =================
def get_fresh_checkpointer(checkpoints_db_path: str = None):
    """
    根据环境变量 MEMORY_BACKEND 创建 checkpointer。
    - "redis" → RedisCheckpointerSaver（持久化 + TTL，多容器共享）
    - 其他 → MemorySaver（纯内存，兜底）
    """
    from memory import create_checkpointer
    return create_checkpointer()


# ================= 路由节点（双路径） =================
def llm_router_fallback(state: AgentState, model: ChatOpenAI) -> AgentState:
    """LLM 路由兜底（保留原有的提示词分类逻辑）"""
    query = state["messages"][-1].content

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
        decision = "wiki"
    print(f"[LLM 兜底] 路由决策: {decision}")
    state["router_decision"] = decision
    return state


def router_node(state: AgentState, classifier: QueryClassifier, llm_model: ChatOpenAI) -> AgentState:
    """
    路由节点 - 双路径策略：
    1. 轻量分类器高置信度 -> 直接路由（<10ms）
    2. 低置信度 -> fallback 到 LLM 路由（兜底）
    """
    query = state["messages"][-1].content

    # 路径 A: 轻量分类器（快速路径）
    decision, confidence = classifier.predict_with_confidence(query)

    if confidence >= classifier.confidence_threshold:
        print(f"[分类器快速路由] {decision} (置信度: {confidence:.4f})")
        state["router_decision"] = decision
        return state

    # 路径 B: LLM 兜底
    print(f"[分类器] 置信度 {confidence:.4f} < {classifier.confidence_threshold}，降级到 LLM")
    return llm_router_fallback(state, llm_model)


# ================= 查询重写 =================
QUERY_REWRITE_PROMPT = """你是一个专业的查询扩展助手。用户的问题即将在知识库中检索相关文档。

请根据用户的原始问题，生成 1-3 个**不同角度、更明确**的搜索查询，以提升检索召回率。

要求：
1. 保持原问题核心意图不变
2. 从不同角度改写：增加领域关键词、补充同义词、拆解复杂问题为子问题
3. 如果原问题已经非常明确具体，只输出原问题本身即可
4. 如果原问题模糊或过于简短，生成 2-3 个更具体的变体
5. 每个查询独立成行，不要编号

直接输出查询，每行一个，不要额外说明或解释。"""


def rewrite_query(query: str, model: ChatOpenAI) -> List[str]:
    """用 LLM 将用户查询扩展为 1-3 个更明确的搜索查询"""
    messages = [
        SystemMessage(content=QUERY_REWRITE_PROMPT),
        HumanMessage(content=query),
    ]
    response = model.invoke(messages)
    rewritten = [
        line.strip() for line in response.content.strip().split('\n')
        if line.strip()
    ]
    # 去重（保留顺序）
    rewritten = list(dict.fromkeys(rewritten))[:3]
    print(f"  [查询重写] 原始查询: {query}")
    print(f"  [查询重写] 生成 {len(rewritten)} 个变体:")
    for i, q in enumerate(rewritten, 1):
        print(f"    {i}. {q}")
    return rewritten


def rewrite_node(state: AgentState, model: ChatOpenAI) -> AgentState:
    """用 LLM 生成 1-3 个更明确的搜索查询，存储到 state 中供后续检索使用。"""
    query = state["messages"][-1].content
    rewritten = rewrite_query(query, model)
    state["rewritten_queries"] = rewritten
    return state


# ================= 检索节点 =================
def multi_query_retrieve(retriever, queries: List[str], top_k: int = 5,
                         vec_top_k: int = 8, bm25_top_k: int = 8) -> List[Tuple[str, str, Dict, float]]:
    """
    对多个查询分别执行混合检索，RRF 融合后返回最终结果。
    :param queries: 查询列表（原始查询 + 重写查询）
    """
    all_results_list = []
    for q in queries:
        results = retriever.hybrid_search(q, top_k=top_k,
                                          vec_top_k=vec_top_k,
                                          bm25_top_k=bm25_top_k)
        all_results_list.append(results)

    # RRF 融合
    K = 60
    rrf_scores: Dict[str, float] = {}
    doc_info: Dict[str, Tuple[str, Dict]] = {}

    for query_results in all_results_list:
        for rank, (doc_id, text, meta, _) in enumerate(query_results, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (K + rank)
            if doc_id not in doc_info:
                doc_info[doc_id] = (text, meta)

    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    final = []
    for doc_id, rrf_score in sorted_docs[:top_k]:
        text, meta = doc_info[doc_id]
        final.append((doc_id, text, meta, rrf_score))

    return final


def retrieve_node(state: AgentState, retrievers: Dict[str, Any]) -> AgentState:
    """
    根据路由决策，对原始查询及重写后的多个查询并行检索，RRF 融合结果。
    """
    decision = state["router_decision"]
    retriever = retrievers[decision]

    original_query = state["messages"][-1].content
    rewritten = state.get("rewritten_queries", [])
    all_queries = [original_query] + rewritten

    try:
        final_results = multi_query_retrieve(retriever, all_queries, top_k=5)

        if not final_results:
            doc_text = "未找到相关信息。"
        else:
            formatted = []
            for i, (doc_id, text, meta, score) in enumerate(final_results, 1):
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
    """创建 RAG Agent 实例。"""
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

    # 2. 尝试加载轻量级分类器（复用已加载的 embedding 模型）
    HEAD_PATH = os.path.join(base_dir, "classifier", "checkpoints", "classifier_head.pt")
    META_PATH = os.path.join(base_dir, "classifier", "meta.json")

    classifier = None
    if os.path.exists(HEAD_PATH) and os.path.exists(META_PATH):
        print("正在加载轻量级分类器...")
        classifier = QueryClassifier(
            encoder=shared_embedding_model,
            head_path=HEAD_PATH,
            meta_path=META_PATH,
        )
        print(f"轻量分类器加载完成（阈值: {classifier.confidence_threshold}）")
        print("  [提示] 可通过环境变量 RAG_CLASSIFIER_THRESHOLD 调整阈值")
    else:
        print("[提示] 未找到分类器模型，将仅使用 LLM 路由")
        print(f"  - 期望 {HEAD_PATH}")
        print(f"  - 请先运行: python classifier/collect_training_data.py")
        print(f"  - 然后运行: python classifier/train_classifier.py")

    # 3. 配置 LLM
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    if not DEEPSEEK_API_KEY:
        raise ValueError("请设置环境变量 DEEPSEEK_API_KEY")
    model = ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=DEEPSEEK_API_KEY,
        temperature=0.5,
        max_tokens=1024,
        timeout=120,
        max_retries=5,
    )

    # 4. 创建图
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

    # 添加节点：根据是否有分类器选择路由策略
    if classifier is not None:
        workflow.add_node("router", lambda s: router_node(s, classifier, model))
        print("[路由] 策略: 双路径（分类器 + LLM 兜底）")
    else:
        workflow.add_node("router", lambda s: llm_router_fallback(s, model))
        print("[路由] 策略: 纯 LLM（未找到分类器模型）")

    workflow.add_node("rewrite", lambda s: rewrite_node(s, model))
    workflow.add_node("retrieve", lambda s: retrieve_node(s, retrievers))
    workflow.add_node("generate", lambda s: generate_node(s, model))

    # 设置边
    workflow.set_entry_point("router")
    workflow.add_edge("router", "rewrite")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)


    # 4. 编译图（带检查点）
    db_path = os.path.join(base_dir, "checkpoints.db")
    checkpointer = get_fresh_checkpointer()
    app = workflow.compile(checkpointer=checkpointer)

    # 返回 app（MemorySaver 不需要关闭连接）
    return app

# ================= 共享组件加载（用于流式端点） =================

_rag_components_cache: dict = None

def load_rag_components() -> dict:
    """
    加载所有共享 RAG 组件（单例懒加载）。
    与 create_agent_instance() 使用完全相同的初始化逻辑。
    返回: {
        "classifier": QueryClassifier | None,
        "model": ChatOpenAI,
        "retrievers": dict,
        "shared_embedding_model": SentenceTransformer,
    }
    """
    global _rag_components_cache
    if _rag_components_cache is not None:
        return _rag_components_cache

    base_dir = os.path.dirname(os.path.dirname(__file__))
    CHROMA_PERSIST_DIR = os.path.join(base_dir, "chroma_db_rag")
    BM25_INDEX_DIR = os.path.join(base_dir, "data", "bm25_indexes")
    MODEL_NAME = os.path.join(base_dir, "local_models", "bge-small-zh-v1.5")
    HEAD_PATH = os.path.join(base_dir, "classifier", "checkpoints", "classifier_head.pt")
    META_PATH = os.path.join(base_dir, "classifier", "meta.json")

    # 1. 共享 Embedding 模型
    print("[load_rag_components] 加载共享 Embedding 模型 ...")
    shared_embedding_model = SentenceTransformer(MODEL_NAME, local_files_only=True)

    # 2. 轻量级分类器
    classifier = None
    if os.path.exists(HEAD_PATH) and os.path.exists(META_PATH):
        print("[load_rag_components] 加载轻量级分类器...")
        classifier = QueryClassifier(
            encoder=shared_embedding_model,
            head_path=HEAD_PATH,
            meta_path=META_PATH,
        )

    # 3. LLM
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    if not DEEPSEEK_API_KEY:
        raise ValueError("请设置环境变量 DEEPSEEK_API_KEY")
    model = ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=DEEPSEEK_API_KEY,
        temperature=0.5,
        max_tokens=1024,
        timeout=120,
        max_retries=5,
        # streaming=True 由 astream() 自动处理
    )

    # 4. 检索器
    retrievers = {
        "domain": HybridRetriever(
            chroma_persist_dir=CHROMA_PERSIST_DIR,
            collection_name="knowledge_rag_collection",
            use_rerank=True,
            embedding_model=shared_embedding_model,
        ),
        "wiki": DomainAwareHybridRetriever(
            chroma_persist_dir=CHROMA_PERSIST_DIR,
            collection_name="wiki_collection",
            bm25_index_dir=BM25_INDEX_DIR,
            use_rerank=True,
            embedding_model=shared_embedding_model,
        ),
    }

    _rag_components_cache = {
        "classifier": classifier,
        "model": model,
        "retrievers": retrievers,
        "shared_embedding_model": shared_embedding_model,
    }
    print("[load_rag_components] 组件加载完成")
    return _rag_components_cache

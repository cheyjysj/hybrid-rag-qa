"""
evaluate_rag_baseline.py - 混合检索 RAG 端到端基线评估

评估标准的混合检索 RAG 流水线（无查询重写）的 3 个指标：
  - Faithfulness: 答案是否忠实于检索到的文档
  - Answer Correctness: 答案与 ground truth 的事实一致性与语义正确性
  - Context Relevance: 检索到的上下文与问题的相关程度

使用方式：
  1. 准备测试数据集 test_queries.jsonl，每行格式：
     {"query": "...", "ground_truth": "..."}
  2. pip install ragas langchain-community
  3. python evaluate_rag_baseline.py
     python evaluate_rag_baseline.py --test_file my_queries.jsonl --output results.json
"""

import os
import sys
import json
import argparse
import logging
from typing import List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ── 全局路径 ──────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db_rag")
BM25_INDEX_DIR = os.path.join(PROJECT_ROOT, "data", "bm25_indexes")
MODEL_NAME = os.path.join(PROJECT_ROOT, "local_models", "bge-small-zh-v1.5")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")


def parse_args():
    parser = argparse.ArgumentParser(description="混合检索 RAG 端到端基线评估（无查询重写）")
    parser.add_argument("--test_file", type=str, default="test_queries.jsonl",
                        help="测试数据集 JSONL 文件路径")
    parser.add_argument("--output", type=str, default="rag_baseline_results.json",
                        help="评估结果输出 JSON 文件路径")
    parser.add_argument("--max_queries", type=int, default=None,
                        help="最多评估的查询数（用于快速调试）")
    return parser.parse_args()


def load_test_queries(test_file: str, max_queries: int = None) -> List[Dict[str, str]]:
    """加载测试数据集"""
    queries = []
    if not os.path.exists(test_file):
        logger.warning(f"未找到 {test_file}，使用内置测试问题")
        builtin = [
            {"query": "它成立于哪一年", "ground_truth": "1939年"},
            {"query": "汉语言专业在培育学生方面的侧重点是什么",
             "ground_truth": "侧重培养能胜任语言研究、语言文化、语言教学等工作的专门人才"},
            {"query": "汉语言文学专业\"古文字学方向\"获得了教育部什么优惠吗",
             "ground_truth": "教育部首批\"强基计划\""},
            {"query": "学院承办世界汉学大会始于哪一年", "ground_truth": "2007年"},
            {"query": "本科生就业情况如何",
             "ground_truth": "就业率非常高，在国内著名高校中处于领先地位"},
        ]
        for q in builtin:
            queries.append(q)
            if max_queries and len(queries) >= max_queries:
                break
        return queries

    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
                if max_queries and len(queries) >= max_queries:
                    break
    logger.info(f"加载了 {len(queries)} 条测试查询")
    return queries


def init_retrievers():
    """全局只初始化一次检索器"""
    from sentence_transformers import SentenceTransformer
    from knowledge_base.hybrid_retriever import HybridRetriever
    from knowledge_base.wiki_hybrid_retriever import DomainAwareHybridRetriever

    logger.info("正在初始化检索器（全局仅一次）...")
    shared_embedding_model = SentenceTransformer(MODEL_NAME, local_files_only=True)

    domain_retriever = HybridRetriever(
        chroma_persist_dir=CHROMA_PERSIST_DIR,
        collection_name="knowledge_rag_collection",
        use_rerank=True,
        embedding_model=shared_embedding_model,
    )
    wiki_retriever = DomainAwareHybridRetriever(
        chroma_persist_dir=CHROMA_PERSIST_DIR,
        collection_name="wiki_collection",
        bm25_index_dir=BM25_INDEX_DIR,
        use_rerank=True,
        embedding_model=shared_embedding_model,
    )
    logger.info("检索器初始化完成！")
    return domain_retriever, wiki_retriever


def init_llm():
    """全局只初始化一次 LLM"""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=DEEPSEEK_API_KEY,
        temperature=0.5,
        max_tokens=1024,
        timeout=60,
    )


def run_agent_pipeline(query: str, llm_model, domain_retriever, wiki_retriever) -> Dict[str, Any]:
    """
    运行单次 RAG 流程（标准混合检索 → 生成，无查询重写）。
    """
    from langchain_core.messages import HumanMessage

    # 用 domain 检索器尝试
    domain_results = domain_retriever.hybrid_search(query, top_k=3)

    if domain_results:
        retrieved_docs = domain_results
    else:
        # domain 无结果，改用 wiki 检索器
        retrieved_docs = wiki_retriever.hybrid_search(query, top_k=3)

    # 格式化上下文
    doc_texts = []
    for doc_id, text, meta, score in retrieved_docs:
        doc_texts.append(text)
    context_str = "\n\n".join(
        [f"【片段{i+1}】\n{text}" for i, text in enumerate(doc_texts)]
    )

    # 生成答案
    prompt = f"""你是一个知识丰富的助手。根据以下检索到的文档内容回答用户的问题。
**严格规则**：
- 只基于文档内容回答，不要编造任何信息，也不要补充文档外的常识。
- 如果文档中没有明确给出答案（例如年份、具体数据），请明确说"文档中未提供"，不要额外解释。

【检索到的文档】
{context_str}

【用户问题】
{query}
"""
    try:
        response = llm_model.invoke([HumanMessage(content=prompt)])
        answer = response.content
    except Exception as e:
        logger.error(f"  LLM 调用失败: {e}")
        answer = "[生成答案失败]"

    return {
        "question": query,
        "answer": answer,
        "contexts": doc_texts,
    }


def evaluate_with_ragas(results: List[Dict], ground_truths: List[str], output_path: str):
    """
    使用 RAGAS 计算评估指标：faithfulness, answer_correctness, context_relevancy。
    """
    try:
        from ragas.metrics import faithfulness, answer_correctness
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from datasets import Dataset

        # 尝试导入 context_relevancy（不同 RAGAS 版本名称可能不同）
        try:
            from ragas.metrics import context_relevancy as context_relevance_metric
            CONTEXT_METRIC_NAME = "context_relevancy"
        except ImportError:
            try:
                from ragas.metrics import context_precision as context_relevance_metric
                CONTEXT_METRIC_NAME = "context_precision"
                logger.info("  context_relevancy 不可用，回退到 context_precision")
            except ImportError:
                context_relevance_metric = None
                CONTEXT_METRIC_NAME = None
                logger.warning("  未找到 context_relevancy 或 context_precision")

        RAGAS_AVAILABLE = True
        logger.info("RAGAS 库可用")
    except ImportError as e:
        RAGAS_AVAILABLE = False
        logger.warning(f"RAGAS 导入失败: {e}")
        logger.warning("使用简化版评估（基于关键词和长度统计）")

    if RAGAS_AVAILABLE:
        # ── 配置 RAGAS 的 LLM 和 Embedding 模型 ──
        from langchain_openai import ChatOpenAI
        from langchain_community.embeddings import HuggingFaceEmbeddings

        deepseek_llm = LangchainLLMWrapper(ChatOpenAI(
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key=DEEPSEEK_API_KEY,
            temperature=0,
            timeout=60,
        ))

        local_embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(model_name=MODEL_NAME)
        )

        # 构建指标列表
        metrics = [faithfulness, answer_correctness]
        metric_keys = ["faithfulness", "answer_correctness"]
        if context_relevance_metric is not None:
            metrics.append(context_relevance_metric)
            metric_keys.append(CONTEXT_METRIC_NAME)

        # ── 构建数据集 ──
        data = {
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [r["contexts"] for r in results],
            "ground_truth": ground_truths,
        }
        dataset = Dataset.from_dict(data)
        scores = evaluate(
            dataset,
            metrics=metrics,
            llm=deepseek_llm,
            embeddings=local_embeddings,
        )
        logger.info(f"  评估结果: {scores}")

        # 计算各指标均值
        def safe_avg(values):
            cleaned = [v for v in values
                       if not (isinstance(v, float) and (v != v))]
            return sum(cleaned) / len(cleaned) if cleaned else 0.0

        scores_avg = {k: safe_avg(scores[k]) for k in metric_keys}
        result = {"metrics": scores_avg}
    else:
        # ── 简化评估（RAGAS 不可用时） ──
        def simplified_score(results, ground_truths):
            total_correctness = 0.0
            total_relevance = 0.0
            for r, gt in zip(results, ground_truths):
                answer = r["answer"].lower()
                gt_keywords = set(gt.lower().split())
                if gt_keywords:
                    covered = sum(1 for kw in gt_keywords if kw in answer)
                    total_correctness += covered / len(gt_keywords)
                total_relevance += min(1.0, len(r["answer"]) / 200.0)
            n = len(results)
            return {
                "faithfulness": 0.0,
                "answer_correctness": total_correctness / n,
                "context_relevancy": total_relevance / n,
            }

        scores_avg = simplified_score(results, ground_truths)
        result = {
            "metrics": scores_avg,
            "note": "简化版评估（因 RAGAS 未安装），仅供参考",
        }

    # ── 详细结果 ──
    detailed = []
    for r, gt in zip(results, ground_truths):
        detailed.append({
            "question": r["question"],
            "ground_truth": gt,
            "answer": r["answer"],
            "contexts": r["contexts"],
        })
    result["detailed"] = detailed

    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"\n评估结果已保存至: {output_path}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("  混合检索 RAG 基线评估结论")
    print("=" * 60)
    for metric, score in result["metrics"].items():
        print(f"  {metric:>22}: {score:.4f}")

    return result


def main():
    args = parse_args()

    print("=" * 60)
    print("  混合检索 RAG 端到端基线评估（无查询重写）")
    print("=" * 60)

    # 1. 加载测试数据
    queries = load_test_queries(args.test_file, args.max_queries)
    ground_truths = [q.get("ground_truth", "") for q in queries]

    # 2. 全局初始化
    llm_model = init_llm()
    domain_retriever, wiki_retriever = init_retrievers()

    # 3. 运行 RAG 流程
    print("\n--- 运行 RAG 流水线（标准混合检索） ---")
    results = []
    for i, q in enumerate(queries):
        print(f"  处理 [{i+1}/{len(queries)}]: {q['query'][:50]}...")
        result = run_agent_pipeline(
            q["query"],
            llm_model=llm_model,
            domain_retriever=domain_retriever,
            wiki_retriever=wiki_retriever,
        )
        results.append(result)

    # 4. 评估
    evaluate_with_ragas(results, ground_truths, args.output)


if __name__ == "__main__":
    main()

# evaluate_all_retrievers.py
import os
import json
import numpy as np
from typing import List, Dict, Any

# 导入你的混合检索器
from knowledge_base.hybrid_retriever import HybridRetriever

# 配置路径
TEST_JSONL = r"E:\RAG_project\FlashRAG_Dataset\domainrag\test.jsonl"
CHROMA_DIR = r"E:\RAG_project\chroma_db_rag"
COLLECTION_NAME = "knowledge_rag_collection"


def load_test_data(jsonl_path: str) -> List[Dict[str, Any]]:
    """加载 FlashRAG 格式的测试集"""
    test_data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            test_data.append({
                "id": item.get("id"),
                "question": item["question"],
                "ground_truth": item["golden_answers"]
            })
    print(f"加载了 {len(test_data)} 条测试样例")
    return test_data


def hit_at_k(retrieved_docs: List, ground_truths: List[str], k: int) -> bool:
    """前k个结果中是否有正确答案（子串匹配）"""
    top_texts = [doc[1] for doc in retrieved_docs[:k]]
    for gt in ground_truths:
        if any(gt.lower() in text.lower() for text in top_texts):
            return True
    return False


def mrr(retrieved_docs: List, ground_truths: List[str]) -> float:
    """第一个正确答案的倒数排名"""
    for rank, (_, doc_text, _, _) in enumerate(retrieved_docs, start=1):
        if any(gt.lower() in doc_text.lower() for gt in ground_truths):
            return 1.0 / rank
    return 0.0


def evaluate_vector(retriever: HybridRetriever, test_data: List[Dict]):
    """仅向量检索"""
    hits_1 = []
    hits_5 = []
    mrrs = []
    for item in test_data:
        question = item["question"]
        truths = item["ground_truth"]
        results = retriever.vector_search(question, top_k=5)  # 取前5
        hits_1.append(1.0 if hit_at_k(results, truths, 1) else 0.0)
        hits_5.append(1.0 if hit_at_k(results, truths, 5) else 0.0)
        mrrs.append(mrr(results, truths))
    return {"Hit@1": np.mean(hits_1), "Hit@5": np.mean(hits_5), "MRR": np.mean(mrrs)}


def evaluate_bm25(retriever: HybridRetriever, test_data: List[Dict]):
    """仅BM25检索"""
    hits_1 = []
    hits_5 = []
    mrrs = []
    for item in test_data:
        question = item["question"]
        truths = item["ground_truth"]
        results = retriever.bm25_search(question, top_k=5)
        hits_1.append(1.0 if hit_at_k(results, truths, 1) else 0.0)
        hits_5.append(1.0 if hit_at_k(results, truths, 5) else 0.0)
        mrrs.append(mrr(results, truths))
    return {"Hit@1": np.mean(hits_1), "Hit@5": np.mean(hits_5), "MRR": np.mean(mrrs)}


def evaluate_hybrid(retriever: HybridRetriever, test_data: List[Dict], use_rerank: bool):
    """混合检索（可选择是否使用Rerank）"""
    hits_1 = []
    hits_5 = []
    mrrs = []
    for item in test_data:
        question = item["question"]
        truths = item["ground_truth"]
        # 混合检索返回前5个结果
        results = retriever.hybrid_search(
            query=question,
            top_k=5,
            vec_top_k=10,
            bm25_top_k=10,
            use_rerank=use_rerank
        )
        hits_1.append(1.0 if hit_at_k(results, truths, 1) else 0.0)
        hits_5.append(1.0 if hit_at_k(results, truths, 5) else 0.0)
        mrrs.append(mrr(results, truths))
    name = "Hybrid+RRF" if not use_rerank else "Hybrid+Rerank"
    return {name: {"Hit@1": np.mean(hits_1), "Hit@5": np.mean(hits_5), "MRR": np.mean(mrrs)}}


if __name__ == "__main__":
    print("初始化检索器...")
    retriever = HybridRetriever(CHROMA_DIR, COLLECTION_NAME, use_rerank=True)

    test_data = load_test_data(TEST_JSONL)

    print("\n========== 开始评估 ==========")
    print("1. 仅向量检索...")
    metrics_vector = evaluate_vector(retriever, test_data)
    print("2. 仅BM25检索...")
    metrics_bm25 = evaluate_bm25(retriever, test_data)
    print("3. 混合检索 (RRF融合, 无Rerank)...")
    metrics_hybrid_rrf = evaluate_hybrid(retriever, test_data, use_rerank=False)
    print("4. 混合检索 + Rerank...")
    metrics_hybrid_rerank = evaluate_hybrid(retriever, test_data, use_rerank=True)

    # 汇总结果
    all_metrics = {
        "Vector Only": metrics_vector,
        "BM25 Only": metrics_bm25,
        "Hybrid (RRF)": metrics_hybrid_rrf["Hybrid+RRF"],
        "Hybrid + Rerank": metrics_hybrid_rerank["Hybrid+Rerank"]
    }

    print("\n" + "=" * 80)
    print("检索效果对比（基于 domainrag/test.jsonl）")
    print("=" * 80)
    print(f"{'方法':<20} {'Hit@1':<10} {'Hit@5':<10} {'MRR':<10}")
    print("-" * 50)
    for name, metrics in all_metrics.items():
        print(f"{name:<20} {metrics['Hit@1']:<10.4f} {metrics['Hit@5']:<10.4f} {metrics['MRR']:<10.4f}")
    print("=" * 80)

    # 可选：计算混合检索相对向量检索的提升百分比
    print("\n📈 提升分析（以 Vector Only 为基准）:")
    baseline = metrics_vector['MRR']
    for name, metrics in all_metrics.items():
        if name == "Vector Only":
            continue
        gain = (metrics['MRR'] - baseline) / baseline * 100
        print(f"  {name:18} MRR 提升: {gain:+.2f}%")
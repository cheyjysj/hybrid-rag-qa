# evaluate_domainrag.py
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
    """加载 FlashRAG 格式的测试集，每条包含 question 和 golden_answers"""
    test_data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            test_data.append({
                "id": item.get("id"),
                "question": item["question"],
                "ground_truth": item["golden_answers"]  # list of strings
            })
    print(f"加载了 {len(test_data)} 条测试样例")
    return test_data


def hit_at_k(retrieved_docs: List, ground_truths: List[str], k: int) -> bool:
    """
    检查前 k 个检索结果中是否包含任意一个正确答案（基于子串匹配）
    retrieved_docs: list of (doc_id, doc_text, metadata, score)
    """
    top_texts = [doc[1] for doc in retrieved_docs[:k]]
    for gt in ground_truths:
        if any(gt.lower() in text.lower() for text in top_texts):
            return True
    return False


def mrr(retrieved_docs: List, ground_truths: List[str]) -> float:
    """计算 Reciprocal Rank：第一个正确答案的倒数，若无则为 0"""
    for rank, (_, doc_text, _, _) in enumerate(retrieved_docs, start=1):
        if any(gt.lower() in doc_text.lower() for gt in ground_truths):
            return 1.0 / rank
    return 0.0


def evaluate(retriever: HybridRetriever, test_data: List[Dict], use_rerank: bool):
    """对一种模式进行评估（use_rerank True/False）"""
    hits_1 = []
    hits_5 = []
    mrrs = []

    for item in test_data:
        question = item["question"]
        truths = item["ground_truth"]

        # 使用混合检索，top_k 设为 5（因为我们计算 Hit@5）
        # 注意：hybrid_search 默认 top_k=3，需要传入实际需要的 top_k
        results = retriever.hybrid_search(
            query=question,
            top_k=5,  # 获取前5个结果
            vec_top_k=10,  # 向量召回候选数（可调）
            bm25_top_k=10,
            use_rerank=use_rerank
        )

        hits_1.append(1.0 if hit_at_k(results, truths, k=1) else 0.0)
        hits_5.append(1.0 if hit_at_k(results, truths, k=5) else 0.0)
        mrrs.append(mrr(results, truths))

    return {
        "Hit@1": np.mean(hits_1),
        "Hit@5": np.mean(hits_5),
        "MRR": np.mean(mrrs)
    }


if __name__ == "__main__":
    # 1. 初始化混合检索器
    print("初始化混合检索器...")
    retriever = HybridRetriever(CHROMA_DIR, COLLECTION_NAME, use_rerank=True)

    # 2. 加载测试集
    test_data = load_test_data(TEST_JSONL)

    # 3. 分别评估两种模式
    print("\n========== 开始评估 ==========")
    print("评估模式 A: 混合检索（无 Rerank）")
    metrics_no_rerank = evaluate(retriever, test_data, use_rerank=False)

    print("评估模式 B: 混合检索 + Rerank")
    metrics_rerank = evaluate(retriever, test_data, use_rerank=True)

    # 4. 打印对比结果
    print("\n" + "=" * 60)
    print("评估结果对比")
    print("=" * 60)
    print(f"{'指标':<10} {'无 Rerank':<15} {'+ Rerank':<15} {'提升':<10}")
    print("-" * 60)
    for metric in ["Hit@1", "Hit@5", "MRR"]:
        val_no = metrics_no_rerank[metric]
        val_rerank = metrics_rerank[metric]
        gain = (val_rerank - val_no) / max(val_no, 1e-6) * 100 if val_no > 0 else float('inf')
        print(f"{metric:<10} {val_no:<15.4f} {val_rerank:<15.4f} {gain:>8.2f}%")
    print("=" * 60)
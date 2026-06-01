# hybrid_retriever.py
import os
# 强制离线模式，禁止任何网络请求
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
import jieba
from typing import List, Tuple, Dict, Any
from sentence_transformers import SentenceTransformer, CrossEncoder
from chromadb.api.types import EmbeddingFunction, Documents

# 确保能导入同级目录的其他模块（如有需要）
sys.path.append(os.path.dirname(__file__))

# ==========================================
# 使用本地下载的模型路径（请根据实际情况调整相对路径）
# ==========================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = os.path.join(PROJECT_ROOT, "local_models", "bge-small-zh-v1.5")
RERANK_MODEL_NAME = os.path.join(PROJECT_ROOT, "local_models", "bge-reranker-large")




class HybridRetriever:
    """混合检索器：向量检索 + BM25 + RRF融合 + 可选 Rerank"""
    def __init__(self, chroma_persist_dir: str, collection_name: str,
                 batch_size: int = 500, use_rerank: bool = True,
                 embedding_model=None):
        print(f"正在初始化混合检索器...")

        # 1. 处理 Embedding 模型
        if embedding_model is None:
            self.embed_model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            print(" Embedding 模型加载完成")
        else:
            self.embed_model = embedding_model
            print(" 使用共享 Embedding 模型")

        # 2. 创建 ChromaDB 客户端
        self.client = chromadb.PersistentClient(path=chroma_persist_dir)

        # 3. 定义 Embedding 函数
        class LocalEmbeddingFunction(EmbeddingFunction):
            def __init__(self, model):
                self.model = model

            def __call__(self, input: Documents) -> list[list[float]]:
                return self.model.encode(
                    input,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=64
                ).tolist()

        # 使用 `batch_size=64` 批量编码，减少 Python 循环开销。
        # 通过 `show_progress_bar=False` 避免额外的 I/O 负担。
        embed_fn = LocalEmbeddingFunction(self.embed_model)
        self.collection = self.client.get_collection(
            name=collection_name,
            embedding_function=embed_fn
        )


        total_count = self.collection.count()
        print(f"   - 向量库中文档总数：{total_count}")

        # 2. 分批加载所有文档到内存（用于 BM25）
        print(f"   - 正在分批加载所有文档 (每批 {batch_size} 条) 以构建 BM25 索引...")
        self.doc_ids, self.doc_texts, self.doc_metadatas = self._load_all_documents_batched(batch_size)

        if not self.doc_texts:
            raise ValueError("向量库中没有任何文档！请先运行 build_vectorstore.py")

        print(f"   - 成功加载 {len(self.doc_texts)} 篇文档到内存。")

        # 3. 中文分词并构建 BM25 索引
        print("   - 正在进行中文分词并构建 BM25 模型 (这可能需要 10-30 秒)...")
        self.tokenized_corpus = [list(jieba.cut(text)) for text in self.doc_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # 4. 建立 ID 到索引的映射
        self.id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}

        # 5. 初始化 Rerank 模型（可选）
        self.reranker = None
        if use_rerank:
            print(f"   - 正在从本地加载 Rerank 模型：{RERANK_MODEL_NAME} ...")
            try:
                self.reranker = CrossEncoder(RERANK_MODEL_NAME, max_length=512, local_files_only=True)
                print("   -  Rerank 模型加载完成！")
            except Exception as e:
                print(f"   -  Rerank 模型加载失败：{e}")
                print("   - 将禁用 Rerank 功能")
                self.reranker = None

        print("混合检索器初始化完成！")

    def _load_all_documents_batched(self, batch_size: int):
        """分批获取所有文档（ID、文本、元数据）"""
        total_count = self.collection.count()
        all_ids = []
        all_texts = []
        all_metadatas = []

        # 阶段 1: 获取所有 ID
        print(" 阶段 1: 读取所有文档 ID...")
        for i in range(0, total_count, batch_size):
            batch_result = self.collection.get(limit=batch_size, offset=i, include=[])
            all_ids.extend(batch_result['ids'])
            current = min(i + batch_size, total_count)
            if (i // batch_size) % 5 == 0:
                print(f"         ... 已读取 ID {current}/{total_count}", end='\r')
        print(f"         ... 已读取所有 {len(all_ids)} 个 ID。")

        # 阶段 2: 获取文档内容和元数据
        print("      -> 阶段 2: 读取文档内容和元数据...")
        for i in range(0, len(all_ids), batch_size):
            batch_ids = all_ids[i:i + batch_size]
            batch_result = self.collection.get(ids=batch_ids, include=["documents", "metadatas"])
            all_texts.extend(batch_result['documents'])
            all_metadatas.extend(batch_result['metadatas'])
            current = min(i + batch_size, len(all_ids))
            print(f"         ... 已加载内容 {current}/{len(all_ids)}", end='\r')
        print()
        return all_ids, all_texts, all_metadatas

    def vector_search(self, query: str, top_k: int = 20) -> List[Tuple[str, str, Dict, float]]:
        """向量检索"""
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        ids = results['ids'][0]
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]
        scores = [max(0.0, 1.0 - d) for d in distances]
        return list(zip(ids, docs, metas, scores))

    def bm25_search(self, query: str, top_k: int = 20) -> List[Tuple[str, str, Dict, float]]:
        """BM25 关键词检索"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc_id = self.doc_ids[idx]
                doc_text = self.doc_texts[idx]
                meta = self.doc_metadatas[idx]
                score = float(scores[idx])
                results.append((doc_id, doc_text, meta, score))
        return results

    def rrf_fusion(self, vec_results: List, bm25_results: List, k: int = 60, top_k: int = 20) -> List[Tuple[str, str, Dict, float]]:
        """RRF 分数融合"""
        score_dict: Dict[str, Tuple[float, str, Dict]] = {}

        for rank, (doc_id, text, meta, _) in enumerate(vec_results, start=1):
            rrf_score = 1.0 / (k + rank)
            if doc_id in score_dict:
                old_score, _, _ = score_dict[doc_id]
                score_dict[doc_id] = (old_score + rrf_score, text, meta)
            else:
                score_dict[doc_id] = (rrf_score, text, meta)

        for rank, (doc_id, text, meta, _) in enumerate(bm25_results, start=1):
            rrf_score = 1.0 / (k + rank)
            if doc_id in score_dict:
                old_score, _, _ = score_dict[doc_id]
                score_dict[doc_id] = (old_score + rrf_score, text, meta)
            else:
                score_dict[doc_id] = (rrf_score, text, meta)

        sorted_items = sorted(score_dict.items(), key=lambda x: x[1][0], reverse=True)
        final_results = []
        for doc_id, (fused_score, text, meta) in sorted_items[:top_k]:
            final_results.append((doc_id, text, meta, fused_score))
        return final_results

    def _rerank(self, query: str, candidates: List[Tuple[str, str, Dict, float]], top_k: int = 3) -> List[Tuple[str, str, Dict, float]]:
        """使用 CrossEncoder 对候选文档重排序"""
        if not self.reranker:
            return candidates[:top_k]
        if not candidates:
            return []

        print(f"   -  正在对 {len(candidates)} 个候选文档进行 Rerank 精排...")
        pairs = [[query, doc_text] for _, doc_text, _, _ in candidates]
        rerank_scores = self.reranker.predict(pairs)

        ranked = []
        for i, (doc_id, doc_text, meta, original_score) in enumerate(candidates):
            ranked.append({
                'id': doc_id,
                'text': doc_text,
                'meta': meta,
                'original_score': original_score,
                'rerank_score': float(rerank_scores[i])
            })
        ranked.sort(key=lambda x: x['rerank_score'], reverse=True)

        final = [(item['id'], item['text'], item['meta'], item['rerank_score']) for item in ranked[:top_k]]
        return final

    def hybrid_search(self, query: str, top_k: int = 3,
                      vec_top_k: int = 5, bm25_top_k: int = 5,
                      use_rerank: bool = True) -> List[Tuple[str, str, Dict, float]]:
        """
        混合检索主函数
        :param use_rerank: 是否启用 Rerank 精排
        """
        vec_results = self.vector_search(query, top_k=vec_top_k)
        bm25_results = self.bm25_search(query, top_k=bm25_top_k)

        rrf_top_k = 20 if use_rerank else top_k  # 增大融合候选数量给 Rerank 更多选择
        fused_results = self.rrf_fusion(vec_results, bm25_results, k=60, top_k=rrf_top_k)

        if use_rerank and self.reranker:
            final_results = self._rerank(query, fused_results, top_k=top_k)
        else:
            final_results = fused_results[:top_k]

        return final_results





if __name__ == "__main__":
    # 请确保以下路径与你的实际环境一致
    CHROMA_PERSIST_DIR = r"E:\RAG_project\chroma_db_rag"
    COLLECTION_NAME = "knowledge_rag_collection"

    # 如果目录不存在，尝试相对路径（兼容性）
    if not os.path.exists(CHROMA_PERSIST_DIR):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        CHROMA_PERSIST_DIR = os.path.join(project_root, "chroma_db_rag")

    try:
        retriever = HybridRetriever(CHROMA_PERSIST_DIR, COLLECTION_NAME, use_rerank=True)

        test_queries = [
            "数字经济专硕教指委成立大会",
            "数字经济专业学位研究生培养",
            "数字经济人才培养工作会议",
            "全国数字经济专业学位研究生教育指导委员会"
        ]

        for query in test_queries:
            print("\n" + "=" * 80)
            print(f" 用户查询：{query}")
            print("=" * 80)

            # 实验 A: 仅混合检索 (无 Rerank)
            print("\n[A] 仅混合检索 (RRF Only):")
            results_no_rerank = retriever.hybrid_search(query, top_k=3, use_rerank=False)
            for i, (doc_id, text, meta, score) in enumerate(results_no_rerank, 1):
                display_text = text[:60] + "..." if len(text) > 60 else text
                print(f"  {i}. [Score: {score:.4f}] ID:{doc_id} | {display_text}")

            # 实验 B: 混合检索 + Rerank
            print("\n[B] 混合检索 + Rerank (Final):")
            results_with_rerank = retriever.hybrid_search(query, top_k=3, use_rerank=True)
            for i, (doc_id, text, meta, score) in enumerate(results_with_rerank, 1):
                display_text = text[:60] + "..." if len(text) > 60 else text
                print(f"  {i}. [Rerank: {score:.4f}] ID:{doc_id} | {display_text}")

    except Exception as e:
        print(f"测试失败：{e}")
        import traceback
        traceback.print_exc()
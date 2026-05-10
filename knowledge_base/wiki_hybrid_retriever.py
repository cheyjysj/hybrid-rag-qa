# domain_hybrid_retriever.py
import os
import re
import pickle
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Tuple, Dict, Optional
from chromadb.api.types import EmbeddingFunction, Documents
from sentence_transformers import SentenceTransformer, CrossEncoder
# 强制离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

# ==========================================
# 配置
# ==========================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = os.path.join(PROJECT_ROOT, "local_models", "bge-small-zh-v1.5")
RERANK_MODEL_NAME = os.path.join(PROJECT_ROOT, "local_models", "bge-reranker-large")

# 英文分词函数（用于 BM25）
def tokenize_english(text: str) -> List[str]:
    """英文简单分词：转小写，提取字母序列（去除数字和标点）"""
    return re.findall(r'[a-z]+', text.lower())

# 领域关键词映射（与转换脚本保持一致）
DOMAIN_KEYWORDS = {
    "science": ["science", "scientific", "physics", "chemistry", "biology", "astronomy", "experiment", "theory", "quantum", "atom", "molecule", "gene", "evolution"],
    "history": ["history", "historical", "ancient", "medieval", "war", "battle", "revolution", "king", "empire", "century", "archaeology", "heritage", "fire", "opened", "development", "protected"],
    "technology": ["technology", "tech", "computer", "programming", "algorithm", "network", "artificial intelligence", "ai", "software", "hardware", "digital", "code"],
    "economy": ["economy", "economic", "finance", "market", "trade", "investment", "fiscal", "gdp", "money", "bank", "stock", "business"],
    "education": ["education", "school", "university", "college", "teaching", "exam", "course", "student", "teacher", "degree", "academic"],
    "art": ["art", "music", "painting", "dance", "theatre", "film", "literature", "sculpture", "artist", "writer", "poem", "novel"],
    "health": ["health", "medical", "disease", "drug", "medicine", "hospital", "treatment", "therapy", "patient", "doctor", "nutrition", "exercise"],
    "sports": ["sport", "game", "football", "basketball", "soccer", "baseball", "tennis", "olympic", "championship", "player", "team", "coach"],
    "geography": ["geography", "mountain", "river", "lake", "dam", "island", "city", "country", "continent", "province", "capital", "region"],
    "biography": ["born", "died", "was a", "lobbyist", "author", "historian", "scientist", "inventor", "leader", "president", "king", "queen"],
}

def infer_domain_from_query(query: str) -> Optional[str]:
    """根据用户问题中的关键词推断领域，若无法确定则返回 None"""
    query_lower = query.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                return domain
    return None

# ==========================================
# 主类：领域感知混合检索器（仅用于维基百科集合）
# ==========================================
class DomainAwareHybridRetriever:
    def __init__(self, chroma_persist_dir: str, collection_name: str,
                 bm25_index_dir: str, use_rerank: bool = True,
                 embedding_model=None):
        # 1. 处理模型
        if embedding_model is None:
            self.embed_model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            print("Embedding 模型加载完成")
        else:
            self.embed_model = embedding_model
            print("使用共享 Embedding 模型")

        # 2. 创建客户端
        self.client = chromadb.PersistentClient(path=chroma_persist_dir)

        # 3. 定义 Embedding 函数
        class LocalEmbeddingFunction(EmbeddingFunction):
            def __init__(self, model):
                self.model = model

            def __call__(self, input: Documents) -> list[list[float]]:
                return self.model.encode(input, convert_to_numpy=True, normalize_embeddings=True).tolist()

        embed_fn = LocalEmbeddingFunction(self.embed_model)
        self.collection = self.client.get_collection(
            name=collection_name,
            embedding_function=embed_fn
        )
        total_count = self.collection.count()
        print(f"   - 向量库中文档总数：{total_count}")

        # 加载所有领域的 BM25 索引
        self.bm25_indexes = {}
        self.domain_doc_ids = {}   # 每个领域对应的文档 ID 列表（顺序与 BM25 内部一致）
        for domain in DOMAIN_KEYWORDS.keys():
            idx_path = os.path.join(bm25_index_dir, f"{domain}_bm25.pkl")
            if os.path.exists(idx_path):
                with open(idx_path, 'rb') as f:
                    bm25, doc_ids = pickle.load(f)
                    self.bm25_indexes[domain] = bm25
                    self.domain_doc_ids[domain] = doc_ids   # list of ids in order
                print(f"   - 加载领域 BM25: {domain} ({len(doc_ids)} 文档)")
            else:
                print(f"   - 警告: 领域 {domain} 的 BM25 索引不存在，将跳过")

        # 加载全量 BM25 索引（用于无领域推断时）
        all_idx_path = os.path.join(bm25_index_dir, "all_bm25.pkl")
        if os.path.exists(all_idx_path):
            with open(all_idx_path, 'rb') as f:
                self.bm25_all, self.all_ids = pickle.load(f)
            print(f"   - 加载全量 BM25 索引 ({len(self.all_ids)} 文档)")
        else:
            self.bm25_all = None
            self.all_ids = []
            print("   - 警告: 全量 BM25 索引不存在，domain=None 时将降级为仅向量检索")

        # 初始化 Rerank 模型
        self.reranker = None
        if use_rerank:
            print(f"   - 正在从本地加载 Rerank 模型：{RERANK_MODEL_NAME} ...")
            try:
                self.reranker = CrossEncoder(RERANK_MODEL_NAME, max_length=512, local_files_only=True)
                print("   - Rerank 模型加载完成！")
            except Exception as e:
                print(f"   - Rerank 模型加载失败：{e}")
                self.reranker = None

        print("领域感知混合检索器初始化完成！")

    # ------------------ 向量检索 ------------------
    def vector_search(self, query: str, top_k: int = 20, domain: Optional[str] = None) -> List[Tuple[str, str, Dict, float]]:
        """向量检索，支持按领域过滤"""
        where_filter = {"domain": domain} if domain else None
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        ids = results['ids'][0]
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]
        scores = [max(0.0, 1.0 - d) for d in distances]
        return list(zip(ids, docs, metas, scores))

    # ------------------ BM25 检索 ------------------
    def bm25_search(self, query: str, top_k: int = 20, domain: Optional[str] = None) -> List[Tuple[str, str, Dict, float]]:
        """BM25 检索，支持指定领域（domain=None 时使用全量索引）"""
        # 选择 BM25 实例和对应的文档 ID 列表
        if domain is None:
            if self.bm25_all is None:
                return []   # 没有全量索引，返回空
            bm25 = self.bm25_all
            ids_list = self.all_ids
        else:
            if domain not in self.bm25_indexes:
                return []
            bm25 = self.bm25_indexes[domain]
            ids_list = self.domain_doc_ids[domain]   # 注意：此列表顺序与构建 BM25 时一致

        tokenized_query = tokenize_english(query)
        scores = bm25.get_scores(tokenized_query)   # 返回与 ids_list 顺序相同的分数列表
        # 构建 (doc_id, score) 列表
        scored = [(ids_list[i], float(scores[i])) for i in range(len(ids_list))]
        scored.sort(key=lambda x: x[1], reverse=True)
        top_ids = [item[0] for item in scored[:top_k]]
        if not top_ids:
            return []
        # 从 ChromaDB 获取文档内容和元数据
        batch_result = self.collection.get(ids=top_ids, include=["documents", "metadatas"])
        docs = batch_result['documents']
        metas = batch_result['metadatas']
        id_to_score = dict(scored)
        final = [
            (doc_id, doc, meta, id_to_score[doc_id])
            for doc_id, doc, meta in zip(top_ids, docs, metas)
        ]
        return final

    # ------------------ RRF 融合 ------------------
    def rrf_fusion(self, vec_results: List, bm25_results: List, k: int = 60, top_k: int = 20) -> List[Tuple[str, str, Dict, float]]:
        score_dict: Dict[str, Tuple[float, str, Dict]] = {}
        for rank, (doc_id, text, meta, _) in enumerate(vec_results, start=1):
            rrf = 1.0 / (k + rank)
            score_dict[doc_id] = (rrf, text, meta)
        for rank, (doc_id, text, meta, _) in enumerate(bm25_results, start=1):
            rrf = 1.0 / (k + rank)
            if doc_id in score_dict:
                old_score, _, _ = score_dict[doc_id]
                score_dict[doc_id] = (old_score + rrf, text, meta)
            else:
                score_dict[doc_id] = (rrf, text, meta)
        sorted_items = sorted(score_dict.items(), key=lambda x: x[1][0], reverse=True)
        return [
            (doc_id, text, meta, score) for doc_id, (score, text, meta) in sorted_items[:top_k]
        ]

    # ------------------ Rerank 精排 ------------------
    def _rerank(self, query: str, candidates: List[Tuple[str, str, Dict, float]], top_k: int = 3) -> List[Tuple[str, str, Dict, float]]:
        if not self.reranker or not candidates:
            return candidates[:top_k]
        print(f"   - 🔍 正在对 {len(candidates)} 个候选文档进行 Rerank 精排...")
        pairs = [[query, doc_text] for _, doc_text, _, _ in candidates]
        rerank_scores = self.reranker.predict(pairs)
        ranked = [(candidates[i][0], candidates[i][1], candidates[i][2], float(rerank_scores[i])) for i in range(len(candidates))]
        ranked.sort(key=lambda x: x[3], reverse=True)
        return ranked[:top_k]

    # ------------------ 对外主接口 ------------------
    def hybrid_search(self, query: str, top_k: int = 3,
                      vec_top_k: int = 10, bm25_top_k: int = 10,
                      use_rerank: bool = True, auto_domain: bool = True) -> List[Tuple[str, str, Dict, float]]:
        """
        混合检索主函数
        :param query: 用户查询
        :param top_k: 最终返回结果数
        :param vec_top_k: 向量检索召回数
        :param bm25_top_k: BM25 召回数
        :param use_rerank: 是否使用 Rerank
        :param auto_domain: 是否自动推断领域并过滤（为 False 时全库检索）
        """
        domain = infer_domain_from_query(query) if auto_domain else None
        if domain:
            print(f" - 推断领域: {domain}")
        else:
            if auto_domain:
                print(" - 无法推断领域，将执行全库检索")

        # 向量检索（领域过滤）
        vec_results = self.vector_search(query, top_k=vec_top_k, domain=domain)
        # BM25 检索（领域过滤）
        bm25_results = self.bm25_search(query, top_k=bm25_top_k, domain=domain)

        # RRF 融合
        rrf_top_k = 20 if use_rerank else top_k
        fused = self.rrf_fusion(vec_results, bm25_results, k=60, top_k=rrf_top_k)

        # 精排
        if use_rerank and self.reranker:
            final = self._rerank(query, fused, top_k=top_k)
        else:
            final = fused[:top_k]
        return final


# ==========================================
# 测试入口
# ==========================================
if __name__ == "__main__":
    CHROMA_DIR = r"E:\RAG_project\chroma_db_rag"
    COLLECTION = "wiki_collection"            # 维基百科集合
    BM25_INDEX_DIR = r"E:\RAG_project\data\bm25_indexes"

    try:
        retriever = DomainAwareHybridRetriever(
            chroma_persist_dir=CHROMA_DIR,
            collection_name=COLLECTION,
            bm25_index_dir=BM25_INDEX_DIR,
            use_rerank=True
        )

        test_queries = [
            "Who was Alexander the Great?",
            "What is the capital of France?",
            "How does quantum physics work?",
            "Tell me about the history of World War II"
        ]

        for q in test_queries:
            print("\n" + "=" * 80)
            print(f" 用户查询：{q}")
            print("=" * 80)
            results = retriever.hybrid_search(q, top_k=3, auto_domain=True)
            for i, (doc_id, text, meta, score) in enumerate(results, 1):
                preview = text[:100].replace('\n', ' ') + "..." if len(text) > 100 else text
                print(f"  {i}. [Score: {score:.4f}] Domain: {meta.get('domain', 'unknown')}")
                print(f"     {preview}\n")
    except Exception as e:
        print(f"测试失败：{e}")
        import traceback
        traceback.print_exc()
import os
import pickle
import pandas as pd
import re
from rank_bm25 import BM25Okapi

# 配置
PARQUET_PATH = r"E:\RAG_project\data\processed\wiki30k_with_domain.parquet"
INDEX_DIR = r"E:\RAG_project\data\bm25_indexes"

os.makedirs(INDEX_DIR, exist_ok=True)

def tokenize_english(text: str):
    """简单的英文分词：转小写，按非字母字符分割，过滤空字符串"""
    return re.findall(r'[a-z]+', text.lower())

# 读取数据
df = pd.read_parquet(PARQUET_PATH)

# 1. 构建领域索引
docs_by_domain = df.groupby('domain')['doc_text'].apply(list).to_dict()
ids_by_domain = df.groupby('domain')['id'].apply(list).to_dict()

for domain, docs in docs_by_domain.items():
    print(f"构建 BM25 索引: {domain} ({len(docs)} 篇文档)")
    tokenized_corpus = [tokenize_english(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(os.path.join(INDEX_DIR, f"{domain}_bm25.pkl"), 'wb') as f:
        pickle.dump((bm25, ids_by_domain[domain]), f)
    print(f"  已保存 {domain} 索引")

# 2. 构建全量索引（用于 domain=None 时的兜底）
all_docs = df['doc_text'].tolist()
all_ids = df['id'].astype(str).tolist()
print(f"构建全量 BM25 索引: all ({len(all_docs)} 篇文档)")
tokenized_corpus_all = [tokenize_english(doc) for doc in all_docs]
bm25_all = BM25Okapi(tokenized_corpus_all)
with open(os.path.join(INDEX_DIR, "all_bm25.pkl"), 'wb') as f:
    pickle.dump((bm25_all, all_ids), f)
print("全量索引已保存")

print("所有 BM25 索引构建完成！")
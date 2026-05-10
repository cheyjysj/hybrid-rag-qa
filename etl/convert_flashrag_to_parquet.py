import os
import json
import pandas as pd
from pathlib import Path

# 配置路径
# FLASHRAG_CORPUS = r"E:\RAG_project\FlashRAG_Dataset\retrieval_corpus\domainrag_text_corpus.jsonl"
# OUTPUT_PARQUET = r"E:\RAG_project\data\processed\domainrag.parquet"

FLASHRAG_CORPUS = r"E:\RAG_project\data\raw\wiki30k.jsonl"
OUTPUT_PARQUET = r"E:\RAG_project\data\processed\wiki30k.parquet"

print("正在读取 FlashRAG 语料库...")
records = []
with open(FLASHRAG_CORPUS, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        records.append({
            "id": data["id"],        # 对应原来的 productId
            "doc_text": data["contents"]   # 对应原来的 doc_text
        })

df = pd.DataFrame(records)
print(f"共加载 {len(df)} 条文档")

# 确保输出目录存在
os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
df.to_parquet(OUTPUT_PARQUET, index=False)
print(f"已保存到 {OUTPUT_PARQUET}")
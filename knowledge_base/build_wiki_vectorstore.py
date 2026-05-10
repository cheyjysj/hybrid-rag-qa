import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from chromadb.api.types import EmbeddingFunction, Documents
from tqdm import tqdm

# 配置
DATA_PATH = r"E:\RAG_project\data\processed\wiki30k_with_domain.parquet"
CHROMA_PERSIST_DIR = r"E:\RAG_project\chroma_db_rag"
COLLECTION_NAME = "wiki_collection"          # Wiki集合名
MODEL_NAME = r"E:\RAG_project\local_models\bge-small-zh-v1.5"
BATCH_SIZE = 1000

print(f"数据路径: {DATA_PATH}")
print(f"向量库存储路径: {CHROMA_PERSIST_DIR}")
print(f"使用本地模型: {MODEL_NAME}")

# 读取数据
df = pd.read_parquet(DATA_PATH)
all_texts = df['doc_text'].tolist()
all_ids = df['id'].astype(str).tolist()
all_domains = df['domain'].tolist()
print(f"数据提取完成。文本数: {len(all_texts)}")

# 定义 Embedding 函数
class Text2vec_EmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name=MODEL_NAME):
        print(f"加载本地 Embedding 模型：{model_name}")
        self.model = SentenceTransformer(model_name, local_files_only=True)
        print("模型加载完成")
    def __call__(self, input: Documents) -> list[list[float]]:
        return self.model.encode(
            input,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=64
        ).tolist()

client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

# 删除旧集合（如果已存在）
try:
    client.delete_collection(COLLECTION_NAME)
    print(f"已删除旧集合 {COLLECTION_NAME}")
except:
    pass

embed_fn = Text2vec_EmbeddingFunction()
collection = client.create_collection(
    name=COLLECTION_NAME,
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"}
)
print(f"集合 '{COLLECTION_NAME}' 已就绪")

# 分批写入
total_docs = len(all_texts)
num_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE
print(f"开始写入 {total_docs} 条文档，批次大小 {BATCH_SIZE}")

for i in tqdm(range(num_batches), desc="写入批次"):
    start_idx = i * BATCH_SIZE
    end_idx = min((i+1)*BATCH_SIZE, total_docs)
    batch_texts = all_texts[start_idx:end_idx]
    batch_ids = all_ids[start_idx:end_idx]
    batch_domains = all_domains[start_idx:end_idx]
    batch_metadatas = [{"id": pid, "domain": d} for pid, d in zip(batch_ids, batch_domains)]
    collection.add(
        documents=batch_texts,
        ids=batch_ids,
        metadatas=batch_metadatas
    )

final_count = collection.count()
print(f"\n完成！向量库中总文档数: {final_count}")
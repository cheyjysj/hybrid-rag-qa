import os
from sentence_transformers import SentenceTransformer, CrossEncoder

# 设置国内镜像源，加速下载
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# -- 下载并保存 Embedding 模型 (BAAI/bge-small-zh-v1.5) --
model_embedding = SentenceTransformer('BAAI/bge-small-zh-v1.5')
model_save_path_embedding = './my_local_models/bge-small-zh-v1.5'
model_embedding.save_pretrained(model_save_path_embedding)
print(f"Embedding模型已保存至: {model_save_path_embedding}")

# -- 下载并保存 Rerank 模型 (BAAI/bge-reranker-large) --
# 注意：Rerank模型使用 CrossEncoder，保存方式略有不同
model_rerank = CrossEncoder('BAAI/bge-reranker-large')
model_save_path_rerank = './my_local_models/bge-reranker-large'
model_rerank.save_pretrained(model_save_path_rerank)
print(f"Rerank模型已保存至: {model_save_path_rerank}")
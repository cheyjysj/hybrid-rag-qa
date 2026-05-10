import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
from sentence_transformers import SentenceTransformer

model_path = r"E:\RAG_project\local_models\bge-small-zh-v1.5"
model = SentenceTransformer(model_path, local_files_only=True)
print(f"模型维度: {model.get_sentence_embedding_dimension()}")
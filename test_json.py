import json

file_path = r"E:\RAG_project\FlashRAG_Dataset\._____temp\retrieval_corpus\wiki18_100w.jsonl"

line_count = 0
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        for _ in f:
            line_count += 1
    print(f"文件总行数: {line_count}")
except Exception as e:
    print(f"读取失败: {e}")
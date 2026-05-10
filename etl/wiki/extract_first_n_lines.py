import os

input_file = r"E:\RAG_project\FlashRAG_Dataset\._____temp\retrieval_corpus\wiki18_100w.jsonl"
output_file = r"E:\RAG_project\data\raw\wiki30k.jsonl"   # 只取30万行

N = 300_000   # 30万

os.makedirs(os.path.dirname(output_file), exist_ok=True)

with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
    for i, line in enumerate(fin):
        if i >= N:
            break
        fout.write(line)

print(f"已提取前 {N} 行到 {output_file}")
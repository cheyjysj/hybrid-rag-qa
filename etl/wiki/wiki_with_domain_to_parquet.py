import os
import json
import pandas as pd

# 英文领域关键词映射（基于常见维基百科主题）
DOMAIN_KEYWORDS = {
    "science": ["science", "scientific", "physics", "chemistry", "biology", "astronomy", "experiment", "theory", "quantum", "atom", "molecule", "gene", "evolution"],
    "history": ["history", "historical", "ancient", "medieval", "war", "battle", "revolution","king", "empire", "century", "archaeology", "heritage","fire", "opened", "development", "protected", "Rindge" ],
    "technology": ["technology", "tech", "computer", "programming", "algorithm", "network", "artificial intelligence", "AI", "software", "hardware", "digital", "code"],
    "economy": ["economy", "economic", "finance", "market", "trade", "investment", "fiscal", "GDP", "money", "bank", "stock", "business"],
    "education": ["education", "school", "university", "college", "teaching", "exam", "course", "student", "teacher", "degree", "academic"],
    "art": ["art", "music", "painting", "dance", "theatre", "film", "literature", "sculpture", "artist", "writer", "poem", "novel"],
    "health": ["health", "medical", "disease", "drug", "medicine", "hospital", "treatment", "therapy", "patient", "doctor", "nutrition", "exercise"],
    "sports": ["sport", "game", "football", "basketball", "soccer", "baseball", "tennis", "olympic", "championship", "player", "team", "coach"],
    "geography": ["geography", "mountain", "river", "lake", "dam", "island", "city", "country", "continent", "province", "capital", "region"],
    "biography": ["born", "died", "was a", "lobbyist", "author", "historian", "scientist", "inventor", "leader", "president", "king", "queen"],
    "general": []   # 默认分类
}

def detect_domain(text: str) -> str:
    """根据文本内容匹配英文关键词，返回领域"""
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if domain == "general":
            continue
        for kw in keywords:
            if kw in text_lower:
                return domain
    return "general"


# 配置
INPUT_JSONL = r"E:\RAG_project\data\raw\wiki30k.jsonl"
OUTPUT_PARQUET = r"E:\RAG_project\data\processed\wiki30k_with_domain.parquet"

print("正在读取并添加领域标签...")
records = []
with open(INPUT_JSONL, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        doc_text = data["contents"]
        domain = detect_domain(doc_text)
        records.append({
            "id": data["id"],
            "doc_text": doc_text,
            "domain": domain
        })

df = pd.DataFrame(records)
print(f"共加载 {len(df)} 条文档")
print("领域分布：")
print(df['domain'].value_counts())

os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
df.to_parquet(OUTPUT_PARQUET, index=False)
print(f"已保存到 {OUTPUT_PARQUET}")
"""
classifier/collect_training_data.py
训练数据收集脚本
仅使用项目内已有的离线数据，不调用任何外部 API

数据来源：
  1. FlashRAG domainrag/test.jsonl -> domain 类问题
  2. wiki30k_with_domain.parquet   -> wiki 类问题（采样前 N 字符作为"查询"）
  3. 手动标注的边界案例（hard-coded，修正为符合实际数据的内容）

输出：classifier/data/training_data.jsonl
"""
import os
import json
import random
import argparse
import pandas as pd
from typing import List, Dict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 已有数据文件路径
DOMAINRAG_TEST = os.path.join(PROJECT_ROOT, "FlashRAG_Dataset", "domainrag", "test.jsonl")
WIKI_PARQUET = os.path.join(PROJECT_ROOT, "data", "processed", "wiki30k_with_domain.parquet")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "classifier", "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "training_data.jsonl")

SEED = 42
random.seed(SEED)


def load_domain_questions(filepath: str) -> List[Dict]:
    """
    从 FlashRAG domainrag test.jsonl 提取问题
    每条天然属于 domain 类
    """
    if not os.path.exists(filepath):
        print(f"[跳过] 文件不存在: {filepath}")
        return []

    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            question = item.get("question", "").strip()
            if question:
                records.append({
                    "text": question,
                    "label": "domain",
                    "source": "domainrag_test"
                })
    print(f"[domain] 从 {filepath} 加载 {len(records)} 条")
    return records


def load_wiki_questions(filepath: str, max_samples: int = 300) -> List[Dict]:
    """
    从 wiki parquet 采样文档片段作为"伪查询"（wiki 类）
    策略：取每篇文档前 80-120 字符作为类似用户查询的文本

    ⚠ wiki30k 是英文 Wikipedia 子集，所以采样出来的文本是英文的。
    """
    if not os.path.exists(filepath):
        print(f"[跳过] 文件不存在: {filepath}")
        return []

    df = pd.read_parquet(filepath)
    records = []

    for _, row in df.iterrows():
        text = str(row.get("doc_text", ""))
        domain = row.get("domain", "general")
        if not text or len(text) < 30:
            continue

        prefix = text[:random.randint(80, 120)].strip()
        records.append({
            "text": prefix,
            "label": "wiki",
            "source": f"wiki_{domain}"
        })

    random.shuffle(records)
    sampled = records[:max_samples]
    print(f"[wiki] 从 {filepath} 采样 {len(sampled)} 条（共 {len(records)} 候选）")
    return sampled


def load_edge_cases() -> List[Dict]:
    """
    手动标注的边界案例
    ⚠ 重要：wiki 标签的案例必须是英文实体名（可附加中文提问），
      因为 wiki30k 是英文 Wikipedia 子集。
    ⚠ "法国的首都是哪里""光合作用的原理"等纯中文百科问题
      在英文 wiki 数据中无法匹配，不应作为 wiki 训练样本。
    """
    cases = [
        # ---- 应归为 domain（全中文，domain DB 有对应文档） ----
        {"text": "数字经济是什么？", "label": "domain",
         "source": "edge_ambiguous_domain"},
        {"text": "专硕是什么？", "label": "domain",
         "source": "edge_ambiguous_domain"},
        {"text": "林尚立的背景", "label": "domain",
         "source": "edge_person_domain"},
        {"text": "江小涓的职务", "label": "domain",
         "source": "edge_person_domain"},
        {"text": "产教融合", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "教学大纲编写要求", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "数字经济专硕培养方案", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "教指委委员名单", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "学位基本要求", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "教材编写规范", "label": "domain",
         "source": "edge_term_domain"},
        {"text": "任友群的讲话", "label": "domain",
         "source": "edge_person_domain"},
        {"text": "课程体系建设", "label": "domain",
         "source": "edge_term_domain"},

        # ---- 应归为 wiki（英文实体 + 可选中文语义，wiki30k 有匹配） ----
        # 已有测试用例已验证可检索
        {"text": "Horse Mesa Dam 是什么类型的坝？", "label": "wiki",
         "source": "edge_proven_wiki"},
        {"text": "La Mirada 的性别比例是男多还是女多？", "label": "wiki",
         "source": "edge_proven_wiki"},

        # 英文问题（直接匹配 wiki30k 中的英文文章）
        {"text": "Who was Beethoven?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "What happened in World War II?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "How does photosynthesis work?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "Tell me about the history of Ancient Rome", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "What is the geography of the Amazon River?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "Explain quantum physics", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "Who invented the telephone?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "What is artificial intelligence?", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "List major battles of World War I", "label": "wiki",
         "source": "edge_english_wiki"},
        {"text": "What is the function of the human heart?", "label": "wiki",
         "source": "edge_health_wiki"},

        # ---- 中英文混合边界测试 ----
        {"text": "Digital economy 和数字经济是一回事吗？", "label": "wiki",
         "source": "edge_mix_bilingual_wiki"},
        {"text": "GDP 是什么指标", "label": "wiki",
         "source": "edge_mix_economics_wiki"},
        {"text": "AI 的发展历史", "label": "wiki",
         "source": "edge_mix_tech_wiki"},
        {"text": "什么是 Machine Learning", "label": "wiki",
         "source": "edge_mix_tech_wiki"},
        {"text": "Basketball 的规则", "label": "wiki",
         "source": "edge_mix_sports_wiki"},

        # ---- 易混淆：看似 domain 实为 wiki（英文通用话题） ----
        {"text": "education system in China", "label": "wiki",
         "source": "edge_education_wiki"},
        {"text": "economic development model", "label": "wiki",
         "source": "edge_economics_wiki"},
        {"text": "graduate degree requirements", "label": "wiki",
         "source": "edge_education_wiki"},

        # ---- 数字经济的"歧义"：不加"专硕/教指委"就是 wiki ----
        {"text": "数字经济的发展趋势", "label": "wiki",
         "source": "edge_digital_economy_wiki"},
        {"text": "数字经济对就业的影响", "label": "wiki",
         "source": "edge_digital_economy_wiki"},
        {"text": "什么是数字化转型", "label": "wiki",
         "source": "edge_digital_economy_wiki"},
    ]
    print(f"[edge] 加载 {len(cases)} 条手动标注边界案例")
    return cases


def main():
    parser = argparse.ArgumentParser(
        description="收集分类器训练数据（仅使用已有离线数据）"
    )
    parser.add_argument("--wiki_max", type=int, default=300,
                        help="从 wiki 采样的最大数量")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE)
    args = parser.parse_args()

    all_records = []

    # 1. domain 问题
    records_domain = load_domain_questions(DOMAINRAG_TEST)
    all_records.extend(records_domain)

    # 2. wiki 问题
    records_wiki = load_wiki_questions(WIKI_PARQUET, max_samples=args.wiki_max)
    all_records.extend(records_wiki)

    # 3. 边界案例
    records_edge = load_edge_cases()
    all_records.extend(records_edge)

    # 4. 去重
    seen = set()
    unique = []
    for r in all_records:
        if r["text"] not in seen:
            seen.add(r["text"])
            unique.append(r)

    # 5. 打乱
    random.shuffle(unique)

    # 6. 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for record in unique:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 统计
    domain_count = sum(1 for r in unique if r["label"] == "domain")
    wiki_count = sum(1 for r in unique if r["label"] == "wiki")
    edge_count = sum(1 for r in unique if r["source"].startswith("edge_"))

    print("\n" + "=" * 55)
    print(f"  数据集汇总")
    print(f"  -----------------------------")
    print(f"    总条数:          {len(unique):>4}")
    print(f"    domain:          {domain_count:>4} ({domain_count/len(unique)*100:>5.1f}%)")
    print(f"    wiki:            {wiki_count:>4} ({wiki_count/len(unique)*100:>5.1f}%)")
    print(f"    其中边界案例:    {edge_count:>4} ({edge_count/len(unique)*100:>5.1f}%)")
    print(f"  -----------------------------")
    print(f"  保存至: {args.output}")
    print("=" * 55)

    # 类别均衡检查
    ratio = domain_count / max(wiki_count, 1)
    if ratio < 0.3 or ratio > 3.0:
        print(f"\n  [注意] 类别不均衡（domain:wiki = {domain_count}:{wiki_count}）")
        print(f"         建议调整 --wiki_max 参数或补充数据使两类别接近")


if __name__ == "__main__":
    main()

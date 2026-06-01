"""
classifier/monitor.py
线上置信度监控与分析工具

使用方式：
  # 打印当前监控统计
  python -c "from classifier.classifier_model import MONITOR; print(MONITOR.summary())"

  # 生成详细分析报告
  python classifier/monitor.py

  # 查看并重置计数器
  python classifier/monitor.py --reset
"""
import os
import sys
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from classifier.classifier_model import MONITOR, CLASSIFIER_GLOBAL_THRESHOLD


def print_report(summary: dict, threshold: float):
    """打印可读的报告"""
    print("\n" + "=" * 60)
    print("  分类器置信度监控报告")
    print("=" * 60)

    if summary.get("warn"):
        print(f"  [注意] {summary['warn']}")
        return

    total = summary["total"]
    print(f"\n  基础统计:")
    print(f"    总预测次数:    {total}")
    print(f"    平均置信度:    {summary['mean_confidence']:.4f}")
    print(f"    中位置信度:    {summary['median_confidence']:.4f}")
    print(f"    最低置信度:    {summary['min_confidence']:.4f}")
    print(f"    最高置信度:    {summary['max_confidence']:.4f}")
    print(f"    置信度标准差:  {summary['std_confidence']:.4f}")

    print(f"\n  阈值分析 (threshold = {threshold}):")
    below = summary["below_threshold_count"]
    ratio = summary["below_threshold_ratio"]
    print(f"    低于阈值:      {below}/{total} ({ratio*100:.1f}%)")

    # 分段统计
    confidences = MONITOR.confidences
    bins = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    labels = ["<0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", ">0.95"]
    print(f"\n  置信度分布:")
    for lo, hi, label in zip(bins[:-1], bins[1:], labels):
        n = sum(1 for c in confidences if lo <= c < hi)
        bar = "#" * int(n / max(total, 1) * 50)
        print(f"    {label:>8}: {n:>4} ({n/total*100:5.1f}%) {bar}")

    # 决策分布
    print(f"\n  决策分布:")
    total_decisions = max(sum(summary["decision_distribution"].values()), 1)
    for dec, cnt in sorted(summary["decision_distribution"].items()):
        print(f"    {dec:>8}: {cnt:>4} ({cnt/total_decisions*100:5.1f}%)")

    print(f"\n  健康状态评估:")
    is_healthy, reason = MONITOR.is_healthy(threshold)
    status = "健康" if is_healthy else "需关注"
    print(f"    [{status}] {reason}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="分类器置信度监控")
    parser.add_argument("--threshold", type=float, default=CLASSIFIER_GLOBAL_THRESHOLD,
                        help="置信度阈值（默认使用当前配置值）")
    parser.add_argument("--reset", action="store_true",
                        help="查看后重置监控计数器")
    args = parser.parse_args()

    summary = MONITOR.summary()
    print_report(summary, args.threshold)

    if args.reset:
        MONITOR.reset()
        print("\n  监控计数器已重置")


if __name__ == "__main__":
    main()

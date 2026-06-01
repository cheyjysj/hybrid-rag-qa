"""
classifier/classifier_model.py
轻量级分类器：冻结的 bge-small-zh + 可训练线性分类头
推理时只需 encode -> predict，约 <10ms

特性：
- 阈值可从 meta.json、环境变量、构造参数三级配置（优先级：构造参数 > 环境变量 > meta.json）
- 内置置信度计数，支持线上监控
"""
import os
import json
import time
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Optional, List
from collections import Counter
from sentence_transformers import SentenceTransformer


# =================== 分类头 ===================
class ClassifierHead(nn.Module):
    """在 embedding 上的线性分类头
    - forward() 返回原始 logits（无温度干预）
    - 推理时由 QueryClassifier 应用温度校准
    """

    def __init__(self, input_dim: int = 384, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(x))


# =================== 监控统计容器 ===================
class ConfidenceMonitor:
    """
    记录每次预测的置信度，用于线上监控。
    可以在每次推理后调用 record()，定期调用 summary() 检查分布。
    """

    def __init__(self):
        self.confidences = []
        self.decisions = []
        self.queries = []
        self.timestamps = []
        self.max_queries = 1000
        self.reset()

    def reset(self):
        self.confidences.clear()
        self.decisions.clear()
        self.queries.clear()
        self.timestamps.clear()

    def record(self, query: str, decision: str, confidence: float):
        self.confidences.append(confidence)
        self.decisions.append(decision)
        self.timestamps.append(time.time())
        if len(self.queries) < self.max_queries:
            self.queries.append(query)

    def summary(self) -> Dict:
        """返回置信度分布摘要"""
        if not self.confidences:
            return {"total": 0, "warn": "no data"}

        conf_arr = np.array(self.confidences)
        below_threshold = int((conf_arr < CLASSIFIER_GLOBAL_THRESHOLD).sum())

        return {
            "total": len(self.confidences),
            "mean_confidence": float(conf_arr.mean()),
            "median_confidence": float(np.median(conf_arr)),
            "min_confidence": float(conf_arr.min()),
            "max_confidence": float(conf_arr.max()),
            "below_threshold_count": below_threshold,
            "below_threshold_ratio": round(below_threshold / len(self.confidences), 4),
            "std_confidence": float(conf_arr.std()),
            "decision_distribution": dict(Counter(self.decisions)),
        }

    def is_healthy(self, threshold: float = None) -> Tuple[bool, str]:
        """
        判断模型是否健康。
        如果大部分样本置信度低于阈值，说明模型或训练数据需要优化。
        """
        if threshold is None:
            threshold = CLASSIFIER_GLOBAL_THRESHOLD

        s = self.summary()
        if s["total"] < 50:
            return True, f"样本不足 (n={s['total']})，暂不评估"

        ratio = s["below_threshold_ratio"]
        if ratio > 0.3:
            return False, (
                f"超过 {ratio*100:.1f}% 样本置信度低于 {threshold}，"
                "建议：1) 补充训练数据 2) 降低阈值 3) 重新训练模型"
            )
        elif ratio > 0.15:
            return True, f"警告：{ratio*100:.1f}% 样本低于阈值，可关注趋势"
        else:
            return True, f"模型健康，仅 {ratio*100:.1f}% 样本低于阈值"


# =================== 全局实例与阈值 ===================
# 优先级：构造参数 > 环境变量 RAG_CLASSIFIER_THRESHOLD > meta.json
CLASSIFIER_GLOBAL_THRESHOLD = float(
    os.environ.get("RAG_CLASSIFIER_THRESHOLD", "0.85")
)
MONITOR = ConfidenceMonitor()


# =================== 推理封装 ===================
class QueryClassifier:
    """
    完整的分类器封装
    - 复用外部已加载的 SentenceTransformer（避免重复加载模型）
    - 内部维护分类头权重
    - 阈值配置优先级：构造参数 > 环境变量 RAG_CLASSIFIER_THRESHOLD > meta.json
    """

    def __init__(
        self,
        encoder: SentenceTransformer,
        head_path: str,
        meta_path: str,
        confidence_threshold: Optional[float] = None,
        device: str = None,
    ):
        self.encoder = encoder
        self.encoder.eval()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 从 checkpoint 中检测输入维度（不硬编码 384，兼容不同模型）
        checkpoint = torch.load(head_path, map_location=self.device)
        fc_weight_shape = checkpoint["fc.weight"].shape  # [num_classes, input_dim]
        input_dim = fc_weight_shape[1]
        num_classes = fc_weight_shape[0]

        # 提取温度参数（由 train_classifier.py post-hoc 校准后保存）
        self.temperature = float(checkpoint.pop("temperature", 1.0))

        # 用检测到的维度创建分类头
        self.head = ClassifierHead(input_dim=input_dim, num_classes=num_classes)
        self.head.load_state_dict(checkpoint, strict=False)
        self.head.to(self.device)
        self.head.eval()

        # 加载标签映射
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.name_to_label = meta["name_to_label"]
        self.label_to_name = meta["label_to_name"]

        # 阈值配置：三级回退
        if confidence_threshold is not None:
            self.confidence_threshold = float(confidence_threshold)
        else:
            env_val = os.environ.get("RAG_CLASSIFIER_THRESHOLD")
            if env_val is not None:
                self.confidence_threshold = float(env_val)
            else:
                self.confidence_threshold = float(
                    meta.get("confidence_threshold", 0.85)
                )

        # 更新全局阈值
        global CLASSIFIER_GLOBAL_THRESHOLD
        CLASSIFIER_GLOBAL_THRESHOLD = self.confidence_threshold

        source = "构造参数" if confidence_threshold is not None else ("环境变量" if env_val else "meta.json")
        print(f"[分类器] 阈值: {self.confidence_threshold} (来源: {source})")

    @torch.no_grad()
    def predict_with_confidence(self, query: str) -> Tuple[str, float]:
        """对单条查询进行分类，返回 (决策名称, 置信度)"""
        emb = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        tensor = torch.from_numpy(emb).to(self.device)
        logits = self.head(tensor)

        # Post-hoc Temperature Scaling：校准置信度
        probs = torch.softmax(logits / self.temperature, dim=1)

        pred_label = int(torch.argmax(probs, dim=1).item())
        confidence = float(torch.max(probs, dim=1).values.item())
        decision = self.label_to_name[str(pred_label)]

        MONITOR.record(query, decision, confidence)
        return decision, confidence

    def predict(self, query: str) -> str:
        """简单预测，不返回置信度"""
        decision, _ = self.predict_with_confidence(query)
        return decision

    @torch.no_grad()
    def predict_batch(self, queries: List[str]) -> List[Tuple[str, str, float]]:
        """批量预测，用于评估"""
        embs = self.encoder.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        tensor = torch.from_numpy(embs).to(self.device)
        logits = self.head(tensor)
        probs = torch.softmax(logits / self.temperature, dim=1)
        pred_labels = torch.argmax(probs, dim=1).cpu().numpy()
        confidences = torch.max(probs, dim=1).values.cpu().numpy()

        results = []
        for i, query in enumerate(queries):
            decision = self.label_to_name[str(int(pred_labels[i]))]
            confidence = float(confidences[i])
            MONITOR.record(query, decision, confidence)
            results.append((query, decision, confidence))
        return results

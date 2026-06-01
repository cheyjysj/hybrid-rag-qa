"""
classifier/train_classifier.py
训练一个轻量级分类器：
- 冻结 bge-small-zh 编码器
- 仅训练 Linear(384->2) 分类头
- ~2 分钟即可收敛
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from classifier.classifier_model import ClassifierHead


# =================== 数据集 ===================
class EmbeddingDataset(Dataset):
    """预编码好的 embedding 数据集，训练时不再经过编码器"""

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        self.embeddings = torch.FloatTensor(embeddings)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


# =================== 训练 ===================
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[设备] {device}")

    # 1. 加载训练数据
    print("[1/5] 加载训练数据...")
    texts, labels = [], []
    label_map = {"domain": 0, "wiki": 1}
    with open(args.data_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts.append(item["text"])
            labels.append(label_map[item["label"]])

    texts = np.array(texts)
    labels = np.array(labels)
    print(f"  总样本数: {len(texts)}")
    print(f"  domain: {(labels==0).sum()} | wiki: {(labels==1).sum()}")

    # 2. 加载编码器（冻结）
    print("[2/5] 加载 SentenceTransformer 编码器...")
    model_path = os.path.join(PROJECT_ROOT, "local_models", "bge-small-zh-v1.5")
    encoder = SentenceTransformer(model_path, local_files_only=True)
    encoder.eval()
    print(f"  编码器维度: {encoder.get_embedding_dimension()}")

    # 3. 预编码所有文本
    print("[3/5] 预编码所有文本...")
    with torch.no_grad():
        embeddings = encoder.encode(
            texts.tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=args.encode_batch_size,
        )
    print(f"  编码完成，shape: {embeddings.shape}")

    # 4. 划分训练集/验证集
    print("[4/5] 划分训练集/验证集...")
    n = len(embeddings)
    indices = np.random.RandomState(args.seed).permutation(n)
    split = int(n * args.val_ratio)
    train_idx, val_idx = indices[split:], indices[:split]

    train_dataset = EmbeddingDataset(embeddings[train_idx], labels[train_idx])
    val_dataset = EmbeddingDataset(embeddings[val_idx], labels[val_idx])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False)
    print(f"  训练集: {len(train_dataset)} | 验证集: {len(val_dataset)}")

    # 5. 初始化分类头
    print("[5/5] 初始化分类头并开始训练...")
    model = ClassifierHead(input_dim=embeddings.shape[1], num_classes=2, dropout=0.1)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    best_state = None
    no_improve_epochs = 0

    for epoch in range(1, args.epochs + 1):
        # 训练
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{args.epochs}")
        for emb, lbl in pbar:
            emb, lbl = emb.to(device), lbl.to(device)

            optimizer.zero_grad()
            outputs = model(emb)
            loss = criterion(outputs, lbl)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * emb.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == lbl).sum().item()
            train_total += lbl.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}",
                              "acc": f"{train_correct/train_total:.4f}"})

        train_acc = train_correct / train_total

        # 验证
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_true = [], []

        with torch.no_grad():
            for emb, lbl in val_loader:
                emb, lbl = emb.to(device), lbl.to(device)
                outputs = model(emb)
                loss = criterion(outputs, lbl)

                val_loss += loss.item() * emb.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == lbl).sum().item()
                val_total += lbl.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(lbl.cpu().numpy())

        val_acc = val_correct / val_total
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_true, all_preds, average="binary"
        )
        scheduler.step()

        print(f"  Train Loss: {train_loss/train_total:.4f} | Acc: {train_acc:.4f} | "
              f"Val Acc: {val_acc:.4f} | P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
            no_improve_epochs = 0
            print(f"  -> 新最佳 (val_acc={val_acc:.4f})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= args.early_stop:
                print(f"  Early stopping at epoch {epoch}")
                break

    # 6. 最终评估
    print("\n" + "=" * 50)
    print(f"最佳验证准确率: {best_val_acc:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_embs = torch.FloatTensor(embeddings).to(device)
        all_logits = model(all_embs)
        all_probs = torch.softmax(all_logits, dim=1)
        all_confidences = torch.max(all_probs, dim=1).values.cpu().numpy()
        all_preds = torch.argmax(all_logits, dim=1).cpu().numpy()

    cm = confusion_matrix(labels, all_preds)
    print(f"  混淆矩阵:")
    print(f"             预测 domain  预测 wiki")
    print(f"  真实 domain   {cm[0,0]:5d}       {cm[0,1]:5d}")
    print(f"  真实 wiki     {cm[1,0]:5d}       {cm[1,1]:5d}")

    # 校准前（raw logits）的置信度统计
    correct_mask = all_preds == labels
    raw_confidence_before = all_confidences[correct_mask].mean()
    print(f"\n  [校准前] 正确样本平均置信度: {raw_confidence_before:.4f}")
    print(f"  [校准前] 错误样本平均置信度: {all_confidences[~correct_mask].mean():.4f}")

    # ============ Post-hoc Temperature Calibration ============
    print("\n[温度校准] 在验证集上优化温度参数...")
    # 提取验证集的 logits 和 labels
    model.eval()
    with torch.no_grad():
        val_logits_list, val_labels_list = [], []
        for emb, lbl in val_loader:
            emb = emb.to(device)
            val_logits_list.append(model(emb).cpu())
            val_labels_list.append(lbl.cpu())
        val_logits_all = torch.cat(val_logits_list, dim=0)
        val_labels_all = torch.cat(val_labels_list, dim=0)

    # 优化温度（仅优化单个标量）
    temperature = nn.Parameter(torch.tensor(1.0))
    temp_optimizer = optim.LBFGS([temperature], lr=0.1, max_iter=50)

    def temperature_eval():
        temp_optimizer.zero_grad()
        scaled_logits = val_logits_all / temperature
        loss = nn.CrossEntropyLoss()(scaled_logits, val_labels_all)
        loss.backward()
        return loss

    temp_optimizer.step(temperature_eval)
    optimal_temp = float(temperature.item())
    print(f"  -> 最佳温度: {optimal_temp:.4f}")

    # 校准后置信度评估
    with torch.no_grad():
        calibrated_probs = torch.softmax(all_logits / optimal_temp, dim=1)
        calibrated_confidences = torch.max(calibrated_probs, dim=1).values.cpu().numpy()

    calibrated_mean = calibrated_confidences[correct_mask].mean()
    print(f"  [校准后] 正确样本平均置信度: {calibrated_mean:.4f}")
    print(f"  [校准后] 错误样本平均置信度: {calibrated_confidences[~correct_mask].mean():.4f}")

    threshold = args.confidence_threshold
    fallback_mask = calibrated_confidences < threshold
    fallback_ratio = fallback_mask.sum() / len(labels) * 100
    print(f"\n  [校准后] 置信度 < {threshold} (需 fallback): {fallback_mask.sum()} 条 ({fallback_ratio:.1f}%)")
    print(f"  [校准后] 置信度 >= {threshold} (直接路由): {len(labels) - fallback_mask.sum()} 条 ({100 - fallback_ratio:.1f}%)")

    # 7. 导出模型（权重 + 温度参数）
    os.makedirs(args.output_dir, exist_ok=True)
    head_path = os.path.join(args.output_dir, "classifier_head.pt")

    # 合并权重和温度到同一个 checkpoint
    save_dict = best_state.copy()
    save_dict["temperature"] = torch.tensor(optimal_temp)
    torch.save(save_dict, head_path)
    print(f"\n  分类头+温度已保存: {head_path} ({os.path.getsize(head_path)/1024:.1f} KB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str,
                        default=os.path.join(PROJECT_ROOT, "classifier", "data", "training_data.jsonl"))
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "classifier", "checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--encode_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early_stop", type=int, default=5)
    parser.add_argument("--confidence_threshold", type=float, default=0.85)
    args = parser.parse_args()

    train(args)

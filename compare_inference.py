# compare_inference.py
import os
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from utils import load_bert_tiny_for_classification, load_imdb_dataset

# ==============================
# 配置
# ==============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ORIGINAL_MODEL_DIR = "./cache/model"
FINETUNED_MODEL_DIR = "./cache/imdb_finetuned"
MAX_LENGTH = 256
BATCH_SIZE = 32
NUM_SAMPLES = 100  # 为快速演示，只评估前 100 条测试样本；设为 None 则全量


# ==============================
# 数据预处理函数
# ==============================
def tokenize_batch(batch, tokenizer):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )


# ==============================
# 推理函数
# ==============================
def evaluate_model(model, tokenizer, dataset, device, num_samples=None):
    """对给定模型和数据集进行评估，返回预测、标签、概率"""
    model.to(device)
    model.eval()

    # 截取部分样本（可选）
    if num_samples is not None:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    # Tokenize
    dataset = dataset.map(
        lambda x: tokenize_batch(x, tokenizer), batched=True, remove_columns=["text"]
    )
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].numpy()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs)

    return all_labels, all_preds, all_probs


# ==============================
# 主函数
# ==============================
def main():
    print(f"🖥️  设备: {DEVICE}\n")

    # 1. 加载 IMDb 测试集
    print("📂 加载 IMDb 测试集...")
    imdb_dataset = load_imdb_dataset()
    test_dataset = imdb_dataset["test"]

    # 2. 加载原始模型（未微调）
    print("\n📥 加载原始 BERT-Tiny（未微调）...")
    print("⚠️  注意：该模型的分类头（classifier）是随机初始化的，未经 IMDb 数据训练。")
    tokenizer_orig, model_orig = load_bert_tiny_for_classification(num_labels=2)
    # 注意：原始模型未在 IMDb 上训练，分类头是随机初始化的！

    # 3. 加载微调模型
    if not os.path.exists(FINETUNED_MODEL_DIR):
        raise FileNotFoundError(
            f"未找到微调模型！请先运行 train_imdb.py\n"
            f"期望路径: {FINETUNED_MODEL_DIR}"
        )
    print("\n📥 加载微调后的 BERT-Tiny...")
    tokenizer_ft = tokenizer_orig  # tokenizer 相同
    from transformers import BertForSequenceClassification

    model_ft = BertForSequenceClassification.from_pretrained(FINETUNED_MODEL_DIR)

    # 4. 评估两个模型
    print(f"\n🔍 评估中（样本数: {NUM_SAMPLES or '全部'}）...")
    labels, preds_orig, probs_orig = evaluate_model(
        model_orig, tokenizer_orig, test_dataset, DEVICE, NUM_SAMPLES
    )
    _, preds_ft, probs_ft = evaluate_model(
        model_ft, tokenizer_ft, test_dataset, DEVICE, NUM_SAMPLES
    )
    print("\n🔍 预测分布检查:")
    print(f"  真实标签: {sum(labels)} 正面 / {len(labels)} 总数")
    print(f"  原始模型: {sum(preds_orig)} 正面 / {len(preds_orig)} 总数")
    print(f"  微调模型: {sum(preds_ft)} 正面 / {len(preds_ft)} 总数")

    # 5. 计算指标
    acc_orig = accuracy_score(labels, preds_orig)
    f1_orig = f1_score(labels, preds_orig, average="macro")  # 👈 修改这里
    acc_ft = accuracy_score(labels, preds_ft)
    f1_ft = f1_score(labels, preds_ft, average="macro")  # 👈 修改这里

    # 6. 输出结果
    print("\n" + "=" * 60)
    print("📊 模型性能对比（IMDb 测试集）")
    print("=" * 60)
    print(f"{'模型':<20} | {'准确率 (Acc)':<12} | {'F1 分数':<10}")
    print("-" * 60)
    print(f"{'原始 BERT-Tiny':<20} | {acc_orig:<12.2%} | {f1_orig:<10.2%}")
    print(f"{'微调 BERT-Tiny':<20} | {acc_ft:<12.2%} | {f1_ft:<10.2%}")
    print("=" * 60)

    # 7. 展示几个预测示例
    print("\n🔍 预测示例（真实标签 → 原始 vs 微调）:")
    test_texts = test_dataset[:10]["text"]
    for i in range(5):
        text = test_texts[i][:80] + "..." if len(test_texts[i]) > 80 else test_texts[i]
        true_label = "正面" if labels[i] == 1 else "负面"
        pred_orig = "正面" if preds_orig[i] == 1 else "负面"
        pred_ft = "正面" if preds_ft[i] == 1 else "负面"
        conf_orig = probs_orig[i][preds_orig[i]]
        conf_ft = probs_ft[i][preds_ft[i]]
        print(f"\n文本: {text}")
        print(f"真实: {true_label}")
        print(f"原始 → {pred_orig} (置信度: {conf_orig:.2f})")
        print(f"微调 → {pred_ft} (置信度: {conf_ft:.2f})")

    # 8. 保存完整结果（可选）
    # 可扩展：保存到 CSV 或绘制混淆矩阵


if __name__ == "__main__":
    main()

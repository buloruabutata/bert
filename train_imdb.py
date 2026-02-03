# train_imdb.py
import os
import time  # 👈 新增：用于计时
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score
from utils import load_bert_tiny_for_classification, load_imdb_dataset

# ==============================
# 超参数
# ==============================
MAX_LENGTH = 256
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DIR = "./cache/imdb_finetuned"

os.makedirs(CACHE_DIR, exist_ok=True)


# ==============================
# 数据预处理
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
# 训练循环
# ==============================
def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


# ==============================
# 评估函数
# ==============================
def evaluate(model, dataloader, device):
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)

            preds.extend(predictions.cpu().numpy())
            refs.extend(labels.cpu().numpy())
    acc = accuracy_score(refs, preds)
    return acc


# ==============================
# 主函数
# ==============================
def main():
    print(f"🖥️  使用设备: {DEVICE}")

    # 1. 加载模型和 tokenizer
    tokenizer, model = load_bert_tiny_for_classification(num_labels=2)
    model.to(DEVICE)

    # 2. 加载 IMDb 数据集
    dataset = load_imdb_dataset()
    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    # 3. Tokenize 数据集
    print("🔤 正在 tokenize 数据集...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_batch(x, tokenizer), batched=True, remove_columns=["text"]
    )
    test_dataset = test_dataset.map(
        lambda x: tokenize_batch(x, tokenizer), batched=True, remove_columns=["text"]
    )

    # 4. 创建 DataLoader
    train_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )
    test_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "label"]
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 5. 优化器 & 学习率调度
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # 6. 训练
    print("\n🚀 开始微调 BERT-Tiny on IMDb...")
    best_acc = 0
    for epoch in range(EPOCHS):
        # ⏱️ 开始计时
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        val_acc = evaluate(model, test_loader, DEVICE)

        # ⏱️ 结束计时
        elapsed_time = time.time() - start_time
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)
        time_str = f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Time: {time_str}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            model.save_pretrained(CACHE_DIR)
            tokenizer.save_pretrained(CACHE_DIR)
            print(f"✨ 保存最佳模型到 {CACHE_DIR} (Acc: {best_acc:.4f})")

    print(f"\n✅ 微调完成！最佳验证准确率: {best_acc:.2%}")


if __name__ == "__main__":
    main()

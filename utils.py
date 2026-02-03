# utils.py
import os
import torch
from pathlib import Path
from transformers import BertTokenizer, BertModel, BertForSequenceClassification
from datasets import load_dataset

# ==============================
# 配置路径
# ==============================
LOCAL_MODEL_DIR = "./cache/model"
LOCAL_DATASET_DIR = "./cache/dataset"
HF_MODEL_NAME = "prajjwal1/bert-tiny"


# ==============================
# 模型加载函数
# ==============================
def load_bert_tiny_base():
    """加载基础 BERT-Tiny 模型 (BertModel)，用于 embedding 提取"""
    if os.path.exists(LOCAL_MODEL_DIR):
        print(f"✅ 从本地加载 BERT-Tiny (base): {LOCAL_MODEL_DIR}")
        tokenizer = BertTokenizer.from_pretrained(LOCAL_MODEL_DIR)
        model = BertModel.from_pretrained(LOCAL_MODEL_DIR)
    else:
        print(f"📥 本地未找到模型，从 Hugging Face 下载: {HF_MODEL_NAME}")
        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
        tokenizer = BertTokenizer.from_pretrained(
            HF_MODEL_NAME, cache_dir=LOCAL_MODEL_DIR
        )
        model = BertModel.from_pretrained(HF_MODEL_NAME, cache_dir=LOCAL_MODEL_DIR)
        tokenizer.save_pretrained(LOCAL_MODEL_DIR)
        model.save_pretrained(LOCAL_MODEL_DIR)
        print(f"💾 模型已缓存到: {LOCAL_MODEL_DIR}")
    return tokenizer, model


def load_bert_tiny_for_classification(num_labels=2):
    """加载用于分类的 BERT-Tiny 模型 (BertForSequenceClassifcation)"""
    if os.path.exists(LOCAL_MODEL_DIR):
        print(f"✅ 从本地加载 BERT-Tiny (classification): {LOCAL_MODEL_DIR}")
        tokenizer = BertTokenizer.from_pretrained(LOCAL_MODEL_DIR)
        model = BertForSequenceClassification.from_pretrained(
            LOCAL_MODEL_DIR, num_labels=num_labels
        )
    else:
        print(f"📥 本地未找到模型，从 Hugging Face 下载: {HF_MODEL_NAME}")
        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
        tokenizer = BertTokenizer.from_pretrained(
            HF_MODEL_NAME, cache_dir=LOCAL_MODEL_DIR
        )
        model = BertForSequenceClassification.from_pretrained(
            HF_MODEL_NAME, num_labels=num_labels, cache_dir=LOCAL_MODEL_DIR
        )
        tokenizer.save_pretrained(LOCAL_MODEL_DIR)
        model.save_pretrained(LOCAL_MODEL_DIR)
        print(f"💾 模型已缓存到: {LOCAL_MODEL_DIR}")
    return tokenizer, model


# ==============================
# 单次推理函数（基于 BertModel）
# ==============================
def get_embedding(text, tokenizer, model, device="cpu"):
    """输入文本，返回 [CLS] 向量 (numpy array)"""
    inputs = tokenizer(
        text, return_tensors="pt", padding=True, truncation=True, max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
    cls_emb = outputs.last_hidden_state[:, 0, :]  # [1, 128]
    return cls_emb.cpu().numpy().flatten()  # shape: (128,)


# ==============================
# IMDb 数据集加载函数
# ==============================
def load_imdb_dataset():
    """加载 IMDb 数据集，自动缓存到本地"""
    imdb_path = Path(LOCAL_DATASET_DIR) / "imdb"

    if not imdb_path.exists():
        print("📥 本地未找到 IMDb 数据集，正在下载...")
        dataset = load_dataset("imdb", cache_dir=LOCAL_DATASET_DIR)
        dataset.save_to_disk(str(imdb_path))
        print(f"💾 IMDb 数据集已缓存到: {imdb_path}")
    else:
        print(f"✅ 从本地加载 IMDb 数据集: {imdb_path}")
        from datasets import DatasetDict

        dataset = DatasetDict.load_from_disk(str(imdb_path))

    # IMDb 标签: 0=negative, 1=positive
    return dataset

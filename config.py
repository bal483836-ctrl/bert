import os
import torch

# ================= 基础路径配置 =================
BASE_DIR = "/root/autodl-tmp/MedNER_Project"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= 模型配置 (已切换为标准 BERT) =================
# 1. LLM
LLM_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
LLM_MODEL_PATH = os.path.join(MODEL_DIR, "Qwen2.5-7B-Instruct")

# 2. Embedding
EMBEDDING_MODEL_ID = "BAAI/bge-large-zh-v1.5"
EMBEDDING_MODEL_PATH = os.path.join(MODEL_DIR, "bge-large-zh-v1.5")

# 3. BERT (Standard BERT-Base-Chinese)
# 修改点：从 MacBERT 改回 Google 中文 BERT
BERT_MODEL_ID = "bert-base-chinese" 
BERT_MODEL_PATH = os.path.join(MODEL_DIR, "bert-base-chinese")

# ================= 数据文件路径 =================
CMEEE_FILE = os.path.join(DATA_DIR, "cmeee.json")
DICT_FILE = os.path.join(DATA_DIR, "entities_dict.txt")
KG_FILE = os.path.join(DATA_DIR, "triples.txt")

# ================= 核心参数 =================
COSINE_SIMILARITY_THRESHOLD = 0.65 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
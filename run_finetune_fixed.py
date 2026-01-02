import os
import json
import torch
import torch.nn as nn
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForTokenClassification
)
import config

# === 1. 自定义 Trainer：实现加权 Loss ===
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 将计算好的权重传给 Trainer，并转到 GPU
        self.class_weights = torch.tensor(class_weights).to(config.DEVICE)
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # 使用带权重的 CrossEntropyLoss
        # 这里的 weight 参数就是让模型“重视”稀有类别的关键
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Flatten 操作，将 batch 展平以便计算 token 级别的 loss
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

def load(path):
    with open(path, 'r', encoding='utf-8') as f: return json.load(f)

def get_label_info(data):
    """
    统计标签频率，并计算反向权重
    """
    print("正在统计标签分布以计算权重...")
    label_counts = {}
    total_tags = 0
    
    for item in data:
        tags = item.get('ner_tags') or item.get('labels')
        if tags:
            for t in tags:
                label_counts[t] = label_counts.get(t, 0) + 1
                total_tags += 1
            
    # 排序标签
    sorted_labels = sorted(list(label_counts.keys()))
    if "O" in sorted_labels:
        sorted_labels.remove("O")
        sorted_labels = ["O"] + sorted_labels
    
    # === 核心：计算权重 ===
    # 公式：Weight = 总数 / (类别数 * 该类别的数量)
    # 效果：数量越少，权重越大
    weights = []
    num_classes = len(sorted_labels)
    
    for l in sorted_labels:
        count = label_counts.get(l, 0)
        if count > 0:
            w = total_tags / (num_classes * count)
        else:
            w = 1.0
            
        # 截断与微调：
        # 1. 限制最大权重为 10，防止某些极罕见词导致梯度爆炸
        w = min(w, 10.0)
        # 2. 人为降低 'O' (非实体) 的权重，因为它太多了
        if l == 'O': 
            w = 0.5 
            
        weights.append(w)
        
    print(f"✅ 权重计算完成 (共 {num_classes} 类)")
    # 打印前5个看看
    for l, w in zip(sorted_labels[:5], weights[:5]):
        print(f"   类别 [{l}]: 权重 {w:.4f}")
        
    return sorted_labels, weights

def process_data(data, label2id):
    fmt = []
    for item in data:
        txt = item.get('text', '') or item.get('sentence', '')
        tags = item.get('ner_tags') or item.get('labels')
        if not txt or not tags or len(txt) != len(tags): continue
        
        # 转 ID
        tag_ids = [label2id.get(t, 0) for t in tags]
        fmt.append({"tokens": list(txt), "ner_tags": tag_ids})
    return fmt

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # 简单计算准确率 (Evaluation 主要还是看 evaluate_macbert.py)
    true_predictions = [
        [p for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [l for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    correct = sum([1 for preds, labs in zip(true_predictions, true_labels) for p, l in zip(preds, labs) if p == l])
    total = sum([len(l) for l in true_labels])
    return {"accuracy": correct / total if total > 0 else 0}

def main():
    print("=== [Step 6] MacBERT 训练 (仅算法加权版) ===")
    
    # 1. 直接加载原始训练集 (不使用 aug 数据)
    train_path = os.path.join(config.DATA_DIR, "train.json")
    print(f"读取训练集: {train_path}")
    train_raw = load(train_path)
    dev_raw = load(os.path.join(config.DATA_DIR, "dev.json"))
    
    # 2. 计算权重
    label_list, class_weights = get_label_info(train_raw)
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for i, l in enumerate(label_list)}
    
    train_d = process_data(train_raw, label2id)
    dev_d = process_data(dev_raw, label2id)
    
    # 3. 加载模型
    tokenizer = AutoTokenizer.from_pretrained(config.BERT_MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(
        config.BERT_MODEL_PATH, 
        num_labels=len(label_list), 
        label2id=label2id, 
        id2label=id2label
    )
    
    def align(ex):
        tokenized = tokenizer(ex["tokens"], truncation=True, is_split_into_words=True, max_length=256)
        lbs = []
        for i, l in enumerate(ex["ner_tags"]):
            w_ids = tokenized.word_ids(batch_index=i)
            prev = None
            l_ids = []
            for w in w_ids:
                if w is None or w == prev: l_ids.append(-100)
                else: l_ids.append(l[w])
                prev = w
            lbs.append(l_ids)
        tokenized["labels"] = lbs
        return tokenized

    # 4. 训练参数
    args = TrainingArguments(
        output_dir=os.path.join(config.OUTPUT_DIR, "bert_ckpt"),
        eval_strategy="epoch", 
        save_strategy="epoch",
        learning_rate=1e-5,
        per_device_train_batch_size=16, 
        num_train_epochs=8,  # 8轮足够收敛
        fp16=True, 
        save_total_limit=1, 
        logging_steps=50,
        report_to="none"
    )
    
    # 5. 使用 WeightedTrainer
    trainer = WeightedTrainer(
        class_weights=class_weights, # 传入计算好的权重
        model=model, 
        args=args,
        train_dataset=Dataset.from_list(train_d).map(align, batched=True),
        eval_dataset=Dataset.from_list(dev_d).map(align, batched=True),
        data_collator=DataCollatorForTokenClassification(tokenizer),
        tokenizer=tokenizer, 
        compute_metrics=compute_metrics
    )
    
    print("🚀 开始训练...")
    trainer.train()
    trainer.save_model(os.path.join(config.MODEL_DIR, "bert_ner_final"))
    print("✅ 训练完成！")

if __name__ == "__main__": main()

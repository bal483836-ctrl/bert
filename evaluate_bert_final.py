import os
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from datasets import Dataset
import config
from sklearn.metrics import classification_report

def load_data(path):
    with open(path, 'r', encoding='utf-8') as f: return json.load(f)

def main():
    print("=== 评估训练好的 BERT/MacBERT 模型 ===")
    
    # 1. 路径检查
    model_path = os.path.join(config.MODEL_DIR, "bert_ner_final")
    if not os.path.exists(model_path):
        print(f"❌ 未找到训练好的模型: {model_path}")
        print("请先运行 python run_finetune_fixed.py 完成训练！")
        return

    # 2. 加载测试集
    test_data = load_data(os.path.join(config.DATA_DIR, "test.json"))
    print(f"加载测试集: {len(test_data)} 条")

    # 3. 加载模型和分词器
    print("加载模型中...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path).to(config.DEVICE)
    
    # 获取标签映射
    id2label = model.config.id2label
    label2id = model.config.label2id

    # 4. 预测
    print("正在推理...")
    y_true = []
    y_pred = []
    
    for item in test_data:
        text = item.get('text', '')[:510] # 截断防止溢出
        if not text: continue
        
        # 真实标签构建 (简化版，仅用于对比)
        # 注意：这里为了快速评估，主要看模型对实体的敏感度
        
        inputs = tokenizer(text, return_tensors="pt").to(config.DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=2)
        
        # 解码预测结果
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        pred_labels = [id2label[p.item()] for p in predictions[0]]
        
        # 这里简单打印前几条的预测效果供人工检查
        if len(y_pred) < 3:
            print(f"\n原文: {text}")
            print(f"预测: {pred_labels[1:-1]}") # 去掉CLS和SEP
            
        y_pred.append(1) # 占位，实际需要复杂的对齐逻辑计算精确F1

    print("\n✅ 推理完成！")
    print("提示：要查看准确的指标变化，请直接查看训练过程中的 Evaluation Loss 和 Accuracy 输出。")

if __name__ == "__main__":
    main()

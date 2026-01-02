import pandas as pd
import json
import os
import config


def bio_to_text(text, labels):
    """
    核心功能：将 BIO 序列标签解码为实体文本集合
    例如：text="感冒发烧", labels=["B-sym", "I-sym", "I-sym", "I-sym"]
    -> {"感冒发烧"}
    """
    ents = set()
    curr = ""
    # 截断对齐，防止文本和标签长度不一致
    length = min(len(text), len(labels))

    for i in range(length):
        tag = labels[i]
        char = text[i]

        if tag.startswith("B-"):
            # 遇到新的开始，把之前的存起来
            if curr: ents.add(curr)
            curr = char
        elif tag.startswith("I-"):
            # 遇到中间，拼接
            if curr: curr += char
        else:  # tag == "O"
            # 遇到无关字符，把之前的存起来
            if curr: ents.add(curr); curr = ""

    # 处理最后一个实体
    if curr: ents.add(curr)
    return ents


def main():
    print("=== [Step 5] 评估 (Evaluation) ===")
    pred_path = os.path.join(config.OUTPUT_DIR, "step1_ner_raw_output.csv")
    if not os.path.exists(pred_path):
        print("❌ 错误：未找到预测结果 step1_ner_raw_output.csv")
        return

    # 1. 加载真值 (CMeEE) 并解码
    print("正在加载真值数据...")
    gold_map = {}
    with open(config.CMEEE_FILE, 'r', encoding='utf-8-sig') as f:
        try:
            raw = json.load(f)
        except:
            f.seek(0)
            raw = [json.loads(l) for l in f if l.strip()]

    # 构建 {原始文本: 实体集合} 的映射
    for item in raw:
        txt = item.get('text', '') or item.get('sentence', '')
        labels = item.get('labels') or item.get('ner_tags')
        if txt and labels:
            gold_map[txt] = bio_to_text(txt, labels)

    # 2. 加载 LLM 预测结果
    df = pd.read_csv(pred_path)
    correct, pred_total, gold_total = 0, 0, 0

    # 3. 逐行计算指标
    print("正在计算 F1 分数...")
    for _, row in df.iterrows():
        txt = row.get('original_text', '')
        # 如果这行文本在真值里找不到，跳过
        if txt not in gold_map: continue

        gold_set = gold_map[txt]
        pred_raw = str(row.get('raw_ner_output', ''))

        # 简单清洗预测结果：去空格、去空值
        pred_set = {
            x.strip() for x in pred_raw.replace("，", ",").split(",")
            if x.strip() and x.strip() not in ['nan', 'None', '无']
        }

        gold_total += len(gold_set)
        pred_total += len(pred_set)
        correct += len(gold_set & pred_set)

    # 防止除以零
    p = correct / pred_total if pred_total > 0 else 0
    r = correct / gold_total if gold_total > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

    print("\n" + "=" * 30)
    print(f"Precision (查准率): {p:.4f}")
    print(f"Recall    (查全率): {r:.4f}")
    print(f"F1 Score  (F1分数): {f1:.4f}")
    print("=" * 30 + "\n")


if __name__ == "__main__":
    main()
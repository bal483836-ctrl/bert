import json
import os
import pandas as pd
from tqdm import tqdm
import config
from helper_functions import load_qwen_model, get_qwen_response


def main():
    print("=== [Step 1] LLM 实体抽取 (Extraction) ===")
    if not os.path.exists(config.CMEEE_FILE):
        print(f"❌ 错误：未找到数据文件 {config.CMEEE_FILE}")
        return

    # 1. 加载数据 (兼容标准列表和JSONL格式)
    print(f"正在读取数据: {config.CMEEE_FILE}")
    with open(config.CMEEE_FILE, 'r', encoding='utf-8-sig') as f:
        try:
            data = json.load(f)
        except:
            f.seek(0)
            data = [json.loads(l) for l in f if l.strip()]

    # 2. 加载 Qwen 模型
    model, tokenizer = load_qwen_model()
    results = []

    print(f"正在处理 {len(data)} 条数据...")
    # 使用 tqdm 显示进度条
    for item in tqdm(data, desc="Extracting"):
        text = item.get('text', '') or item.get('sentence', '')
        if not text: continue

        # 提示词：强制要求只输出实体，用逗号分隔，不要废话
        prompt = f"""请提取中文医疗文本中的【医疗实体】（如疾病、症状、药物、身体部位、诊疗手段等）。
要求：仅输出实体名称，用英文逗号 ',' 分隔。不要输出任何解释性文字。
文本：{text}
实体："""

        try:
            # 调用推理函数
            res = get_qwen_response(model, tokenizer, prompt)
            results.append({"original_text": text, "raw_ner_output": res})
        except Exception as e:
            print(f"Error: {e}")
            results.append({"original_text": text, "raw_ner_output": ""})

    # 3. 保存结果
    out_path = os.path.join(config.OUTPUT_DIR, "step1_ner_raw_output.csv")
    pd.DataFrame(results).to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"✅ Step 1 完成，结果已保存至: {out_path}")


if __name__ == "__main__":
    main()
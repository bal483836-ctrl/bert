import pandas as pd
import os
import config
from tqdm import tqdm
from helper_functions import load_qwen_model, get_qwen_response


def main():
    print("=== [Step 3] 状态断言 (Assertion) ===")
    # 读取 Step 2 过滤后的结果
    input_path = os.path.join(config.OUTPUT_DIR, "step2_ner_filtered.csv")
    if not os.path.exists(input_path):
        print("❌ 错误：未找到 Step 2 输出文件")
        return

    df = pd.read_csv(input_path)

    # 再次加载 Qwen
    model, tokenizer = load_qwen_model()

    results = []
    print("正在进行状态断言...")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Assertion Check"):
        text = row.get('original_text', '')
        ents = str(row.get('filtered_entities', ''))

        # 如果没有实体，直接跳过
        if not ents or ents == 'nan':
            results.append({"original_text": text, "filtered_entities": "", "assertion_output": ""})
            continue

        # 构造提示词
        prompt = f"""基于以下文本，判断实体 '{ents}' 的存在状态。
状态定义：
- Present: 明确存在、发生或阳性。
- Absent: 明确不存在、未发生或阴性（如“无...”、“否认...”）。
- Possible: 怀疑、可能、待排查。

文本：{text}
请严格按以下格式输出（每行一个）：
实体:状态"""

        try:
            res = get_qwen_response(model, tokenizer, prompt)
        except:
            res = "Error"

        results.append({
            "original_text": text,
            "filtered_entities": ents,
            "assertion_output": res
        })

    out_path = os.path.join(config.OUTPUT_DIR, "step3_assertion_results.csv")
    pd.DataFrame(results).to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"✅ Step 3 完成，结果已保存至: {out_path}")


if __name__ == "__main__":
    main()
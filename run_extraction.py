import pandas as pd
import os
import config

# ================= 配置 =================
# 输入：Step 1 的结果
INPUT_FILE = os.path.join(config.OUTPUT_DIR, "step1_ner_raw_output.csv")
# 输出：带上下文的结果
OUTPUT_FILE = os.path.join(config.OUTPUT_DIR, "ner_context_extracted.csv")

WINDOW_SIZE = 50  # 上下文窗口大小（前后各取50字）


# =======================================

def extract_context(text, target_word, window=WINDOW_SIZE):
    """
    在 text 中查找 target_word，并截取前后 window 长度的文本
    """
    if not isinstance(text, str) or not isinstance(target_word, str):
        return ""

    start_idx = text.find(target_word)
    if start_idx == -1:
        # 如果找不到（可能是LLM幻觉或格式问题），尝试模糊匹配或返回空
        return ""

    end_idx = start_idx + len(target_word)
    text_len = len(text)

    # 计算截取范围
    ctx_start = max(0, start_idx - window)
    ctx_end = min(text_len, end_idx + window)

    context = text[ctx_start:ctx_end]
    return context


def run_extraction():
    print("=== [Optional Step] 上下文抽取 (Context Extraction) ===")

    if not os.path.exists(INPUT_FILE):
        print(f"❌ 未找到 Step 1 输出文件: {INPUT_FILE}")
        return

    print(f"读取文件: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    contexts = []
    targets = []

    # 自动探测列名
    text_col = 'original_text'
    # Step 1 输出的是 raw_ner_output (逗号分隔的字符串)，我们需要把它拆开成单行
    # 这里我们做一个简单的处理：只取第一个实体做演示，或者你需要将数据“炸开” (explode)

    # 为了实用性，我们把 Step 1 的数据展开：一行文本 -> 多行（每个实体一行）
    expanded_rows = []

    print("正在处理上下文...")
    for _, row in df.iterrows():
        text = row.get(text_col, '')
        raw_output = str(row.get('raw_ner_output', ''))

        # 清洗并拆分实体
        entities = [x.strip() for x in raw_output.replace("，", ",").split(",") if x.strip() and x.strip() != 'nan']

        for ent in entities:
            ctx = extract_context(text, ent)
            if ctx:  # 只有找到上下文才保存
                expanded_rows.append({
                    "original_text": text,
                    "target_entity": ent,
                    "context_window": ctx
                })

    if not expanded_rows:
        print("⚠️ 未提取到任何有效上下文。")
        return

    # 保存新的 DataFrame
    new_df = pd.DataFrame(expanded_rows)
    new_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

    print(f"✅ 上下文抽取完成！")
    print(f"共生成 {len(new_df)} 条数据，已保存至: {OUTPUT_FILE}")
    print("样例预览:")
    print(new_df[['target_entity', 'context_window']].head(3))


if __name__ == "__main__":
    run_extraction()
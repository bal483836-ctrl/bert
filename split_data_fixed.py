import os
import json
import random
import glob
import config


def main():
    print("=== [Step 0] 数据拆分与去重 (Data Split) ===")
    random.seed(42)  # 固定种子

    # 扫描目录下所有可能的 json 文件
    patterns = ["cmeee.json", "cmeee*.json", "raw*.json"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(config.DATA_DIR, p)))

    if not files:
        print("❌ 错误：未找到 cmeee.json 或类似数据文件")
        return

    data = []
    seen = set()  # 用于去重

    for f_path in files:
        # 跳过已经生成的拆分文件，防止重复读取
        if "train" in f_path or "dev" in f_path or "test" in f_path:
            continue

        print(f"--> 读取文件: {f_path}")
        with open(f_path, 'r', encoding='utf-8-sig') as f:
            try:
                # 尝试一次性读取列表
                raw = json.load(f)
                if not isinstance(raw, list): raw = [raw]
            except:
                # 失败则回退到逐行读取 (JSONL)
                f.seek(0)
                raw = [json.loads(line) for line in f if line.strip()]

        # 去重逻辑
        for item in raw:
            txt = item.get('text') or item.get('sentence')
            if txt and txt not in seen:
                seen.add(txt)
                data.append(item)

    print(f"--> 加载有效去重数据: {len(data)} 条")
    random.shuffle(data)  # 打乱顺序

    # 8:1:1 拆分
    train_end = int(len(data) * 0.8)
    dev_end = int(len(data) * 0.9)

    # 保存文件
    with open(os.path.join(config.DATA_DIR, "train.json"), 'w', encoding='utf-8') as f:
        json.dump(data[:train_end], f, ensure_ascii=False, indent=2)
    with open(os.path.join(config.DATA_DIR, "dev.json"), 'w', encoding='utf-8') as f:
        json.dump(data[train_end:dev_end], f, ensure_ascii=False, indent=2)
    with open(os.path.join(config.DATA_DIR, "test.json"), 'w', encoding='utf-8') as f:
        json.dump(data[dev_end:], f, ensure_ascii=False, indent=2)

    print("✅ 拆分完成! 生成了 train.json, dev.json, test.json")


if __name__ == "__main__":
    main()
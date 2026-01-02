import pandas as pd
import os
import config
from tqdm import tqdm

def load_kg():
    path = config.KG_FILE
    if not os.path.exists(path): return {}
    
    print("正在加载知识图谱...")
    kg_map = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.replace("，", ",").strip()
            if "," in line: parts = line.split(",")
            elif "\t" in line: parts = line.split("\t")
            else: parts = line.split()
                
            if len(parts) >= 2:
                k, v = parts[0], parts[-1]
                kg_map[k] = v
                kg_map[v] = k
    print(f"--> 加载了 {len(kg_map)} 条 KG 条目")
    return kg_map

def main():
    print("=== [Step 4] KG 扩展 (优化版：包含匹配) ===")
    input_path = os.path.join(config.OUTPUT_DIR, "step2_ner_filtered.csv")
    if not os.path.exists(input_path): 
        print("❌ 未找到输入文件")
        return
    
    df = pd.read_csv(input_path)
    kg = load_kg()
    
    if not kg:
        print("⚠️ KG 为空，跳过")
        return

    res = []
    count = 0
    
    print("正在进行同义词扩展...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        ents_str = str(row.get('filtered_entities', ''))
        ents = [x.strip() for x in ents_str.split(',') if x.strip()]
        
        expanded_list = []
        for e in ents:
            expanded_list.append(e)
            
            # 1. 直接匹配
            if e in kg:
                expanded_list.append(f"{e}(同义:{kg[e]})")
                count += 1
                continue
                
            # 2. 包含匹配
            for k_word in kg:
                if len(k_word) >= 2 and k_word in e:
                    expanded_list.append(f"{e}(KG推断:{kg[k_word]})")
                    count += 1
                    break
            
        res.append(", ".join(list(set(expanded_list))))
        
    df['kg_expanded_entities'] = res
    out_path = os.path.join(config.OUTPUT_DIR, "step4_kg_expanded.csv")
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"✅ 扩展完成！共触发了 {count} 次扩展。")
    print(f"结果已保存至: {out_path}")

if __name__ == "__main__": 
    main()

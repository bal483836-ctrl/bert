import pandas as pd
import os
import config
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from helper_functions import load_embedding_model, get_embeddings

def main():
    print("=== [Step 2] 相似度过滤 (修复版：带保底机制) ===")
    
    # 1. 确定输入文件
    # 优先用 Step 1.5 的上下文文件，没有则用 Step 1 的原始文件
    input_path = os.path.join(config.OUTPUT_DIR, "ner_context_extracted.csv")
    if not os.path.exists(input_path):
        input_path = os.path.join(config.OUTPUT_DIR, "step1_b_context_extracted.csv")
    if not os.path.exists(input_path):
        input_path = os.path.join(config.OUTPUT_DIR, "step1_ner_raw_output.csv")
        
    if not os.path.exists(input_path): 
        print(f"❌ 未找到任何输入文件 (step1 output)")
        return
    
    print(f"读取文件: {input_path}")
    df = pd.read_csv(input_path)
    
    # 2. 加载词典 (构建白名单 + 向量库)
    target_set = set()
    targets_list = []
    
    # === 关键修复：内置默认词典，防止用户词典为空导致全军覆没 ===
    default_dict = ["感冒", "发烧", "肺炎", "高血压", "糖尿病", "骨折", "感染", "病毒", "手术", "肿瘤"]
    
    if os.path.exists(config.DICT_FILE):
        with open(config.DICT_FILE, 'r', encoding='utf-8') as f: 
            for l in f:
                w = l.strip()
                if w:
                    target_set.add(w)
                    targets_list.append(w)
    
    if not targets_list:
        print("⚠️ 警告：entities_dict.txt 为空或不存在，使用内置默认词典进行兜底！")
        targets_list = default_dict
        for w in default_dict: target_set.add(w)

    # 3. 加载模型 & 计算词典向量
    model, tokenizer = load_embedding_model()
    
    print(f"正在计算词典向量库 ({len(targets_list)} 个词)...")
    target_embs = []
    # 分批计算防止OOM
    batch_size = 256
    for i in range(0, len(targets_list), batch_size):
        batch = targets_list[i:i+batch_size]
        target_embs.append(get_embeddings(batch, model, tokenizer))
    
    if target_embs:
        target_embs = np.concatenate(target_embs, axis=0)
    else:
        print("❌ 错误：词典向量为空，无法进行相似度计算。")
        return

    final_res = []
    
    # 自动探测列名
    col_text = 'original_text' if 'original_text' in df.columns else 'text'
    # 优先找 target_entity (Step 1.5的产物)，其次找 raw_ner_output
    col_ent = 'target_entity' if 'target_entity' in df.columns else ('raw_ner_output' if 'raw_ner_output' in df.columns else 'entities')

    print("正在过滤...")
    kept_count = 0
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        text = str(row.get(col_text, ''))
        raw_ents = str(row.get(col_ent, ''))
        
        # 清洗拆分 (兼容多种分隔符)
        ents = [x.strip() for x in raw_ents.replace("，", ",").split(",") if x.strip() and x.strip() not in ['nan', 'None', '无']]
        
        valid_ents = []
        
        for e in ents:
            # 1. 白名单直通
            if e in target_set:
                valid_ents.append(e)
                continue 
            
            # 2. 向量相似度计算
            e_emb = get_embeddings([e], model, tokenizer)
            # 计算当前实体与字典所有词的相似度，取最大值
            sims = cosine_similarity(e_emb, target_embs).max()
            
            if sims >= config.COSINE_SIMILARITY_THRESHOLD:
                valid_ents.append(e)
        
        if valid_ents:
            kept_count += 1
            final_res.append({
                "original_text": text,
                "filtered_entities": ", ".join(valid_ents)
            })
    
    # === 关键修复：防止结果为空导致 Step 3 崩溃 ===
    out_path = os.path.join(config.OUTPUT_DIR, "step2_ner_filtered.csv")
    
    if not final_res:
        print("⚠️ 警告：所有实体都被过滤掉了！生成带表头的空文件以防止后续报错。")
        # 即使没数据，也要创建一个带表头的 CSV
        pd.DataFrame(columns=["original_text", "filtered_entities"]).to_csv(out_path, index=False, encoding='utf-8-sig')
    else:
        pd.DataFrame(final_res).to_csv(out_path, index=False, encoding='utf-8-sig')
        
    print(f"✅ 过滤完成，保留了 {kept_count} 条数据，结果保存至: {out_path}")

if __name__ == "__main__": 
    main()

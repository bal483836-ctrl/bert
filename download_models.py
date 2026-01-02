import os
import shutil
import config
# 确保安装 modelscope
try:
    from modelscope.hub.snapshot_download import snapshot_download
except ImportError:
    os.system("pip install modelscope")
    from modelscope.hub.snapshot_download import snapshot_download

def download_from_modelscope(ms_id, local_target_dir):
    print(f"🚀 [魔搭] 正在下载 {ms_id} ...")
    try:
        temp_cache = os.path.join(config.BASE_DIR, "temp_ms_cache")
        # 注意：ModelScope 上 bert-base-chinese 可能需要指定具体的 model id
        # 这里使用通常兼容的 ID，如果报错可尝试 'Langboat/bert-base-chinese'
        model_path = snapshot_download(ms_id, cache_dir=temp_cache)
        
        if os.path.exists(local_target_dir):
            shutil.rmtree(local_target_dir)
        shutil.move(model_path, local_target_dir)
        
        shutil.rmtree(temp_cache)
        print(f"✅ 下载完成: {local_target_dir}")
    except Exception as e:
        print(f"❌ 下载失败: {e}")

def download_all_models():
    print("=== 启动 ModelScope 极速下载 ===")
    
    # 1. Qwen
    if os.path.exists(os.path.join(config.LLM_MODEL_PATH, "config.json")):
         print(f"✅ Qwen 模型完整，跳过。")
    else:
         download_from_modelscope("Qwen/Qwen2.5-7B-Instruct", config.LLM_MODEL_PATH)

    # 2. Embedding
    if os.path.exists(os.path.join(config.EMBEDDING_MODEL_PATH, "config.json")):
         print(f"✅ Embedding 模型完整，跳过。")
    else:
         download_from_modelscope("BAAI/bge-large-zh-v1.5", config.EMBEDDING_MODEL_PATH)

    # 3. BERT (Standard)
    # 修改点：下载 bert-base-chinese
    if os.path.exists(os.path.join(config.BERT_MODEL_PATH, "config.json")):
         print(f"✅ BERT 模型完整，跳过。")
    else:
         # ModelScope 镜像源通常使用这个 ID
         download_from_modelscope("bert-base-chinese", config.BERT_MODEL_PATH)
    
    print("\n🎉 模型准备完毕！")

if __name__ == "__main__":
    download_all_models()
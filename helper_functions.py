import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
import config


def load_qwen_model():
    """加载 Qwen 大语言模型"""
    print(f"Loading Qwen from {config.LLM_MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_PATH, trust_remote_code=True)
    # 使用 float16 精度加载以节省显存
    model = AutoModelForCausalLM.from_pretrained(
        config.LLM_MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    return model, tokenizer


def load_embedding_model():
    """加载 Embedding 向量模型"""
    print(f"Loading Embedding Model from {config.EMBEDDING_MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL_PATH)
    model = AutoModel.from_pretrained(config.EMBEDDING_MODEL_PATH).to(config.DEVICE)
    model.eval()  # 切换到评估模式
    return model, tokenizer


def get_qwen_response(model, tokenizer, content, system_prompt="你是一个医疗AI助手。"):
    """通用 Qwen 推理函数"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content}
    ]
    # 应用聊天模板
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.1,  # 低温，保证输出稳定
            top_p=0.9
        )
    # 只解码新生成的部分
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in
                     zip(model_inputs.input_ids, generated_ids)]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def get_embeddings(text_list, model, tokenizer, batch_size=32):
    """批量计算文本向量"""
    all_embeddings = []
    # 分批处理防止显存溢出
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        inp = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to(config.DEVICE)
        with torch.no_grad():
            out = model(**inp)
            # 取 [CLS] token 作为句向量
            emb = out[0][:, 0]
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            all_embeddings.append(emb.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0)
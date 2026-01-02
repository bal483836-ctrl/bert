#!/bin/bash

# 遇到错误立即停止
set -e

echo "======================================================="
echo "   🚀 MedNER 全量执行脚本 (含 Extraction)"
echo "   Start Time: $(date)"
echo "======================================================="

# 0. 自动检查并安装依赖 (防止 ModuleNotFoundError)
echo "[Init] 检查环境依赖..."
pip install huggingface_hub pandas scipy scikit-learn transformers==4.41.2 datasets accelerate sentencepiece protobuf tqdm > /dev/null 2>&1
echo "✅ 依赖检查完成。"

# 1. 下载模型
echo "-------------------------------------------------------"
echo "[Setup] 检查/下载模型文件..."
python download_models.py

# 2. 数据拆分
echo "-------------------------------------------------------"
echo "[Step 0] 数据拆分 (Data Split)..."
python split_data_fixed.py

# 3. 实体抽取 (Step 1)
echo "-------------------------------------------------------"
echo "[Step 1] LLM 实体抽取 (Extraction)..."
# 判断是否已存在结果，避免重复耗时 (如果想强制重跑，请手动删除 outputs/step1_ner_raw_output.csv)
if [ -f "outputs/step1_ner_raw_output.csv" ]; then
    echo "提示: 检测到 Step 1 结果已存在，跳过 LLM 推理以节省时间。"
    echo "      (如需重跑，请删除 outputs/step1_ner_raw_output.csv)"
else
    python run_dataset_ner.py
fi

# 4. 上下文抽取 (Step 1.5 - 新增)
echo "-------------------------------------------------------"
echo "[Step 1.5] 实体上下文抽取 (Context Extraction)..."
python run_extraction.py

# 5. 相似度过滤 (Step 2)
echo "-------------------------------------------------------"
echo "[Step 2] 相似度过滤 (Filtering)..."
python run_ner_cosine_similarity.py

# 6. 状态断言 (Step 3)
echo "-------------------------------------------------------"
echo "[Step 3] 状态断言 (Assertion)..."
python run_llm_assertion.py

# 7. KG 扩展 (Step 4)
echo "-------------------------------------------------------"
echo "[Step 4] 知识图谱扩展 (Expansion)..."
python run_cmkg_synonym_ner.py

# 8. 评估 (Step 5)
echo "-------------------------------------------------------"
echo "[Step 5] 最终评估 (Evaluation)..."
python evaluate_only.py

# 9. BERT 微调 (Step 6)
echo "-------------------------------------------------------"
echo "[Step 6] BERT 模型微调 (Fine-tuning)..."
python run_finetune_fixed.py

echo "======================================================="
echo "   🎉🎉🎉 全部流程执行完毕!"
echo "   请查看 outputs/ 目录下的所有结果文件。"
echo "======================================================="

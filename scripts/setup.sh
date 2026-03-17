#!/bin/bash
# Federated LoRA 快速开始脚本

set -e

echo "=========================================="
echo "Federated LoRA 微调 - 快速开始"
echo "=========================================="

# 检查参数
if [ "$#" -lt 2 ]; then
    echo "用法: $0 <模型名称> <数据集路径>"
    echo "示例: $0 Qwen/Qwen2.5-Coder-1.5B-Instruct nvidia/OpenCodeInstruct"
    exit 1
fi

MODEL_NAME=$1
DATASET_NAME=$2
OUTPUT_DIR="./output"

echo "配置:"
echo "  模型: $MODEL_NAME"
echo "  数据集: $DATASET_NAME"
echo "  输出: $OUTPUT_DIR"

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 检查虚拟环境
if [ ! -d "flwr_env" ]; then
    echo ""
    echo "创建虚拟环境..."
    python -m venv flwr_env
fi

echo ""
echo "激活虚拟环境..."
source flwr_env/bin/activate

# 安装依赖
echo ""
echo "安装依赖..."
pip install torch transformers peft datasets flwr accelerate psutil -q

echo ""
echo "✅ 环境准备完成!"
echo ""
echo "下一步:"
echo "  1. 编辑 scripts/run_federated_1_5b.py 配置模型和数据集"
echo "  2. 运行: python scripts/run_federated_1_5b.py"
echo "  3. 合并: python scripts/merge_lora.py"

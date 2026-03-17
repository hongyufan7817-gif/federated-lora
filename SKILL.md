---
name: federated-lora
description: 使用联邦学习 (Flower) + LoRA 技术对大语言模型进行微调。支持多客户端分布式训练、LoRA 高效微调、自动模型合并与部署。
metadata:
  version: "1.0.0"
  openclaw:
    os: ["darwin", "linux"]
---

# Federated LoRA Fine-tuning

使用联邦学习 (Flower) + LoRA 技术对大语言模型进行微调。支持多客户端分布式训练，LoRA 高效微调，以及自动模型合并与部署。

## 何时使用

当用户要求：
- "进行联邦学习微调"
- "使用 LoRA + 联邦学习训练模型"
- "帮我微调一个大模型"
- " federated learning fine-tuning"
- " federated LoRA"

## 工作流程

```
1. 环境准备 → 2. 模型下载 → 3. 数据集准备 → 4. 联邦训练 → 5. 权重合并 → 6. 模型部署（可选）
```

---

## Step 1: 环境准备

### 1.1 创建虚拟环境

```bash
# 创建并激活虚拟环境
python -m venv flwr_env
source flwr_env/bin/activate  # Linux/Mac
# 或 flwr_env\Scripts\activate  # Windows
```

### 1.2 安装依赖

```bash
pip install torch transformers peft datasets flwr accelerate
pip install psutil  # 用于内存监控
```

**注意**: 确保系统有至少 16GB 内存，推荐 24GB+。

---

## Step 2: 模型下载

### 使用 HuggingFace 清华镜像

```python
import os

# 设置镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
```

---

## Step 3: 数据集准备

推荐数据集：
- `nvidia/OpenCodeInstruct` - 代码指令数据集
- `OpenAssistant/oasst1` - 对话数据集
- 自定义数据集（需转换为 input/output 格式）

### 数据集格式

```python
# 数据集应包含 input 和 output 列
dataset = [
    {"input": "用户问题1", "output": "模型回答1"},
    {"input": "用户问题2", "output": "模型回答2"},
]
```

---

## Step 4: 联邦学习训练

### 训练脚本模板

创建 `run_federated.py`:

```python
#!/usr/bin/env python3
"""
联邦学习微调脚本
针对24GB内存系统优化
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

# ==================== 配置 ====================
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_CACHE_DIR = "./models"
DATASET_CACHE_DIR = "./datasets"
OUTPUT_DIR = "./output"

# 训练参数（针对24GB内存优化）
NUM_CLIENTS = 2       # 客户端数量
NUM_ROUNDS = 3        # 联邦学习轮数
BATCH_SIZE = 1        # 批次大小
MAX_LENGTH = 256       # 最大序列长度
LEARNING_RATE = 1e-4
GRADIENT_ACCUMULATION = 2

# LoRA 配置
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]

# ==================== 代码 ====================
# (详见项目脚本 run_federated_1_5b.py)
```

### 运行训练

```bash
python run_federated.py
```

### 训练输出

训练完成后，输出目录结构：
```
output/
├── round1_client0/
├── round1_client1/
├── round2_client0/
├── round2_client1/
└── round3_client0/
    └── checkpoint-200/    # 最终检查点
        ├── adapter_config.json
        ├── adapter_model.safetensors
        └── ...
```

---

## Step 5: 合并 LoRA 权重

训练完成后，将 LoRA 权重合并到基础模型：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_path = "./models/Qwen2.5-Coder-1.5B-Instruct"
lora_path = "./output/round3_client1/checkpoint-200"
output_path = "./merged_model"

# 加载并合并
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, lora_path)
merged_model = model.merge_and_unload()

# 保存
merged_model.save_pretrained(output_path)
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
tokenizer.save_pretrained(output_path)
```

### 合并后模型结构

```
merged_model/
├── model.safetensors   # ~3GB
├── tokenizer.json
├── tokenizer_config.json
├── config.json
└── generation_config.json
```

---

## Step 6: 模型部署（可选）

### 使用 Ollama 部署

```bash
# 1. 安装 Ollama
brew install ollama  # Mac
# 或 curl -fsSL https://ollama.com/install.sh | sh  # Linux

# 2. 导入模型
ollama create qwen2.5-coder-finetuned --file Modelfile

# 3. 运行模型
ollama run qwen2.5-coder-finetuned
```

### Modelfile 模板

```dockerfile
FROM ./merged_model
SYSTEM """你是一个有帮助的AI编程助手。"""
PARAMETER temperature 0.7
PARAMETER top_p 0.9
```

---

## 快速开始命令

```bash
# 1. 激活环境
source flwr_env/bin/activate

# 2. 下载模型
python download_model.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct

# 3. 运行训练
python run_federated.py

# 4. 合并权重
python merge_lora.py --base ./models/Qwen2.5-Coder-1.5B-Instruct \
                     --lora ./output/round3_client1/checkpoint-200 \
                     --output ./merged_model

# 5. 部署（可选）
ollama create qwen-finetuned --file Modelfile
```

---

## 故障排除

| 问题 | 解决方案 |
|------|----------|
| 内存不足 (OOM) | 减少 BATCH_SIZE=1, MAX_LENGTH=128 |
| 模型下载失败 | 使用清华镜像: HF_ENDPOINT=https://hf-mirror.com |
| 训练速度慢 | 减少 NUM_ROUNDS 或使用 GPU |
| 合并失败 | 检查 LoRA 路径是否正确 |

---

## 内存优化建议

- 24GB 内存: NUM_CLIENTS=2, BATCH_SIZE=1, MAX_LENGTH=256
- 16GB 内存: NUM_CLIENTS=1, BATCH_SIZE=1, MAX_LENGTH=128
- 使用 4-bit 量化 (BitsAndBytesConfig)

---

## 相关信息

- Flower 文档: https://flower.ai
- PEFT 文档: https://huggingface.co/docs/peft
- Qwen2.5 模型: https://huggingface.co/Qwen

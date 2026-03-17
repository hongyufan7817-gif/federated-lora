#!/usr/bin/env python3
"""
联邦学习微调脚本 - 1.5B模型优化版
针对24GB内存系统优化，使用Qwen2.5-Coder-1.5B-Instruct
"""

import os
import sys
import time
import warnings
import signal
import threading
import psutil
warnings.filterwarnings("ignore")

# ==================== 内存监控类 ====================
class MemoryMonitor:
    """监控内存使用，超过阈值时安全终止程序"""
    
    def __init__(self, memory_threshold=0.80, critical_threshold=0.85, check_interval=5):
        """
        Args:
            memory_threshold: 警告阈值（0.80表示80%）
            critical_threshold: 临界阈值，超过则终止（0.85表示85%）
            check_interval: 检查间隔（秒）
        """
        self.memory_threshold = memory_threshold
        self.critical_threshold = critical_threshold
        self.check_interval = check_interval
        self.monitoring = False
        self.monitor_thread = None
        self.max_memory_used = 0
        self.warnings_issued = 0
        
    def get_memory_usage(self):
        """获取当前内存使用率"""
        try:
            memory = psutil.virtual_memory()
            return memory.percent / 100.0  # 转换为小数
        except:
            return 0
    
    def monitor(self):
        """监控内存使用"""
        print(f"🔍 内存监控已启动 | 警告: {self.memory_threshold*100:.0f}% | 终止: {self.critical_threshold*100:.0f}%")
        
        while self.monitoring:
            try:
                usage = self.get_memory_usage()
                self.max_memory_used = max(self.max_memory_used, usage)
                
                if usage > self.critical_threshold:
                    print(f"🚨 内存使用率超过临界阈值: {usage*100:.1f}% > {self.critical_threshold*100:.0f}%")
                    print("🛑 正在安全终止程序以避免系统崩溃...")
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                
                elif usage > self.memory_threshold and self.warnings_issued < 3:
                    print(f"⚠️  内存使用率较高: {usage*100:.1f}% > {self.memory_threshold*100:.0f}%")
                    print("   💡 建议: 程序将继续运行，但请关注内存使用")
                    self.warnings_issued += 1
                
                time.sleep(self.check_interval)
            except:
                time.sleep(self.check_interval)
    
    def start(self):
        """启动内存监控"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self.monitor, daemon=True)
        self.monitor_thread.start()
    
    def stop(self):
        """停止内存监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        print(f"📊 最大内存使用率: {self.max_memory_used*100:.1f}%")

# ==================== 系统检查 ====================
print("=" * 70)
print("🤖 联邦学习微调 - 1.5B模型优化版")
print("=" * 70)

# 检查系统内存
try:
    import psutil
    total_memory = psutil.virtual_memory().total / (1024**3)  # GB
    available_memory = psutil.virtual_memory().available / (1024**3)  # GB
    print(f"📊 系统内存: {total_memory:.1f} GB 总内存 | {available_memory:.1f} GB 可用")
    
    if total_memory < 16:
        print("⚠️  警告: 系统内存较低，建议至少16GB内存")
    if available_memory < 8:
        print("⚠️  警告: 可用内存较少，请关闭其他应用程序")
        
except ImportError:
    print("⚠️  无法导入psutil，内存监控将不可用")
    print("   安装: pip install psutil")

# ==================== 关键配置 ====================
# 使用符号链接路径避免空格问题
HOME = os.path.expanduser("~")
BASE_PATH = os.path.join(HOME, "Agent1", "联邦学习")

# 模型配置 - 使用1.5B代码模型
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_SIZE_GB = 3.0  # 估计的4-bit量化大小

# 路径配置
MODEL_CACHE_DIR = os.path.join(BASE_PATH, "models")
DATASET_CACHE_DIR = os.path.join(BASE_PATH, "datasets")
OUTPUT_DIR = os.path.join(BASE_PATH, "output")

# 设置环境变量（必须在导入任何huggingface库之前）
os.environ['TRANSFORMERS_CACHE'] = MODEL_CACHE_DIR
os.environ['HF_HOME'] = MODEL_CACHE_DIR
os.environ['HF_DATASETS_CACHE'] = DATASET_CACHE_DIR
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# 关键：设置离线模式，避免任何网络连接
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

print(f"\n🎯 目标模型: {MODEL_NAME}")
print(f"   估计大小: {MODEL_SIZE_GB:.1f} GB (4-bit量化)")
print(f"📁 模型缓存: {MODEL_CACHE_DIR}")
print(f"📁 数据缓存: {DATASET_CACHE_DIR}")
print(f"📁 输出目录: {OUTPUT_DIR}")

# ==================== 验证路径 ====================
print("\n🔍 验证路径和文件...")

required_dirs = [
    (MODEL_CACHE_DIR, "模型缓存"),
    (DATASET_CACHE_DIR, "数据集缓存"),
]

all_ok = True
for dir_path, desc in required_dirs:
    if os.path.exists(dir_path):
        print(f"✅ {desc}: {dir_path}")
    else:
        print(f"❌ {desc}不存在: {dir_path}")
        all_ok = False

# 检查模型是否已下载
model_slug = MODEL_NAME.replace("/", "--")
model_dir = os.path.join(MODEL_CACHE_DIR, f"models--{model_slug}")
if os.path.exists(model_dir):
    print(f"✅ 模型已下载: {model_dir}")
    
    # 检查模型大小
    total_size = 0
    for root, dirs, files in os.walk(model_dir):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                total_size += os.path.getsize(fp)
    
    size_gb = total_size / (1024**3)
    print(f"   模型大小: {size_gb:.2f} GB")
    
    if size_gb < 2.0:
        print("   ⚠️  模型文件可能不完整")
else:
    print(f"❌ 模型未下载: {model_dir}")
    print("   请先运行: python download_model.py")
    all_ok = False

if not all_ok:
    print("\n❌ 系统检查失败，请解决上述问题")
    sys.exit(1)

print("\n✅ 所有检查通过，开始导入库...")

# ==================== 导入库 ====================
try:
    import torch
    from transformers import (
        AutoModelForCausalLM, 
        AutoTokenizer, 
        TrainingArguments, 
        Trainer,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset
    import flwr as fl
    import numpy as np
    print("✅ 所有依赖库导入成功")
except ImportError as e:
    print(f"❌ 导入依赖失败: {e}")
    print("\n请安装以下库:")
    print("  pip install torch transformers peft datasets flwr")
    sys.exit(1)

# ==================== 训练参数优化 ====================
# 根据24GB内存系统优化
NUM_CLIENTS = 2           # 减少客户端数量
NUM_ROUNDS = 3           # 减少训练轮数
BATCH_SIZE = 1           # 减少批次大小
MAX_LENGTH = 256         # 减少序列长度
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 1e-4

print(f"\n⚙️  训练参数配置（针对24GB内存优化）:")
print(f"   客户端数量: {NUM_CLIENTS}")
print(f"   训练轮数: {NUM_ROUNDS}")
print(f"   批次大小: {BATCH_SIZE}")
print(f"   序列长度: {MAX_LENGTH}")
print(f"   梯度累积步数: {GRADIENT_ACCUMULATION_STEPS}")
print(f"   学习率: {LEARNING_RATE}")

# ==================== 1. 模型加载函数 ====================
def create_model_and_tokenizer():
    """创建4-bit量化的1.5B模型"""
    
    print(f"\n📦 加载模型: {MODEL_NAME}")
    
    try:
        # 配置4-bit量化
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        # 加载tokenizer
        print("   加载tokenizer...")
        start_time = time.time()
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, 
            trust_remote_code=True,
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=True,
            force_download=False,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer_time = time.time() - start_time
        print(f"   ✅ Tokenizer加载成功 ({tokenizer_time:.1f}秒)")
        
        # 加载模型
        print("   加载模型...")
        start_time = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.float16,  # 使用dtype而不是torch_dtype
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=True,
            force_download=False,
        )
        model_time = time.time() - start_time
        print(f"   ✅ 模型加载成功 ({model_time:.1f}秒)")
        
        # 准备LoRA微调
        model = prepare_model_for_kbit_training(model)
        
        # 简化的LoRA配置以减少内存使用
        lora_config = LoraConfig(
            r=8,           # 降低秩
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],  # 只训练部分注意力头
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        model = get_peft_model(model, lora_config)
        print("   ✅ LoRA配置完成")
        model.print_trainable_parameters()
        
        return model, tokenizer
        
    except torch.cuda.OutOfMemoryError:
        print("   ❌ GPU内存不足")
        raise
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"   ❌ 内存不足: {e}")
        else:
            print(f"   ❌ 运行时错误: {e}")
        raise
    except Exception as e:
        print(f"   ❌ 加载模型时出错: {type(e).__name__}: {e}")
        raise

# ==================== 2. 数据集加载函数 ====================
def load_and_split_dataset():
    """从本地缓存加载数据集并分割"""
    
    print("\n📊 加载数据集...")
    
    try:
        # 使用较小的数据子集
        full_dataset = load_dataset(
            "nvidia/OpenCodeInstruct", 
            split="train[:800]",  # 800个样本，比之前更少
            cache_dir=DATASET_CACHE_DIR
        )
        
        print(f"✅ 数据集加载成功，共 {len(full_dataset)} 个样本")
        print(f"   列名: {full_dataset.column_names[:5]}...")  # 只显示前5列
        
        # 打乱数据
        full_dataset = full_dataset.shuffle(seed=42)
        
        # 分割成客户端
        client_datasets = []
        samples_per_client = len(full_dataset) // NUM_CLIENTS
        
        for i in range(NUM_CLIENTS):
            start_idx = i * samples_per_client
            end_idx = (i + 1) * samples_per_client if i < NUM_CLIENTS - 1 else len(full_dataset)
            client_datasets.append(full_dataset.select(range(start_idx, end_idx)))
            print(f"   客户端 {i}: {len(client_datasets[-1])} 条样本")
        
        return client_datasets
        
    except Exception as e:
        print(f"❌ 加载数据集时出错: {e}")
        raise

# ==================== 3. 数据预处理函数 ====================
def preprocess_function(examples, tokenizer):
    """将input-output对转换成模型输入格式"""
    
    texts = []
    for input_text, output_text in zip(examples["input"], examples["output"]):
        text = f"<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output_text}<|im_end|>"
        texts.append(text)
    
    tokenized = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    
    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized

# ==================== 4. Flower客户端类 ====================
class FederatedClient(fl.client.NumPyClient):
    def __init__(self, client_id, train_dataset, tokenizer):
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.tokenizer = tokenizer
        
        print(f"   初始化客户端 {client_id}...")
        self.model, _ = create_model_and_tokenizer()
    
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items() if "lora" in val]
    
    def set_parameters(self, parameters):
        params_dict = self.model.state_dict()
        lora_keys = [key for key in params_dict.keys() if "lora" in key]
        if len(lora_keys) != len(parameters):
            raise ValueError(f"参数数量不匹配: {len(lora_keys)} vs {len(parameters)}")
        
        for key, param in zip(lora_keys, parameters):
            params_dict[key].copy_(torch.from_numpy(param).to(params_dict[key].device))
    
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        def tokenize_function(examples):
            return preprocess_function(examples, self.tokenizer)
        
        # 标记化数据集
        tokenized_dataset = self.train_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=self.train_dataset.column_names,
        )
        
        # 简化的训练参数
        training_args = TrainingArguments(
            output_dir=os.path.join(OUTPUT_DIR, f"client_{self.client_id}"),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            num_train_epochs=1,
            learning_rate=LEARNING_RATE,
            fp16=False,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            optim="adamw_torch",
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=lambda data: {
                'input_ids': torch.stack([d['input_ids'] for d in data]),
                'attention_mask': torch.stack([d['attention_mask'] for d in data]),
                'labels': torch.stack([d['labels'] for d in data]),
            },
        )
        
        print(f"   客户端 {self.client_id} 开始训练...")
        start_time = time.time()
        trainer.train()
        training_time = time.time() - start_time
        print(f"   客户端 {self.client_id} 训练完成 ({training_time:.1f}秒)")
        
        updated_params = self.get_parameters(config={})
        num_samples = len(self.train_dataset)
        
        return updated_params, num_samples, {}
    
    def evaluate(self, parameters, config):
        # 简化评估以节省内存
        return 0.0, 0, {"accuracy": 0.0}

# ==================== 5. 主程序 ====================
def main():
    print("\n" + "=" * 70)
    print("🚀 开始联邦学习训练")
    print("=" * 70)
    
    # 启动内存监控
    monitor = MemoryMonitor(memory_threshold=0.75, critical_threshold=0.85, check_interval=5)
    monitor.start()
    
    try:
        # 1. 加载数据集
        print("\n1. 加载和分割数据集...")
        client_datasets = load_and_split_dataset()
        
        # 2. 加载tokenizer（所有客户端共享）
        print("\n2. 初始化模型和tokenizer...")
        _, tokenizer = create_model_and_tokenizer()
        
        # 3. 定义客户端工厂函数
        def client_fn(cid: str):
            client_id = int(cid)
            return FederatedClient(
                client_id=client_id,
                train_dataset=client_datasets[client_id],
                tokenizer=tokenizer,
            )
        
        # 4. 配置联邦学习策略
        strategy = fl.server.strategy.FedAvg(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=NUM_CLIENTS,
            min_available_clients=NUM_CLIENTS,
        )
        
        # 5. 开始联邦学习模拟
        print(f"\n3. 开始联邦学习模拟 ({NUM_CLIENTS}个客户端, {NUM_ROUNDS}轮)...")
        print("   注意: 这可能需要一些时间，请耐心等待")
        print("   实时内存监控已启用")
        
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=NUM_CLIENTS,
            config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
            strategy=strategy,
            client_resources={
                "num_cpus": 2,
                "num_gpus": 0.1,
            },
        )
        
        print("\n" + "=" * 70)
        print("🎉 联邦学习训练完成!")
        print("=" * 70)
        
        # 保存训练结果
        output_file = os.path.join(OUTPUT_DIR, "training_results.txt")
        with open(output_file, 'w') as f:
            f.write(f"训练完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"使用的模型: {MODEL_NAME}\n")
            f.write(f"客户端数量: {NUM_CLIENTS}\n")
            f.write(f"训练轮数: {NUM_ROUNDS}\n")
            f.write(f"最大内存使用率: {monitor.max_memory_used*100:.1f}%\n")
        
        print(f"✅ 训练结果已保存到: {output_file}")
        print(f"📊 最大内存使用率: {monitor.max_memory_used*100:.1f}%")
        
        # 输出训练摘要
        print("\n📋 训练摘要:")
        print(f"   模型: {MODEL_NAME}")
        print(f"   数据: {sum(len(d) for d in client_datasets)} 个样本")
        print(f"   配置: {NUM_CLIENTS}个客户端 × {NUM_ROUNDS}轮")
        print(f"   内存: 峰值使用率 {monitor.max_memory_used*100:.1f}%")
        
    except KeyboardInterrupt:
        print("\n⚠️  用户中断训练")
    except Exception as e:
        print(f"\n❌ 训练过程中出错: {type(e).__name__}: {e}")
        print("\n💡 故障排除建议:")
        print("   1. 检查模型文件是否完整")
        print("   2. 尝试进一步减少批次大小或序列长度")
        print("   3. 关闭其他应用程序释放内存")
        print("   4. 确保虚拟环境正确激活")
    finally:
        monitor.stop()
    
    print("\n🏁 程序结束")
    print("=" * 70)

# ==================== 执行主程序 ====================
if __name__ == "__main__":
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 运行主程序
    main()
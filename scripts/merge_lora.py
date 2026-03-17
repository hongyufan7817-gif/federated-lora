#!/usr/bin/env python3
"""
合并 LoRA 权重到基础模型
用法: python merge_lora.py [--checkpoint PATH] [--output PATH]
"""

import argparse
import os
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

def merge_lora(base_model_path, lora_path, output_path):
    print(f"加载基础模型: {base_model_path}")
    
    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True
    )
    
    # 加载 LoRA 配置和权重
    print(f"加载 LoRA 权重: {lora_path}")
    peft_config = PeftConfig.from_pretrained(lora_path)
    
    # 合并模型
    print("合并 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = model.merge_and_unload()
    
    # 保存合并后的模型
    print(f"保存合并模型到: {output_path}")
    merged_model.save_pretrained(output_path)
    
    # 同时保存 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    
    print("✅ 合并完成!")
    return merged_model

def main():
    parser = argparse.ArgumentParser(description="合并 LoRA 权重到基础模型")
    parser.add_argument("--base", default="/Volumes/Agent/联邦学习/models/models--Qwen--Qwen2.5-Coder-1.5B-Instruct",
                        help="基础模型路径")
    parser.add_argument("--lora", default="/Volumes/Agent/联邦学习/output/round3_client1/checkpoint-200",
                        help="LoRA checkpoint 路径")
    parser.add_argument("--output", default="/Volumes/Agent/联邦学习/merged_model",
                        help="输出路径")
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(args.output, exist_ok=True)
    
    # 执行合并
    merge_lora(args.base, args.lora, args.output)

if __name__ == "__main__":
    main()

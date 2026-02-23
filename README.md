# 使用 DoRA 在常识推理任务上微调 LLaMA

本目录包含 DoRA 的 Jittor 实现，用于在 LLaMA-7B 上进行常识推理任务的参数高效微调与评估。

## 环境配置

1. 安装依赖
```bash
conda create -n dora_llama python=3.10
conda activate dora_llama
pip install -r requirements.txt
```

## 数据集

1. 从 [此处](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset) 下载完整的常识推理数据集，从 [此处](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/commonsense_170k.json) 下载 170k 微调数据集，然后按如下结构组织文件：(现在已经放好了，不用执行此步)
```bash
# 常识推理评估数据集
./dataset
# 其他文件
./experiment
./peft
# 微调训练数据
./commonsense_170k.json
...
```

## 代码结构

- `./dora.py`：DoRA 适配器的核心实现
- `./jittor_llama.py`：从零实现的 LLaMA-7B 模型
- `./finetune.py`：使用 DoRA 微调 LLaMA 的训练主程序
- `./commonsense_evaluate.py`：微调模型的评估脚本

## 训练与评估

### 训练（`./llama_7B_Dora.sh`）

使用 DoRA 微调 LLaMA-7B。四个参数依次为：LoRA 秩 r、对应的 alpha、模型保存路径、使用的 GPU 编号。

示例：
```bash
sh llama_7B_Dora.sh 32 64 ./finetuned_result/dora_r32 0
```

### 评估（`./llama_7B_Dora_eval.sh`）

在八项常识推理任务（BoolQ、PIQA、SIQA、HellaSwag、WinoGrande、ARC-Easy、ARC-Challenge、OBQA）上评估微调后的模型。第一个参数为 DoRA 权重路径，第二个参数为使用的 GPU 编号。

示例：
```bash
sh llama_7B_Dora_eval.sh ./finetuned_result/dora_r32 0
```

## DoRA 权重下载

| 来源 | 链接 | 说明 |
|------|------|------|
| 官方（PyTorch 原版） | [HuggingFace](https://huggingface.co/sliuau/DoRA-weights/tree/main/llama_dora_commonsense_checkpoints) | DoRA 论文作者提供的预训练权重 |
| Jittor 迁移版 | [夸克网盘](https://pan.quark.cn/s/02bbbbdbef13) | 本项目使用 Jittor 训练得到的 DoRA 权重 |

## 致谢

本项目受益于以下开源工作：[LLM-Adapter](https://github.com/AGI-Edgerunners/LLM-Adapters)、[PEFT](https://github.com/huggingface/peft)、[DoRA](https://github.com/NVlabs/DoRA)。

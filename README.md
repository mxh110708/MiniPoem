# MiniPoem：基于 MiniMind 的轻量级中文古诗生成与微调系统

MiniPoem Original Project Baseline · 2025 年春季中山大学《人工智能原理》四人课程项目的代码基线。核心技术由 mxh110708 和 fyv587 共同开发，另两位成员参与展示和报告。此版本由 mxh110708 独立维护。

沿用 MiniMind 的模型、分词器与训练框架。团队工作包括飞花令接龙、指定首字作诗语料适配和 LoRA 训练记录、推理接入。原始数据构造脚本未随快照交付。项目没有独立测试集成绩。

- model/ 提供模型、LoRA 和分词器，dataset/ 提供加载器。
- trainer/ 保留预训练、全参 SFT、LoRA 入口，eval_model.py 为生成演示。训练入口依赖工作目录和外部数据，可能覆盖同名产物。
- 本仓库不含权重、语料、日志、课程报告及原展示界面。仅使用来源可信的本地权重。原始依赖请勿直接套用到新显卡。

详见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 本地验证

Windows、Python 3.11、RTX 5070 Ti Laptop 已验证。以下命令使用匹配该显卡的 CUDA 12.8 构建。CPU 用户可换用对应 PyTorch 安装源。

```powershell
conda create -n minipoem python=3.11 pip -y
conda activate minipoem
$env:PYTHONNOUSERSITE = '1'
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

测试使用随机小模型与合成数据，无需下载权重。测试检查单步 KV 缓存一致性、监督目标和 LoRA 保存加载。

如已取得可信且配套的原始权重，将环境变量 MINIPOEM_OUT 指向包含 full_sft_512.pth 和 lora/minipoem_512.pth 的目录。使用绝对路径即可，无需复制文件。

```powershell
python eval_model.py --out_dir "$env:MINIPOEM_OUT" --model_mode 1 --lora_name minipoem --max_seq_len 96
```

选 1 后输入“用秋字创作一首古诗”或“飞花令:清风吹过白云间”，空行退出。去掉 --lora_name minipoem 可运行全参 SFT 模型。换为 --model_mode 0 且不加适配器时需要 pretrain_512.pth。这里的 max_seq_len 控制生成上限。采样可能出现复读或不合格式，演示结果不能说明泛化水平。

当前维护分支调整了本地模型路径解析与权重加载检查，未改动训练算法。仅验证默认原生权重入口，旧版可选 Transformers 目录加载涉及自定义代码，请勿用于不可信资源。

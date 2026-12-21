# MiniPoem：基于 MiniMind 的轻量级中文古诗生成模型

*MiniPoem: A Lightweight Chinese Poetry Language Model Based on MiniMind*

输入一句诗，让模型接着末字写下一句。也可以指定一个汉字，生成一首四句七言诗。MiniPoem 在 **25.83M 参数**的 MiniMind2-Small 上使用 LoRA 微调，训练 **131,072 个参数**，约占适配后模型的 **0.505%**。

[生成示例](#生成示例) · [训练曲线](#训练曲线) · [本地推理](#本地推理) · [许可证](LICENSE)

> 本仓库提供代码、分词器和离线测试。**不含模型权重和完整语料**，生成下列示例需要配套的 Full SFT 权重与 MiniPoem 适配器。

## 生成示例

### 飞花令接龙

这里的接龙以末字为下一句的首字。每次将上一句作为新的输入，连续生成三句。

| 轮次 | 输入诗句 | 模型续句 |
| :---: | --- | --- |
| 1 | 清风吹过白云**间** | **间**客归去来谁听 |
| 2 | 间客归去来谁**听** | **听**花月月有多年 |
| 3 | 听花月月有多**年** | **年**年何事不知何 |

### 指定首字作诗

| 用「秋」字起笔 | 用「江」字起笔 |
| --- | --- |
| 秋日夜日风落香，<br>夜深独吟浮雁飞。<br>一日春色是何处，<br>何时风吹雨声声。 | 江南乱月满花晴，<br>不知此时寒春风。<br>玉花吹碧风不自，<br>天上花叶更添花。 |

以上为本地采样后选取的真实输出，仅增加分行和加粗标记。样例不代表整体成功率。模型有时能写满四句，却出现用词重复或语义跳跃。

## 模型架构

[模型实现](model/model_minimind.py) 采用 Decoder-only Transformer。输入嵌入和输出投影共享权重，推理时可缓存已生成序列的 Key 和 Value。

| 组件 | 配置 |
| --- | --- |
| 基座 | MiniMind2-Small，25,829,888 个参数 |
| 主干 | 8 层，隐藏维度 512，RMSNorm |
| 注意力 | GQA，8 个查询头共享 2 个 KV 头，每头 64 维，RoPE |
| 前馈网络 | SwiGLU，中间维度 1,408 |
| 分词器 | BPE，词表大小 6,400 |

## 数据与任务

古诗语料来自 [Chinese-Poems](https://huggingface.co/datasets/larryvrh/Chinese-Poems)。从四句七言诗中提取诗句或整首诗，按两种指令组织为 JSONL 对话。[数据加载器](dataset/lm_dataset.py) 套用对话模板，用标签掩码选择助手回答及结束标记等监督目标。

| 微调数据 | 构建方法 | 对话条数 |
| --- | --- | ---: |
| 飞花令 | 按输入句的末字匹配同字开头的诗句 | 26,564 |
| 指定首字作诗 | 提取第一句首字构造指令，以整首诗作为回答 | 34,719 |
| 身份认知等 | 通用对话与身份适配 | 18,000 |
| **合计** | **其中古诗任务 61,283 条** | **79,283** |

条数按训练文件逐行统计，包含重复对话。仓库保留了数据加载逻辑，未附原始语料构造脚本。

## 训练与微调

```mermaid
flowchart TD
    A["语言模型预训练"] --> B["全参数监督微调 · Full SFT"]
    B --> C["冻结基座，注入 LoRA"]
    D["古诗指令与身份对话"] --> C
    C --> E["保存 MiniPoem 适配器"]
    E --> F["推理时与 Full SFT 权重一起加载"]
```

[LoRA 实现](model/model_lora.py) 对方形线性层添加低秩分支。在这个 GQA 配置中，`q_proj` 和 `o_proj` 均为 512 × 512，`k_proj` 和 `v_proj` 为 128 × 512。因此每层有两个注入点，8 层共 16 处。Rank 为 8 时，可训练参数量为 `16 × 8 × (512 + 512) = 131,072`。

### 训练曲线

![LoRA 训练损失，浅蓝表示全部批次，绿色表示最近 100 个批次的均值](docs/assets/lora-loss.png)

| 历史 LoRA 训练 | 记录 |
| --- | --- |
| 优化器与基准学习率 | AdamW，0.0001，余弦调度 |
| Batch size | 64，丢弃每轮不足一批的尾部样本 |
| 训练批次 | 10 轮 × 1,238 批，共 12,380 批 |
| 每轮平均训练 Loss | 第 1 轮 **3.08361**，第 10 轮 **2.48817** |

图由原始训练 CSV 重绘，虚线标出轮次分界。训练损失在前几轮下降较快，随后趋于平稳。这里没有独立验证集成绩，无法从训练损失推断生成质量或泛化能力。

## 环境安装

已在 Windows、Python 3.11、PyTorch 2.9.1 + CUDA 12.8 和 RTX 5070 Ti Laptop 上运行。以下命令在仓库根目录执行，其他平台请参考 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择匹配的构建。

```powershell
conda create -n minipoem python=3.11 pip -y
conda activate minipoem
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

无需训练权重即可运行测试。测试使用随机小模型、仓库内的分词器和合成对话，覆盖适配器保存与加载、单步 KV Cache 和监督掩码。

## 本地推理

请自行准备来源可信、与当前模型和词表匹配的权重。下例将它们放在 `checkpoints/`，也可用 `--out_dir` 指定其他目录。

```text
checkpoints/
├── full_sft_512.pth
└── lora/
    └── minipoem_512.pth
```

```powershell
python eval_model.py --out_dir checkpoints --model_mode 1 --lora_name minipoem --max_seq_len 96
```

选择 `0` 生成内置示例，或选择 `1` 逐行输入以下提示，空行退出。

```text
飞花令:清风吹过白云间
用秋字创作一首古诗
```

默认使用随机采样，`--temperature` 和 `--top_p` 均为 0.85。`--max_seq_len` 在此入口限制新生成的 token 数。省略 `--lora_name minipoem` 可单独运行 Full SFT 模型。

## 项目目录

| 路径 | 用途 |
| --- | --- |
| [model/](model/) | 模型配置、Transformer、LoRA 和分词器 |
| [dataset/](dataset/) | 预训练与对话数据加载、标签掩码 |
| [trainer/](trainer/) | 预训练、全参数 SFT 和 LoRA 训练脚本 |
| [eval_model.py](eval_model.py) | 本地交互生成 |
| [tests/](tests/) | 离线回归测试 |
| [docs/assets/](docs/assets/) | 训练曲线 |

## 已知局限

- 首字和长度由模型学习，推理时没有强制格律约束，可能出现复读、押韵不稳和格式偏差。
- 训练语料包含重复的身份对话，权重可能记忆其中的信息。完整数据、权重和原始日志均未公开，仅凭本仓库无法复现历史训练或直接运行上述模型。
- 训练脚本依赖外部数据和工作目录，历史参数不完全等同于脚本默认值。使用时从 `trainer/` 目录启动并检查数据路径与输出目录，避免覆盖同名权重。

## 致谢

感谢 [jingyaogong / MiniMind](https://github.com/jingyaogong/minimind) 提供模型、分词器和训练框架，感谢 [larryvrh / Chinese-Poems](https://huggingface.co/datasets/larryvrh/Chinese-Poems) 提供古诗语料。

原项目最终阶段的模型训练由我与 [fyv587](https://github.com/fyv587) 共同完成，当前版本由我独立维护。代码沿用 [Apache License 2.0](LICENSE)，详见[第三方说明](THIRD_PARTY_NOTICES.md)。

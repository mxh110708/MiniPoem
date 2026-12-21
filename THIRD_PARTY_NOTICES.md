# 第三方来源与许可

## MiniMind

本项目基于 [jingyaogong / MiniMind](https://github.com/jingyaogong/minimind) 开发，保留原项目随附的 [Apache License 2.0](LICENSE)。模型架构、Tokenizer、数据加载器和训练框架源自 MiniMind。[同期源码](https://github.com/jingyaogong/minimind/tree/561979c7e34ed48bce320598952d892dce33ccd6) 可供参考，确切分叉点未记录。

MiniPoem 延续 fyv587 与 mxh110708 共同开发的版本。改动涉及预训练的批次采样、LoRA 训练记录与路径、适配器加载校验、古诗推理入口和依赖清理。

## 语料与权重

古诗来源为 [larryvrh / Chinese-Poems](https://huggingface.co/datasets/larryvrh/Chinese-Poems)，通用语料参考 [gongjy / MiniMind Dataset](https://www.modelscope.cn/datasets/gongjy/minimind_dataset)。外部数据与模型适用各自的使用和分发条件。此仓库不分发训练集、基座权重或 LoRA 适配器。

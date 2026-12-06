# 来源与第三方依赖

本仓库是在开源推理项目之上的复现、扩展与实验整理。保留上游 Apache-2.0 LICENSE；新增代码同样按 Apache-2.0 发布。

- 基础引擎来自 [Wenyueh/MinivLLM](https://github.com/Wenyueh/MinivLLM)，初始检出提交 `00db3b477f33be1de91400483ae7d210c4d61868`。上游 README 说明其参考了 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)。`src/myvllm` 含上游实现和本项目阶段性修改，不能把它们全部描述成从零独立实现。
- Qwen3 模型与 tokenizer 来自 [Qwen](https://huggingface.co/Qwen)。模型、tokenizer 和数据集遵循各自许可证，本仓库不分发权重。
- Draft 使用官方 [Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16)，revision `9b41424b7109f9c5413454f481b09a82b85333f4`。官方 `modeling_dflash.py` 是运行时下载的外部依赖，不包含在发布源码中。项目工作包括 Target 适配、批量验证、接受与回滚、请求调度及 Graph 执行。
- ShareGPT 派生负载来自 [heka-ai/sharegpt-english-10k-vllm-serving-benchmark](https://huggingface.co/datasets/heka-ai/sharegpt-english-10k-vllm-serving-benchmark)，revision `854a6eb3c310f07f9e8b269a735bf6fe547e543d`。仓库保留样本 ID、行号和 token 哈希，原始对话和输入 token 数据由准备脚本在本地生成。`data/sharegpt-reference` 保留模型生成的参考输出 token 与验证元数据。


- 投机解码对照使用 DeepSpec 005e03b81cec38b7da6399833d609ee89a2587f2（MIT）。

# 来源与第三方依赖

本仓库是在开源推理项目之上的复现、扩展与实验整理。保留上游 Apache-2.0 LICENSE；新增代码同样按 Apache-2.0 发布。

- 基础引擎来自 [Wenyueh/MinivLLM](https://github.com/Wenyueh/MinivLLM)，初始检出提交 `00db3b477f33be1de91400483ae7d210c4d61868`。上游 README 说明其参考了 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)。`src/myvllm` 含上游实现和本项目阶段性修改，不能把它们全部描述成从零独立实现。
- Qwen3 模型与 tokenizer 来自 [Qwen](https://huggingface.co/Qwen)。模型、tokenizer 和数据集遵循各自许可证，本仓库不分发权重。


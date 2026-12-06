# AWQ W4A16 基础推理

加载官方 Qwen3-8B-AWQ 的 AutoAWQ GEMM group128 打包权重。量化 Linear 保留 INT4 权重、零点和缩放系数。每次前向将当前层反量化为临时 FP16 权重，再用 PyTorch 执行矩阵乘。模型推理使用 Mini-vLLM 的单卡 Eager 路径。

用已有的本地权重和环境运行：

```bash
python scripts/run.py awq -- '用一句话解释分页 KV 缓存。'
```

默认读取 `WORK_ROOT/models/Qwen3-8B` 的 config 与 tokenizer，以及 `WORK_ROOT/models/Qwen3-8B-AWQ` 的量化权重。可用 `--model` 和 `--awq-model` 指定已有目录。基础目录只需 config 和 tokenizer，模型权重来自 AWQ 目录。可在 `--` 后传入 `--max-new-tokens 32` 指定输出预算。

本次用 CPU 合成权重核对打包、加载、反量化与前向。GPU 端到端与性能评测待补。历史性能记录对应 [Triton GEMM 路径](TRITON_GEMM.md)，可使用独立入口 `awq-triton` 复现。

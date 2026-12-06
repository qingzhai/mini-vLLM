"""Generate text with the single-GPU PyTorch W4A16 path."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--model-path", type=Path, default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--awq-path", type=Path, default=os.environ.get("AWQ_MODEL_PATH"))
    args = parser.parse_args()
    if not args.prompt.strip() or not 1 <= args.max_new_tokens < 2048:
        parser.error("provide a nonempty prompt and 1 to 2047 new tokens")
    if args.model_path is None or args.model_path.name != "Qwen3-8B":
        parser.error("provide the Qwen3-8B config/tokenizer directory via --model-path")
    if args.awq_path is None or not (args.awq_path / "model.safetensors.index.json").is_file():
        parser.error("provide the local Qwen3-8B-AWQ checkpoint via --awq-path")

    import torch
    if not torch.cuda.is_available():
        parser.error("the Mini-vLLM inference engine requires an NVIDIA GPU")

    from transformers import AutoConfig, AutoTokenizer
    from main import config as base_config
    from myvllm.engine.llm_engine import LLMEngine
    from myvllm.layers.rotary_embedding import RotaryEmbedding
    from myvllm.sampling_parameters import SamplingParams
    from myvllm.utils import loader
    from awq_loader import load_awq_model

    hc = AutoConfig.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    max_length = 2048
    if len(tokenizer.encode(prompt)) + args.max_new_tokens > max_length:
        parser.error(f"formatted prompt and requested output must fit in {max_length} tokens")
    config = dict(base_config)
    config.update(
        model_name_or_path=str(args.model_path), world_size=1, enforce_eager=True,
        vocab_size=hc.vocab_size, hidden_size=hc.hidden_size,
        num_heads=hc.num_attention_heads, num_kv_heads=hc.num_key_value_heads,
        head_dim=hc.head_dim, intermediate_size=hc.intermediate_size,
        num_layers=hc.num_hidden_layers, tie_word_embeddings=hc.tie_word_embeddings,
        rms_norm_epsilon=hc.rms_norm_eps, qkv_bias=hc.attention_bias,
        base=hc.rope_theta, eos=hc.eos_token_id,
        max_num_sequences=1, max_num_batched_tokens=max_length, max_num_batch_tokens=max_length,
        max_position=max_length, max_model_length=max_length, gpu_memory_utilization=0.5,
        enable_chunked_prefill=False, enable_prefix_caching=False,
    )

    def load_quantized(model, _model_path):
        load_awq_model(model, args.awq_path)

    original_rope_init = RotaryEmbedding.__init__

    def init_rope_fp32(module, *args, **kwargs):
        # Qwen3 rope_theta can overflow during FP16 cache construction.
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            original_rope_init(module, *args, **kwargs)
        finally:
            torch.set_default_dtype(previous_dtype)

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        # ModelRunner loads and warms up the model before allocating KV pages.
        with patch.object(loader, "load_weights_from_checkpoint", load_quantized), patch.object(
            RotaryEmbedding, "__init__", init_rope_fp32
        ):
            engine = LLMEngine(config)
        engine.model_runner.model.eval()
        with torch.inference_mode():
            output = engine.generate(
                [prompt], SamplingParams(max_tokens=args.max_new_tokens, max_model_length=max_length)
            )
        print(output["text"][0])
    finally:
        torch.set_default_dtype(previous_dtype)


if __name__ == "__main__":
    main()

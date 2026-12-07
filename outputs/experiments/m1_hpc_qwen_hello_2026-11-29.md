# M1 HPC Smoke Test Record — Qwen3-4B-Instruct-2507

- **Date**: 2026-11-29 (16:43 CST)
- **Cluster / Node**: XJTLU HPC (`xpszlogin1` -> `gpudebug` / `gpu3090n6`)
- **Slurm Job ID**: `3248483` (`-A shuihuawang_fyp -p gpudebug --qos=gpudebug --gres=gpu:1 -c 4 --mem=16G`)
- **GPU**: `NVIDIA GeForce RTX 3090` (24 GB VRAM, Driver `565.77`, max CUDA `12.7`)
- **Environment**: `/gpfs/work/bio/hongyaoyang23/fyp/llm_tool_posttrain/.venv`
  - Python `3.11.15`
  - PyTorch `2.6.0+cu126` (`CUDA available: True`)
  - Transformers `5.24.1`
  - Accelerate `1.16.0`
- **Model**: `Qwen/Qwen3-4B-Instruct-2507` (local weights at `/gpfs/work/bio/hongyaoyang23/fyp/llm_tool_posttrain/models/Qwen3-4B-Instruct-2507`, ~7.7 GB, 3 safetensors shards byte-verified)
- **Script**: `scripts/qwen_hello.py` on HPC · [local script](qwen_hello.py) (precision: `bfloat16`, `do_sample=False`, `max_new_tokens=64`)

## Verified Results

| Metric | Measured Value |
| --- | --- |
| Model load time | `13.90 s` |
| Peak GPU memory allocated | `7.51 GB` (out of 24 GB RTX 3090) |
| Generated tokens | `18` |
| Generation latency | `3.15 s` (`5.7 tok/s`, cold first call) |

### Prompt
> Say hello in one short sentence and state your model name.

### Actual Model Output
> Hello! I'm Qwen, a large-scale language model developed by Alibaba Cloud.

## Raw Log
See [m1_hpc_qwen_hello_2026-11-29.log](m1_hpc_qwen_hello_2026-11-29.log).

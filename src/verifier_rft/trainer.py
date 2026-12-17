"""
Assistant-Masked LoRA Trainer for Controlled Post-Training Arms
(Arm B Standard SFT, Arm C Verified RFT, Execution-Only, Same-Pool Raw).
"""
import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .rollout import SYSTEM_PROMPT
from .tools import TOOLS_SPEC


def trajectory_to_messages(traj: Dict[str, Any], prompt_lookup: Dict[str, str]) -> List[Dict[str, Any]]:
    user_prompt = prompt_lookup[traj["task_id"]].format(output_path=traj["artifact_ref"])
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    for ev in traj["tool_events"]:
        calls = ev.get("calls", [])
        if calls:
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
            for c in calls:
                msgs.append({"role": "tool", "name": c["name"], "content": json.dumps(c["result"])})
        else:
            msgs.append({"role": "assistant", "content": ev.get("assistant_raw", "")})
    return msgs


def encode_assistant_masked(tokenizer: Any, messages: List[Dict[str, Any]], max_len: int = 4096) -> Tuple[List[int], List[int], int]:
    input_ids, labels, prev_len = [], [], 0
    for idx in range(len(messages)):
        text = tokenizer.apply_chat_template(messages[: idx + 1], tools=TOOLS_SPEC, tokenize=False, add_generation_prompt=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        new_ids = ids[prev_len:]
        is_asst = messages[idx]["role"] == "assistant"
        input_ids.extend(new_ids)
        labels.extend(new_ids if is_asst else [-100] * len(new_ids))
        prev_len = len(ids)
    if len(input_ids) > max_len:
        input_ids, labels = input_ids[:max_len], labels[:max_len]
    return input_ids, labels, sum(1 for x in labels if x != -100)


def train_lora_arm(model_dir: str, train_jsonl: Path, manifest_json: Path, out_dir: Path, arm_name: str, seed: int = 42, rank: int = 16, lr: float = 2e-4, epochs: int = 2, grad_accum: int = 4, max_supervised_tokens: int = 0) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required"
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    prompt_lookup = {t["task_id"]: t["prompt"] for t in manifest["tasks"]}
    trajs = [json.loads(ln) for ln in open(train_jsonl, "r", encoding="utf-8") if ln.strip()]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    dataset = []
    for tr in trajs:
        ids, lbls, n_sup = encode_assistant_masked(tokenizer, trajectory_to_messages(tr, prompt_lookup))
        if n_sup > 0:
            dataset.append((ids, lbls, n_sup))

    torch.cuda.empty_cache(); gc.collect(); torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0")
    base.gradient_checkpointing_enable(); base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none", task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    t0, sup_tok_seen, opt_steps, loss_log = time.time(), 0, 0, []
    optimizer.zero_grad()
    for ep in range(epochs):
        order = list(range(len(dataset)))
        random.shuffle(order)
        for step_in_ep, idx in enumerate(order):
            ids, lbls, n_sup = dataset[idx]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            lbl = torch.tensor([lbls], dtype=torch.long, device="cuda:0")
            loss = model(input_ids=inp, labels=lbl).loss
            (loss / grad_accum).backward()
            sup_tok_seen += n_sup
            if (step_in_ep + 1) % grad_accum == 0 or (step_in_ep + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); optimizer.zero_grad(); opt_steps += 1
                loss_log.append({"step": opt_steps, "epoch": ep + 1, "loss": round(float(loss.item()), 4), "sup_tokens": sup_tok_seen})
            if max_supervised_tokens > 0 and sup_tok_seen >= max_supervised_tokens:
                break
        if max_supervised_tokens > 0 and sup_tok_seen >= max_supervised_tokens:
            break

    torch.cuda.synchronize()
    adapter_dir = out_dir / f"{arm_name}_seed{seed}"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    metrics = {
        "arm_name": arm_name, "seed": seed, "rank": rank, "lr": lr, "epochs": epochs, "grad_accum": grad_accum,
        "num_examples": len(dataset), "optimizer_steps": opt_steps, "supervised_tokens_seen": sup_tok_seen,
        "trainable_params": trainable, "total_params": total,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "elapsed_s": round(time.time() - t0, 2), "gpu_name": torch.cuda.get_device_name(0),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"), "adapter_dir": str(adapter_dir), "loss_log": loss_log,
    }
    with open(adapter_dir / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--train-jsonl", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--arm-name", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-supervised-tokens", type=int, default=0)
    args = parser.parse_args()
    res = train_lora_arm(args.model_dir, Path(args.train_jsonl), Path(args.manifest), Path(args.out_dir), args.arm_name, args.seed, args.rank, args.lr, args.epochs, args.grad_accum, args.max_supervised_tokens)
    print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))


if __name__ == "__main__":
    main()

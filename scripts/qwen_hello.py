#!/usr/bin/env python3
"""Minimal HPC smoke test for Qwen3-4B-Instruct-2507."""

import os
import time
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")


def main() -> None:
    print("=== Environment ===")
    print(f"PyTorch: {torch.__version__} (CUDA built: {torch.version.cuda})")
    print(f"Transformers: {transformers.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    load_sec = time.perf_counter() - t0
    print(f"\nLoaded {MODEL_ID} in {load_sec:.2f}s")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": "Say hello in one short sentence and state your model name.",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    t1 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
        )
    gen_sec = time.perf_counter() - t1

    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    print("\n=== Model Output ===")
    print(reply)
    print("\n=== Timing & Memory ===")
    print(f"Generated tokens: {len(new_tokens)}")
    print(f"Generation time: {gen_sec:.2f}s ({len(new_tokens) / max(gen_sec, 1e-6):.1f} tok/s)")
    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"Peak GPU memory allocated: {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()

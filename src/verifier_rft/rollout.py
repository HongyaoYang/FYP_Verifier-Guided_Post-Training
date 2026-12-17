"""
Pluggable Rollout Runner for Qwen3 native tool-calling trajectories.
Decouples generation backend (Transformers now, vLLM hook ready) from the multi-turn
sandbox execution loop and produces standardized trajectory manifest records.
"""
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .tools import ALLOWED_TOOLS, TOOLS_SPEC, TOOLS_SPEC_VERSION, ToolSandbox
from .verifier import evaluate_trajectory

SYSTEM_PROMPT = (
    "You are a precise scientific data analysis assistant. Use the provided tools step by step "
    "to load tables, filter, join, transform, aggregate, sort, and export exact output files. "
    "Do not invent values or skip required filtering/sorting rules. "
    "After export_table succeeds, reply concisely confirming the output file path."
)


def clean_decoded_text(raw_text: str) -> str:
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        raw_text = raw_text.replace(tok, "")
    return raw_text.strip()


def extract_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], Optional[str], str]:
    has_open = "<tool_call>" in text
    has_close = "</tool_call>" in text
    if not has_open and not has_close:
        return [], None, "no_tool_call"
    if has_open and not has_close:
        return [], "model_format_error:unclosed_tool_call_tag", "unclosed_tool_call_tag"

    raw_blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not raw_blocks:
        return [], "model_format_error:empty_tool_call_tag", "empty_tool_call_tag"

    calls = []
    for blk in raw_blocks:
        try:
            obj = json.loads(blk)
        except Exception as e:
            return [], "model_format_error:json_decode_error", str(e)
        if not isinstance(obj, dict):
            return [], "parser_rejection:not_object", "tool_call_not_object"
        name, args = obj.get("name"), obj.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as e:
                return [], "model_format_error:arguments_str_json_error", str(e)
        if not isinstance(name, str) or not isinstance(args, dict):
            return [], "parser_rejection:missing_name_or_arguments", "missing_name_or_arguments"
        if name not in ALLOWED_TOOLS:
            return [], f"parser_rejection:unknown_tool:{name}", name
        calls.append({"name": name, "arguments": args})
    return calls, None, "ok"


class TransformersBackend:
    def __init__(self, model_dir: str, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch_dtype, device_map="cuda:0")
        self.model.eval()

    def generate(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], seed: int, temperature: float = 0.7, max_new_tokens: int = 512) -> Tuple[str, int]:
        self.torch.manual_seed(seed)
        prompt_text = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                top_p=0.9 if temperature > 0 else None, pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        return clean_decoded_text(self.tokenizer.decode(gen_ids, skip_special_tokens=False)), int(gen_ids.shape[0])


def run_trajectory(
    backend: Any, task: Dict[str, Any], workspace_dir: Path, allowed_read_dirs: List[Path],
    gold_path: Path, seed: int, temperature: float = 0.7, max_turns: int = 10,
    checkpoint_revision: str = "Qwen3-4B-Instruct-2507",
) -> Dict[str, Any]:
    t0 = time.time()
    sandbox = ToolSandbox(workspace_dir=workspace_dir, allowed_read_dirs=allowed_read_dirs)
    actual_out = Path(workspace_dir) / task["output_filename"]
    if actual_out.exists():
        actual_out.unlink()

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"].format(output_path=str(actual_out))},
    ]
    l1_status, l2_status, prior_errors = "PASS", "PASS", []
    called_any, tool_events, supervised_tokens, hit_max_turns = False, [], 0, True

    for turn_idx in range(1, max_turns + 1):
        resp, n_tok = backend.generate(messages=messages, tools=TOOLS_SPEC, seed=seed + turn_idx, temperature=temperature)
        supervised_tokens += n_tok
        calls, err_code, err_detail = extract_tool_calls(resp)
        if err_code is not None:
            l1_status, l2_status = "FAIL", "FAIL"
            prior_errors.append(err_code)
            tool_events.append({"turn": turn_idx, "assistant_raw": resp, "error": err_code, "detail": err_detail})
            messages.append({"role": "assistant", "content": resp})
            hit_max_turns = False
            break
        if not calls:
            tool_events.append({"turn": turn_idx, "assistant_raw": resp, "calls": []})
            messages.append({"role": "assistant", "content": resp})
            hit_max_turns = False
            break

        called_any = True
        messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls],
        })
        turn_record = {"turn": turn_idx, "assistant_raw": resp, "calls": []}
        exec_failed = False
        for c in calls:
            tname, targs = c["name"], c["arguments"]
            try:
                res = sandbox.execute(tname, targs)
                turn_record["calls"].append({"name": tname, "arguments": targs, "ok": True, "result": res})
                messages.append({"role": "tool", "name": tname, "content": json.dumps(res)})
            except Exception as e:
                l2_status, exec_failed = "FAIL", True
                prior_errors.append(f"execution_failure:{tname}:{type(e).__name__}")
                err_payload = {"error": str(e)}
                turn_record["calls"].append({"name": tname, "arguments": targs, "ok": False, "result": err_payload})
                messages.append({"role": "tool", "name": tname, "content": json.dumps(err_payload)})
                break
        tool_events.append(turn_record)
        if exec_failed:
            hit_max_turns = False
            break

    if hit_max_turns and l1_status == "PASS" and l2_status == "PASS" and not actual_out.exists():
        l2_status = "FAIL"
        prior_errors.append("execution_failure:max_turns_exceeded")
    if not called_any and l1_status == "PASS":
        l1_status, l2_status = "FAIL", "FAIL"
        prior_errors.append("model_format_error:no_tool_call_emitted")
    if l1_status == "PASS" and l2_status == "PASS" and not actual_out.exists():
        l2_status = "FAIL"
        prior_errors.append("execution_failure:output_file_not_created")

    ver = evaluate_trajectory(l1_status, l2_status, prior_errors, actual_out, gold_path, task["rule_spec"])
    return {
        "trajectory_id": f"{task['task_id']}_seed{seed}", "task_id": task["task_id"],
        "template_family": task["template_family"], "split": task["split"],
        "checkpoint_revision": checkpoint_revision, "tools_spec_version": TOOLS_SPEC_VERSION,
        "sampling_seed": seed, "temperature": temperature, "num_turns": len(tool_events),
        "supervised_tokens": supervised_tokens, "runtime_ms": int(round((time.time() - t0) * 1000)),
        "artifact_ref": str(actual_out), "artifact_sha256": ver["artifact_sha256"],
        "l1_status": ver["l1_status"], "l2_status": ver["l2_status"], "l3_status": ver["l3_status"],
        "verdict": ver["verdict"], "first_failed_layer": ver["first_failed_layer"],
        "error_codes": ver["error_codes"], "rule_checks": ver["rule_checks"],
        "verifier_version": ver["verifier_version"], "tool_events": tool_events,
    }

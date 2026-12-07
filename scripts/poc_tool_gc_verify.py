#!/usr/bin/env python3
"""
End-to-end Tool-Calling + Deterministic 3-Layer Verifier PoC on XJTLU HPC.

Runs:
  1. Verifier Positive Control (pre-written correct calls on 2-seq synthetic FASTA)
  2. Verifier Negative Control (valid unit="fraction" call -> Layer 1/2 PASS, Layer 3 FAIL)
  3. Live Qwen3-4B-Instruct-2507 Run on 5-seq real human FASTA sliced from DART_seq/valid_seq.fasta
  4. Live Qwen3-4B-Instruct-2507 Run on 2-seq synthetic FASTA (ACGT, GGCA)

Saves full structured JSONL trajectories and generated CSV artifacts.
"""

import argparse
import csv
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# 1. Tool Schemas (OpenAI / Qwen3 native tool-calling format)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_fasta",
            "description": (
                "Read a FASTA DNA sequence file and store its records in sandbox memory. "
                "Returns a dataset_id and summary metadata (sequence IDs and lengths)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fasta_path": {
                        "type": "string",
                        "description": "Path to the input FASTA file."
                    }
                },
                "required": ["fasta_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compute_gc",
            "description": (
                "Compute the GC content of each sequence in a loaded FASTA dataset. "
                "Supports unit='percent' (0-100, e.g., 50.0) or unit='fraction' (0-1, e.g., 0.50)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {
                        "type": "string",
                        "description": "Dataset handle returned by read_fasta."
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["percent", "fraction"],
                        "description": "Output unit: 'percent' (0-100) or 'fraction' (0-1)."
                    }
                },
                "required": ["dataset_id", "unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_csv",
            "description": (
                "Write computed sequence GC records to a CSV file with columns "
                "sequence_id and gc_percent."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "description": "List of objects containing sequence_id and gc_value (or gc_percent).",
                        "items": {"type": "object"}
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Destination path for the output CSV file."
                    }
                },
                "required": ["rows", "output_path"]
            }
        }
    }
]


# ---------------------------------------------------------------------------
# 2. Pure Python FASTA Parser & Sandboxed Tool Runtime
# ---------------------------------------------------------------------------
def parse_fasta_file(fasta_path: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    cur_id = None
    chunks: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(chunks).upper()))
                cur_id = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
        if cur_id is not None:
            records.append((cur_id, "".join(chunks).upper()))
    return records


def expected_gc_percent(seq: str) -> float:
    valid = [b for b in seq.upper() if b in ("A", "C", "G", "T")]
    if not valid:
        return 0.0
    gc = sum(1 for b in valid if b in ("G", "C"))
    return round(100.0 * gc / len(valid), 4)


class SandboxToolkit:
    """Isolated tool execution environment with strict schema validation."""

    ALLOWED_TOOLS = {"read_fasta", "compute_gc", "write_csv"}

    def __init__(self, allowed_input_dir: str, allowed_output_dir: str):
        self.allowed_input_dir = os.path.realpath(allowed_input_dir)
        self.allowed_output_dir = os.path.realpath(allowed_output_dir)
        os.makedirs(self.allowed_output_dir, exist_ok=True)
        self.datasets: Dict[str, List[Tuple[str, str]]] = {}
        self._counter = 0

    def validate_call(self, name: str, args: Any) -> Tuple[bool, str]:
        """Layer 1: Deterministic call & argument schema validation."""
        if name not in self.ALLOWED_TOOLS:
            return False, f"Unknown tool: {name}"
        if not isinstance(args, dict):
            return False, f"Arguments must be a JSON object, got {type(args).__name__}"

        if name == "read_fasta":
            if "fasta_path" not in args or not isinstance(args["fasta_path"], str):
                return False, "read_fasta requires string 'fasta_path'"
            return True, "ok"

        if name == "compute_gc":
            if "dataset_id" not in args or not isinstance(args["dataset_id"], str):
                return False, "compute_gc requires string 'dataset_id'"
            if "unit" not in args or args["unit"] not in ("percent", "fraction"):
                return False, "compute_gc requires 'unit' in {'percent', 'fraction'}"
            return True, "ok"

        if name == "write_csv":
            if "rows" not in args or not isinstance(args["rows"], list):
                return False, "write_csv requires list 'rows'"
            if "output_path" not in args or not isinstance(args["output_path"], str):
                return False, "write_csv requires string 'output_path'"
            return True, "ok"

        return False, "Unhandled tool"

    def execute_call(self, name: str, args: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """Layer 2: Execute validated tool call safely inside sandbox."""
        try:
            if name == "read_fasta":
                path = os.path.realpath(args["fasta_path"])
                if not path.startswith(self.allowed_input_dir):
                    return False, {"error": f"Access denied outside input dir: {args['fasta_path']}"}
                if not os.path.isfile(path):
                    return False, {"error": f"File not found: {args['fasta_path']}"}
                recs = parse_fasta_file(path)
                self._counter += 1
                ds_id = f"ds_{self._counter}"
                self.datasets[ds_id] = recs
                return True, {
                    "dataset_id": ds_id,
                    "num_sequences": len(recs),
                    "sequence_ids": [r[0] for r in recs],
                    "lengths_bp": [len(r[1]) for r in recs],
                }

            if name == "compute_gc":
                ds_id = args["dataset_id"]
                unit = args["unit"]
                if ds_id not in self.datasets:
                    return False, {"error": f"Unknown dataset_id: {ds_id}"}
                rows = []
                for sid, seq in self.datasets[ds_id]:
                    pct = expected_gc_percent(seq)
                    val = round(pct, 2) if unit == "percent" else round(pct / 100.0, 4)
                    rows.append({"sequence_id": sid, "gc_value": val})
                return True, {"dataset_id": ds_id, "unit": unit, "rows": rows}

            if name == "write_csv":
                out_path = os.path.realpath(args["output_path"])
                if not out_path.startswith(self.allowed_output_dir):
                    return False, {"error": f"Write denied outside output dir: {args['output_path']}"}
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                rows = args["rows"]
                with open(out_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["sequence_id", "gc_percent"])
                    for item in rows:
                        if not isinstance(item, dict):
                            return False, {"error": "Each row must be an object"}
                        sid = item.get("sequence_id")
                        val = item.get("gc_percent", item.get("gc_value"))
                        if sid is None or val is None:
                            return False, {"error": f"Row missing sequence_id or gc_value/gc_percent: {item}"}
                        writer.writerow([sid, val])
                return True, {"output_path": out_path, "num_rows": len(rows)}

            return False, {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return False, {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 3. Deterministic 3-Layer Verifier
# ---------------------------------------------------------------------------
def verify_trajectory(
    fasta_path: str,
    expected_csv_path: str,
    steps: List[Dict[str, Any]],
    tol_pct: float = 0.05,
) -> Dict[str, Any]:
    """
    Independently evaluates all three verification layers:
      - Layer 1 (call_valid): at least one tool call made and all calls schema-valid
      - Layer 2 (exec_success): all tool calls executed cleanly and target CSV exists
      - Layer 3 (output_correct): CSV headers, sequence IDs, row count, and GC % match ground truth
    """
    layer1 = len(steps) > 0 and all(s.get("call_valid", False) for s in steps)
    layer1_reason = "ok" if layer1 else (
        "no_tool_calls_made" if len(steps) == 0 else "invalid_tool_call_schema"
    )

    csv_exists = os.path.isfile(expected_csv_path) and os.path.getsize(expected_csv_path) > 0
    layer2 = layer1 and all(s.get("exec_success", False) for s in steps) and csv_exists
    if not layer1:
        layer2_reason = "blocked_by_layer1"
    elif not all(s.get("exec_success", False) for s in steps):
        layer2_reason = "tool_execution_error"
    elif not csv_exists:
        layer2_reason = "expected_csv_not_created"
    else:
        layer2_reason = "ok"

    layer3 = False
    layer3_reason = "blocked_by_layer2"
    mismatches: List[Dict[str, Any]] = []

    if layer2:
        gt_recs = parse_fasta_file(fasta_path)
        gt_map = {sid: expected_gc_percent(seq) for sid, seq in gt_recs}
        try:
            with open(expected_csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                if fieldnames != ["sequence_id", "gc_percent"]:
                    layer3_reason = f"invalid_columns: got {fieldnames}, expected ['sequence_id', 'gc_percent']"
                else:
                    obs_rows = list(reader)
                    if len(obs_rows) != len(gt_recs):
                        layer3_reason = f"row_count_mismatch: got {len(obs_rows)}, expected {len(gt_recs)}"
                    else:
                        obs_ids = [r["sequence_id"] for r in obs_rows]
                        gt_ids = [r[0] for r in gt_recs]
                        if set(obs_ids) != set(gt_ids):
                            layer3_reason = f"sequence_id_mismatch: got {obs_ids}, expected {gt_ids}"
                        else:
                            for r in obs_rows:
                                sid = r["sequence_id"]
                                obs_val = float(r["gc_percent"])
                                exp_val = gt_map[sid]
                                if abs(obs_val - exp_val) > tol_pct:
                                    mismatches.append({
                                        "sequence_id": sid,
                                        "observed": obs_val,
                                        "expected_percent": round(exp_val, 2),
                                    })
                            if mismatches:
                                layer3_reason = f"value_or_unit_mismatch ({len(mismatches)}/{len(gt_recs)} rows)"
                            else:
                                layer3 = True
                                layer3_reason = "ok"
        except Exception as exc:
            layer3_reason = f"csv_parse_error: {type(exc).__name__}: {exc}"

    return {
        "layer1_call_valid": layer1,
        "layer1_reason": layer1_reason,
        "layer2_exec_success": layer2,
        "layer2_reason": layer2_reason,
        "layer3_output_correct": layer3,
        "layer3_reason": layer3_reason,
        "overall_pass": bool(layer1 and layer2 and layer3),
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# 4. Scripted Positive & Negative Verifier Tests
# ---------------------------------------------------------------------------
def run_scripted_case(
    case_name: str,
    fasta_path: str,
    output_csv: str,
    unit_arg: str,
    input_dir: str,
    output_dir: str,
) -> Dict[str, Any]:
    toolkit = SandboxToolkit(input_dir, output_dir)
    steps: List[Dict[str, Any]] = []

    # Step 1: read_fasta
    c1_args = {"fasta_path": fasta_path}
    v1, r1 = toolkit.validate_call("read_fasta", c1_args)
    ok1, res1 = toolkit.execute_call("read_fasta", c1_args) if v1 else (False, {"error": r1})
    steps.append({"step": 1, "tool": "read_fasta", "args": c1_args, "call_valid": v1, "exec_success": ok1, "result": res1})

    # Step 2: compute_gc
    c2_args = {"dataset_id": res1.get("dataset_id", ""), "unit": unit_arg}
    v2, r2 = toolkit.validate_call("compute_gc", c2_args)
    ok2, res2 = toolkit.execute_call("compute_gc", c2_args) if v2 else (False, {"error": r2})
    steps.append({"step": 2, "tool": "compute_gc", "args": c2_args, "call_valid": v2, "exec_success": ok2, "result": res2})

    # Step 3: write_csv
    c3_args = {"rows": res2.get("rows", []), "output_path": output_csv}
    v3, r3 = toolkit.validate_call("write_csv", c3_args)
    ok3, res3 = toolkit.execute_call("write_csv", c3_args) if v3 else (False, {"error": r3})
    steps.append({"step": 3, "tool": "write_csv", "args": c3_args, "call_valid": v3, "exec_success": ok3, "result": res3})

    verdict = verify_trajectory(fasta_path, output_csv, steps)
    return {
        "case": case_name,
        "mode": "scripted",
        "fasta_path": fasta_path,
        "output_csv": output_csv,
        "steps": steps,
        "verifier": verdict,
    }


# ---------------------------------------------------------------------------
# 5. Live Qwen3-4B-Instruct Tool-Calling Loop
# ---------------------------------------------------------------------------
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_tool_calls(text: str) -> List[Tuple[bool, Any]]:
    """Parse <tool_call>{...}</tool_call> blocks emitted by Qwen3."""
    matches = TOOL_CALL_RE.findall(text)
    parsed: List[Tuple[bool, Any]] = []
    for raw in matches:
        try:
            obj = json.loads(raw)
            parsed.append((True, obj))
        except json.JSONDecodeError as exc:
            parsed.append((False, {"raw": raw, "error": str(exc)}))
    return parsed


def run_live_model_case(
    case_name: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    fasta_path: str,
    output_csv: str,
    input_dir: str,
    output_dir: str,
    max_turns: int = 6,
) -> Dict[str, Any]:
    toolkit = SandboxToolkit(input_dir, output_dir)
    steps: List[Dict[str, Any]] = []
    turn_logs: List[Dict[str, Any]] = []

    system_msg = (
        "You are a careful bioinformatics assistant. Use the provided tools step by step "
        "to complete the user's task accurately. Pay strict attention to requested units "
        "and output file paths."
    )
    user_msg = (
        f"Read the FASTA file at `{fasta_path}`, compute the GC content of each DNA sequence "
        f"as a percentage (0 to 100, NOT a decimal fraction), and save the result as a CSV "
        f"file at `{output_csv}` with columns `sequence_id` and `gc_percent`."
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    t_start = time.time()
    step_idx = 0

    for turn in range(1, max_turns + 1):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_time = round(time.time() - t0, 3)
        new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        assistant_text = tokenizer.decode(new_ids, skip_special_tokens=False)
        # Strip trailing <|im_end|> / eos tokens for clean logging
        clean_text = assistant_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

        parsed_calls = extract_tool_calls(clean_text)
        turn_logs.append({
            "turn": turn,
            "gen_tokens": int(new_ids.shape[0]),
            "gen_time_s": gen_time,
            "assistant_text": clean_text,
            "num_tool_calls": len(parsed_calls),
        })

        messages.append({"role": "assistant", "content": clean_text})

        if not parsed_calls:
            break

        for ok_json, call_obj in parsed_calls:
            step_idx += 1
            if not ok_json or not isinstance(call_obj, dict) or "name" not in call_obj:
                steps.append({
                    "step": step_idx,
                    "turn": turn,
                    "tool": None,
                    "args": call_obj,
                    "call_valid": False,
                    "exec_success": False,
                    "result": {"error": "Malformed tool_call JSON"},
                })
                messages.append({
                    "role": "tool",
                    "name": "invalid",
                    "content": json.dumps({"error": "Malformed tool_call JSON"}),
                })
                continue

            tname = call_obj["name"]
            targs = call_obj.get("arguments", {})
            c_valid, c_reason = toolkit.validate_call(tname, targs)
            if c_valid:
                ex_ok, ex_res = toolkit.execute_call(tname, targs)
            else:
                ex_ok, ex_res = False, {"error": c_reason}

            steps.append({
                "step": step_idx,
                "turn": turn,
                "tool": tname,
                "args": targs,
                "call_valid": c_valid,
                "exec_success": ex_ok,
                "result": ex_res,
            })
            messages.append({
                "role": "tool",
                "name": tname,
                "content": json.dumps(ex_res, ensure_ascii=False),
            })

    total_time = round(time.time() - t_start, 3)
    verdict = verify_trajectory(fasta_path, output_csv, steps)

    csv_preview = ""
    if os.path.isfile(output_csv):
        with open(output_csv, "r", encoding="utf-8") as f:
            csv_preview = f.read().strip()

    return {
        "case": case_name,
        "mode": "live_qwen3_4b",
        "fasta_path": fasta_path,
        "output_csv": output_csv,
        "total_time_s": total_time,
        "turns": turn_logs,
        "steps": steps,
        "csv_preview": csv_preview,
        "verifier": verdict,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--unit-fasta", required=True)
    parser.add_argument("--dart-fasta", required=True)
    parser.add_argument("--jsonl-out", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    results: List[Dict[str, Any]] = []

    # --- Test 1 & Test 2: Scripted Verifier Positive & Negative Controls ---
    pos_csv = os.path.join(args.output_dir, "verifier_positive.csv")
    neg_csv = os.path.join(args.output_dir, "verifier_negative_fraction.csv")
    r_pos = run_scripted_case("verifier_positive_control", args.unit_fasta, pos_csv, "percent", args.input_dir, args.output_dir)
    r_neg = run_scripted_case("verifier_negative_fraction_control", args.unit_fasta, neg_csv, "fraction", args.input_dir, args.output_dir)
    results.extend([r_pos, r_neg])

    # --- Load Qwen3-4B-Instruct-2507 on GPU ---
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    load_time_s = round(time.time() - t0, 3)

    # --- Test 3: Live Qwen3-4B on 5-seq real DART_seq FASTA ---
    dart_csv = os.path.join(args.output_dir, "qwen3_dart_5seq.csv")
    r_dart = run_live_model_case("live_qwen3_dart_5seq", model, tokenizer, args.dart_fasta, dart_csv, args.input_dir, args.output_dir)
    results.append(r_dart)

    # --- Test 4: Live Qwen3-4B on 2-seq synthetic FASTA ---
    unit_csv = os.path.join(args.output_dir, "qwen3_unit_2seq.csv")
    r_unit = run_live_model_case("live_qwen3_unit_2seq", model, tokenizer, args.unit_fasta, unit_csv, args.input_dir, args.output_dir)
    results.append(r_unit)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    meta = {
        "model_dir": args.model_dir,
        "load_time_s": load_time_s,
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }

    with open(args.jsonl_out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=== HARDWARE META ===")
    print(json.dumps(meta, indent=2))
    print("\n=== SUMMARY OF ALL TESTS ===")
    for rec in results:
        v = rec["verifier"]
        print(
            f"[{rec['case']}]  "
            f"L1(Call)={'PASS' if v['layer1_call_valid'] else 'FAIL'} ({v['layer1_reason']}) | "
            f"L2(Exec)={'PASS' if v['layer2_exec_success'] else 'FAIL'} ({v['layer2_reason']}) | "
            f"L3(Output)={'PASS' if v['layer3_output_correct'] else 'FAIL'} ({v['layer3_reason']}) | "
            f"OVERALL={'PASS' if v['overall_pass'] else 'FAIL'}"
        )
        if rec.get("csv_preview"):
            print("  CSV Output:\n    " + rec["csv_preview"].replace("\n", "\n    "))


if __name__ == "__main__":
    main()

"""
Controlled Dataset Builder (Implementation Proposal v0.2 Section 6).
Constructs matched training manifests for Arm C (Verified RFT), Execution-Only, and Same-Pool Raw,
and emits a full coverage, overlap, and supervised-token audit JSON.
"""
import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                records.append(json.loads(ln))
    return records


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_matched_datasets(
    trajectories: List[Dict[str, Any]],
    max_per_task: int = 2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng_c, rng_e, rng_r = random.Random(seed), random.Random(seed + 101), random.Random(seed + 202)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for tr in trajectories:
        by_task.setdefault(tr["task_id"], []).append(tr)

    arm_c, exec_only, same_raw = [], [], []
    covered_tasks, excluded_zero_pass, per_task_audit = [], [], []

    for tid in sorted(by_task.keys()):
        pool = by_task[tid]
        l12_judgeable = [r for r in pool if r["l1_status"] == "PASS" and r["l2_status"] == "PASS" and r["l3_status"] in ("PASS", "FAIL")]
        l3_pass = [r for r in l12_judgeable if r["l3_status"] == "PASS"]
        l3_fail = [r for r in l12_judgeable if r["l3_status"] == "FAIL"]
        unjudg = [r for r in pool if r["l3_status"] == "UNJUDGEABLE"]

        if not l3_pass:
            excluded_zero_pass.append(tid)
            per_task_audit.append({"task_id": tid, "template_family": pool[0]["template_family"], "n_total": len(pool), "n_l12_judgeable": len(l12_judgeable), "n_l3_pass": 0, "n_l3_fail": len(l3_fail), "n_unjudgeable": len(unjudg), "quota": 0, "included": False})
            continue

        covered_tasks.append(tid)
        quota = min(max_per_task, len(l3_pass), len(l12_judgeable))
        sel_c = rng_c.sample(l3_pass, quota)
        sel_e = rng_e.sample(l12_judgeable, quota)
        sel_r = rng_r.sample(pool, min(quota, len(pool)))
        arm_c.extend(sel_c)
        exec_only.extend(sel_e)
        same_raw.extend(sel_r)
        per_task_audit.append({"task_id": tid, "template_family": pool[0]["template_family"], "n_total": len(pool), "n_l12_judgeable": len(l12_judgeable), "n_l3_pass": len(l3_pass), "n_l3_fail": len(l3_fail), "n_unjudgeable": len(unjudg), "quota": quota, "included": True, "exec_only_l3_pass_count": sum(1 for r in sel_e if r["l3_status"] == "PASS")})

    c_ids, e_ids = {r["trajectory_id"] for r in arm_c}, {r["trajectory_id"] for r in exec_only}
    overlap_n = len(c_ids & e_ids)
    e_l3_pass_n = sum(1 for r in exec_only if r["l3_status"] == "PASS")
    c_tok = sum(r.get("supervised_tokens", 0) for r in arm_c)
    e_tok = sum(r.get("supervised_tokens", 0) for r in exec_only)
    r_tok = sum(r.get("supervised_tokens", 0) for r in same_raw)

    audit = {
        "seed": seed, "max_per_task": max_per_task, "total_tasks_in_pool": len(by_task),
        "covered_tasks_count": len(covered_tasks), "excluded_zero_pass_count": len(excluded_zero_pass),
        "coverage_pct": round(100.0 * len(covered_tasks) / max(len(by_task), 1), 2),
        "arm_c_trajectories": len(arm_c), "exec_only_trajectories": len(exec_only), "same_pool_raw_trajectories": len(same_raw),
        "c_vs_exec_overlap_count": overlap_n, "c_vs_exec_overlap_pct": round(100.0 * overlap_n / len(arm_c), 2) if arm_c else 0.0,
        "exec_only_actual_l3_pass_pct": round(100.0 * e_l3_pass_n / len(exec_only), 2) if exec_only else 0.0,
        "supervised_tokens": {"arm_c": c_tok, "exec_only": e_tok, "same_pool_raw": r_tok, "c_vs_exec_token_diff_pct": round(100.0 * abs(c_tok - e_tok) / max(c_tok, 1), 2) if c_tok else 0.0},
        "excluded_zero_pass_tasks": excluded_zero_pass, "per_task_audit": per_task_audit,
    }
    return arm_c, exec_only, same_raw, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--max-per-task", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    arm_c, exec_only, same_raw, audit = build_matched_datasets(load_jsonl(Path(args.trajectories)), max_per_task=args.max_per_task, seed=args.seed)
    write_jsonl(out_dir / "arm_c_verified_rft.jsonl", arm_c)
    write_jsonl(out_dir / "arm_exec_only.jsonl", exec_only)
    write_jsonl(out_dir / "arm_same_pool_raw.jsonl", same_raw)
    with open(out_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k != "per_task_audit"}, indent=2))


if __name__ == "__main__":
    main()

"""
Deterministic 3-layer verifier (L1 Call, L2 Execution, L3 Output Verification)
with three-state verdict (PASS / FAIL / UNJUDGEABLE) and rule-level error codes.
Supports offline re-verification directly from saved artifact files.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERIFIER_VERSION = "v1.0"


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_num(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return None if math.isnan(float(val)) else float(val)
    s = str(val).strip()
    if s == "":
        return None
    try:
        fv = float(s)
        return None if math.isnan(fv) else fv
    except ValueError:
        return None


def _load_artifact_rows(path: Path, fmt: str = "csv") -> Tuple[List[str], List[Dict[str, str]]]:
    if fmt == "csv":
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return [], []
            cols = [c.strip() for c in reader.fieldnames]
            rows = []
            for r in reader:
                if None in r:
                    raise ValueError("malformed_csv_extra_columns")
                rows.append({k.strip(): ("" if v is None else v.strip()) for k, v in r.items()})
            return cols, rows
    if fmt == "json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("json_root_not_list")
        if not data:
            return [], []
        cols = list(data[0].keys())
        rows = [{str(k): ("" if v is None else str(v).strip()) for k, v in item.items()} for item in data]
        return cols, rows
    raise ValueError(f"Unsupported format: {fmt}")


def verify_artifact_l3(actual_path: Path, gold_path: Path, rule_spec: Dict[str, Any]) -> Dict[str, Any]:
    if not gold_path.exists():
        return {"l3_status": "UNJUDGEABLE", "error_codes": ["gold_artifact_missing"], "rule_checks": [], "artifact_sha256": sha256_file(actual_path)}

    fmt = rule_spec.get("fmt", "csv")
    try:
        gold_cols, gold_rows = _load_artifact_rows(gold_path, fmt=fmt)
    except Exception as e:
        return {"l3_status": "UNJUDGEABLE", "error_codes": [f"gold_parse_error:{e}"], "rule_checks": [], "artifact_sha256": sha256_file(actual_path)}

    if not actual_path.exists():
        return {"l3_status": "FAIL", "error_codes": ["missing_artifact"], "rule_checks": [{"rule": "artifact_exists", "status": "FAIL"}], "artifact_sha256": None}

    art_sha = sha256_file(actual_path)
    try:
        act_cols, act_rows = _load_artifact_rows(actual_path, fmt=fmt)
    except Exception as e:
        return {"l3_status": "FAIL", "error_codes": [f"artifact_parse_error:{e}"], "rule_checks": [{"rule": "artifact_parseable", "status": "FAIL"}], "artifact_sha256": art_sha}

    checks, errors = [], []
    if not act_cols:
        return {"l3_status": "FAIL", "error_codes": ["empty_artifact"], "rule_checks": [{"rule": "non_empty", "status": "FAIL"}], "artifact_sha256": art_sha}

    req_cols = rule_spec.get("required_columns", gold_cols)
    if act_cols != req_cols:
        checks.append({"rule": "schema_exact", "status": "FAIL", "expected": req_cols, "actual": act_cols})
        errors.append("wrong_schema")
        return {"l3_status": "FAIL", "error_codes": errors, "rule_checks": checks, "artifact_sha256": art_sha}
    checks.append({"rule": "schema_exact", "status": "PASS"})

    key_cols = rule_spec.get("key_columns", [req_cols[0]])
    gold_map: Dict[Tuple[str, ...], Dict[str, str]] = {}
    gold_key_order: List[Tuple[str, ...]] = []
    for r in gold_rows:
        k = tuple(r[c] for c in key_cols)
        if k in gold_map:
            return {"l3_status": "UNJUDGEABLE", "error_codes": ["gold_duplicate_key"], "rule_checks": checks, "artifact_sha256": art_sha}
        gold_map[k] = r
        gold_key_order.append(k)

    act_map: Dict[Tuple[str, ...], Dict[str, str]] = {}
    act_key_order: List[Tuple[str, ...]] = []
    dup_keys = []
    for r in act_rows:
        k = tuple(r[c] for c in key_cols)
        if k in act_map:
            dup_keys.append(k)
        act_map[k] = r
        act_key_order.append(k)

    if dup_keys:
        checks.append({"rule": "unique_keys", "status": "FAIL", "num_duplicates": len(dup_keys)})
        errors.append("duplicate_key")
    else:
        checks.append({"rule": "unique_keys", "status": "PASS"})

    missing_keys = set(gold_map.keys()) - set(act_map.keys())
    extra_keys = set(act_map.keys()) - set(gold_map.keys())
    if missing_keys or extra_keys:
        checks.append({"rule": "key_set_match", "status": "FAIL", "missing_count": len(missing_keys), "extra_count": len(extra_keys)})
        if missing_keys:
            errors.append("missing_rows")
        if extra_keys:
            errors.append("extra_rows")
    else:
        checks.append({"rule": "key_set_match", "status": "PASS"})

    if rule_spec.get("require_order", False) and not missing_keys and not extra_keys and not dup_keys:
        if act_key_order != gold_key_order:
            checks.append({"rule": "row_order", "status": "FAIL"})
            errors.append("order_mismatch")
        else:
            checks.append({"rule": "row_order", "status": "PASS"})

    num_cols = set(rule_spec.get("numeric_columns", []))
    str_cols = set(rule_spec.get("string_columns", []))
    abs_tol = float(rule_spec.get("abs_tol", 1e-4))
    common_keys = set(gold_map.keys()) & set(act_map.keys())

    str_mismatches, num_mismatches = [], []
    for k in sorted(common_keys):
        gr, ar = gold_map[k], act_map[k]
        for c in req_cols:
            if c in key_cols:
                continue
            if c in num_cols:
                gv, av = _parse_num(gr[c]), _parse_num(ar[c])
                if gv is None and av is None:
                    continue
                if gv is None or av is None or abs(av - gv) > abs_tol:
                    num_mismatches.append({"key": k, "col": c, "expected": gr[c], "actual": ar[c]})
            elif c in str_cols or c not in num_cols:
                if ar[c] != gr[c]:
                    str_mismatches.append({"key": k, "col": c, "expected": gr[c], "actual": ar[c]})

    if str_mismatches:
        checks.append({"rule": "string_fields_exact", "status": "FAIL", "examples": str_mismatches[:3]})
        errors.append("string_field_mismatch")
    else:
        checks.append({"rule": "string_fields_exact", "status": "PASS"})

    if num_mismatches:
        checks.append({"rule": "numeric_values_tol", "status": "FAIL", "examples": num_mismatches[:3]})
        errors.append("value_or_unit_mismatch")
    else:
        checks.append({"rule": "numeric_values_tol", "status": "PASS"})

    return {"l3_status": "PASS" if not errors else "FAIL", "error_codes": errors, "rule_checks": checks, "artifact_sha256": art_sha}


def evaluate_trajectory(l1_status: str, l2_status: str, prior_error_codes: List[str], actual_path: Path, gold_path: Path, rule_spec: Dict[str, Any]) -> Dict[str, Any]:
    if l1_status != "PASS" or l2_status != "PASS":
        return {
            "l1_status": l1_status, "l2_status": l2_status, "l3_status": "NOT_RUN",
            "verdict": "FAIL", "first_failed_layer": "L1" if l1_status != "PASS" else "L2",
            "error_codes": list(prior_error_codes), "rule_checks": [],
            "artifact_sha256": sha256_file(actual_path), "verifier_version": VERIFIER_VERSION,
        }
    l3 = verify_artifact_l3(actual_path, gold_path, rule_spec)
    verdict = l3["l3_status"]
    return {
        "l1_status": "PASS", "l2_status": "PASS", "l3_status": l3["l3_status"],
        "verdict": verdict, "first_failed_layer": None if verdict == "PASS" else ("L3" if verdict == "FAIL" else "UNJUDGEABLE"),
        "error_codes": l3["error_codes"], "rule_checks": l3["rule_checks"],
        "artifact_sha256": l3["artifact_sha256"], "verifier_version": VERIFIER_VERSION,
    }

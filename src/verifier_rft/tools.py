"""
Unified 9-tool orthogonal execution engine (7 tabular + 2 sequence tools) and TOOLS_SPEC v1.0.
Shared across general tabular, GEO expression, RefSeq/UniProt sequence, and synthetic clinical workflows.
"""
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_SPEC_VERSION = "v1.0"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "load_table",
            "description": "Load a CSV or TSV table from an authorized data reference into memory and return a table_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to the CSV or TSV file."},
                    "delimiter": {
                        "type": "string",
                        "enum": [",", "\t", " "],
                        "description": "Column delimiter (default ',').",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_rows",
            "description": (
                "Filter rows of a table by one or more conditions (all conditions combined with AND). "
                "Supports numeric/string comparisons, null checks, and column-to-column comparisons."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_id": {"type": "string", "description": "Input table_id."},
                    "conditions": {
                        "type": "array",
                        "description": "List of filter conditions applied with logical AND.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string", "description": "Target column name."},
                                "op": {
                                    "type": "string",
                                    "enum": ["==", "!=", "<", "<=", ">", ">=", "is_null", "not_null", "in"],
                                    "description": "Comparison operator.",
                                },
                                "value": {
                                    "description": "Literal scalar value (or list for 'in'). Omit for is_null/not_null."
                                },
                                "right_column": {
                                    "type": "string",
                                    "description": "Optional second column name to compare against instead of literal value.",
                                },
                            },
                            "required": ["column", "op"],
                        },
                    },
                },
                "required": ["table_id", "conditions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "join_tables",
            "description": "Join two tables on a shared key column (or left_on/right_on keys).",
            "parameters": {
                "type": "object",
                "properties": {
                    "left_table_id": {"type": "string"},
                    "right_table_id": {"type": "string"},
                    "on": {"type": "string", "description": "Join key column name when identical in both tables."},
                    "left_on": {"type": "string", "description": "Left join key (optional if 'on' is set)."},
                    "right_on": {"type": "string", "description": "Right join key (optional if 'on' is set)."},
                    "how": {
                        "type": "string",
                        "enum": ["inner", "left"],
                        "description": "Join type (default 'inner').",
                    },
                },
                "required": ["left_table_id", "right_table_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transform_column",
            "description": (
                "Create or overwrite a column via numeric/unit transformation: "
                "log2_1p (log2(x+1)), log2, scale (x*factor+offset), "
                "add/sub/mul/div between two columns (col_a op col_b), or round."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_id": {"type": "string"},
                    "op": {
                        "type": "string",
                        "enum": ["log2_1p", "log2", "scale", "add", "sub", "mul", "div", "round"],
                    },
                    "col_a": {"type": "string", "description": "Primary input column name."},
                    "col_b": {"type": "string", "description": "Second input column name (for add/sub/mul/div)."},
                    "factor": {"type": "number", "description": "Multiplier for 'scale' (default 1.0)."},
                    "offset": {"type": "number", "description": "Additive offset for 'scale' (default 0.0)."},
                    "decimals": {"type": "integer", "description": "Decimal places for 'round' (default 4)."},
                    "out_col": {"type": "string", "description": "Name of output column."},
                },
                "required": ["table_id", "op", "col_a", "out_col"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "group_aggregate",
            "description": "Group a table by one or more key columns and compute declared aggregations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_id": {"type": "string"},
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of grouping column names.",
                    },
                    "aggregations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string", "description": "Input column to aggregate."},
                                "agg": {"type": "string", "enum": ["count", "mean", "sum", "min", "max", "median"]},
                                "out_col": {"type": "string", "description": "Output column name."},
                            },
                            "required": ["column", "agg", "out_col"],
                        },
                    },
                },
                "required": ["table_id", "group_by", "aggregations"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sort_and_select",
            "description": (
                "Sort rows by one or more columns (with explicit tie-breakers) and optionally "
                "keep the top_k rows overall or top_k rows per group_by key."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_id": {"type": "string"},
                    "sort_by": {
                        "type": "array",
                        "description": "Ordered list of sort keys and directions.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string"},
                                "order": {"type": "string", "enum": ["asc", "desc"]},
                            },
                            "required": ["column", "order"],
                        },
                    },
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional group columns to select top_k rows within each group.",
                    },
                    "top_k": {"type": "integer", "description": "Optional maximum rows to keep (overall or per group)."},
                },
                "required": ["table_id", "sort_by"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_table",
            "description": "Export a table to CSV or JSON with exact column names and order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_id": {"type": "string"},
                    "output_path": {"type": "string", "description": "Destination path inside the task workspace."},
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact ordered list of columns to write.",
                    },
                    "fmt": {"type": "string", "enum": ["csv", "json"], "description": "Output format (default 'csv')."},
                    "missing_rep": {
                        "type": "string",
                        "description": "String representation for missing values in CSV (default '').",
                    },
                },
                "required": ["table_id", "output_path", "columns"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_fasta",
            "description": "Read an authorized FASTA file and register its sequences under a seq_id handle.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fasta_path": {"type": "string", "description": "Path to input FASTA file."}
                },
                "required": ["fasta_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_seq_metrics",
            "description": (
                "Compute sequence metrics (length, gc_percent, gc_fraction, or motif_count) for a registered FASTA "
                "and return a table_id usable by all tabular tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seq_id": {"type": "string", "description": "Handle returned by read_fasta."},
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["length", "gc_percent", "gc_fraction"]},
                        "description": "Metrics to include as columns alongside sequence_id.",
                    },
                },
                "required": ["seq_id", "metrics"],
            },
        },
    },
]

ALLOWED_TOOLS = {t["function"]["name"] for t in TOOLS_SPEC}


def _coerce_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return val
    s = str(val).strip()
    if s == "" or s.upper() in ("NA", "NAN", "NULL", "NONE"):
        return None
    try:
        iv = int(s)
        if str(iv) == s:
            return iv
    except ValueError:
        pass
    try:
        fv = float(s)
        if not math.isnan(fv):
            return fv
    except ValueError:
        pass
    return s


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _compare(left: Any, op: str, right: Any) -> bool:
    if op == "is_null":
        return left is None
    if op == "not_null":
        return left is not None
    if left is None:
        return False
    if op == "in":
        if not isinstance(right, list):
            raise ValueError("'in' operator requires a list value")
        return left in right
    if right is None:
        return False
    if _is_num(left) and _is_num(right):
        lv, rv = float(left), float(right)
    else:
        lv, rv = str(left), str(right)
    if op == "==":
        return lv == rv
    if op == "!=":
        return lv != rv
    if op == "<":
        return lv < rv
    if op == "<=":
        return lv <= rv
    if op == ">":
        return lv > rv
    if op == ">=":
        return lv >= rv
    raise ValueError(f"Unsupported operator: {op}")


class ToolSandbox:
    def __init__(self, workspace_dir: Path, allowed_read_dirs: List[Path]):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_read_dirs = [Path(d).resolve() for d in allowed_read_dirs] + [self.workspace_dir]
        self.tables: Dict[str, Tuple[List[str], List[Dict[str, Any]]]] = {}
        self.seqs: Dict[str, List[Tuple[str, str]]] = {}
        self._table_counter = 0
        self._seq_counter = 0

    def _new_table_id(self, cols: List[str], rows: List[Dict[str, Any]]) -> str:
        self._table_counter += 1
        tid = f"tbl_{self._table_counter}"
        self.tables[tid] = (list(cols), rows)
        return tid

    def _check_read_path(self, path_str: str) -> Path:
        p = Path(path_str).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {path_str}")
        if not any(str(p).startswith(str(d)) for d in self.allowed_read_dirs):
            raise PermissionError(f"Read path outside authorized directories: {path_str}")
        return p

    def _check_write_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.workspace_dir / p).resolve()
        else:
            p = p.resolve()
        if not str(p).startswith(str(self.workspace_dir)):
            raise PermissionError(f"Write path outside task workspace: {path_str}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _get_table(self, tid: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        if tid not in self.tables:
            raise KeyError(f"Unknown table_id: {tid}")
        return self.tables[tid]

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "load_table":
            return self._load_table(args)
        if name == "filter_rows":
            return self._filter_rows(args)
        if name == "join_tables":
            return self._join_tables(args)
        if name == "transform_column":
            return self._transform_column(args)
        if name == "group_aggregate":
            return self._group_aggregate(args)
        if name == "sort_and_select":
            return self._sort_and_select(args)
        if name == "export_table":
            return self._export_table(args)
        if name == "read_fasta":
            return self._read_fasta(args)
        if name == "compute_seq_metrics":
            return self._compute_seq_metrics(args)
        raise ValueError(f"Unknown tool: {name}")

    def _load_table(self, args: Dict[str, Any]) -> Dict[str, Any]:
        p = self._check_read_path(args["path"])
        delim = args.get("delimiter", "\t" if p.suffix.lower() == ".tsv" else ",")
        rows = []
        with open(p, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            if not reader.fieldnames:
                raise ValueError(f"Empty or headerless table: {p}")
            cols = [c.strip() for c in reader.fieldnames]
            for raw in reader:
                rows.append({c.strip(): _coerce_value(v) for c, v in raw.items() if c is not None})
        tid = self._new_table_id(cols, rows)
        return {"table_id": tid, "columns": cols, "num_rows": len(rows), "sample_rows": rows[:2]}

    def _filter_rows(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cols, rows = self._get_table(args["table_id"])
        conds = args["conditions"]
        if not isinstance(conds, list):
            raise ValueError("conditions must be a list")
        for c in conds:
            if c["column"] not in cols:
                raise KeyError(f"Column not found: {c['column']}")
            if "right_column" in c and c["right_column"] and c["right_column"] not in cols:
                raise KeyError(f"Right column not found: {c['right_column']}")
        kept = []
        for r in rows:
            ok = True
            for c in conds:
                lv = r.get(c["column"])
                rv = r.get(c["right_column"]) if c.get("right_column") else c.get("value")
                if not _compare(lv, c["op"], rv):
                    ok = False
                    break
            if ok:
                kept.append(dict(r))
        tid = self._new_table_id(cols, kept)
        return {"table_id": tid, "columns": cols, "num_rows": len(kept)}

    def _join_tables(self, args: Dict[str, Any]) -> Dict[str, Any]:
        lcols, lrows = self._get_table(args["left_table_id"])
        rcols, rrows = self._get_table(args["right_table_id"])
        left_on = args.get("left_on") or args.get("on")
        right_on = args.get("right_on") or args.get("on")
        how = args.get("how", "inner")
        if not left_on or not right_on:
            raise ValueError("Specify 'on' or both 'left_on' and 'right_on'")
        if left_on not in lcols or right_on not in rcols:
            raise KeyError(f"Join key missing: left_on={left_on}, right_on={right_on}")

        r_index: Dict[Any, List[Dict[str, Any]]] = {}
        for rr in rrows:
            r_index.setdefault(rr.get(right_on), []).append(rr)

        out_cols = list(lcols)
        rename_map = {}
        for rc in rcols:
            if rc == right_on and right_on == left_on:
                continue
            target = rc if rc not in out_cols else f"{rc}_right"
            rename_map[rc] = target
            out_cols.append(target)

        out_rows = []
        for lr in lrows:
            matches = r_index.get(lr.get(left_on), [])
            if matches:
                for rr in matches:
                    merged = dict(lr)
                    for rc, target in rename_map.items():
                        merged[target] = rr.get(rc)
                    out_rows.append(merged)
            elif how == "left":
                merged = dict(lr)
                for target in rename_map.values():
                    merged[target] = None
                out_rows.append(merged)
        tid = self._new_table_id(out_cols, out_rows)
        return {"table_id": tid, "columns": out_cols, "num_rows": len(out_rows)}

    def _transform_column(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cols, rows = self._get_table(args["table_id"])
        op = args["op"]
        col_a = args["col_a"]
        col_b = args.get("col_b")
        out_col = args["out_col"]
        if col_a not in cols:
            raise KeyError(f"Column not found: {col_a}")
        if op in ("add", "sub", "mul", "div") and (not col_b or col_b not in cols):
            raise KeyError(f"Second column required and must exist: {col_b}")

        out_cols = list(cols)
        if out_col not in out_cols:
            out_cols.append(out_col)

        out_rows = []
        for r in rows:
            nr = dict(r)
            a = r.get(col_a)
            if not _is_num(a):
                nr[out_col] = None
            elif op == "log2_1p":
                if a <= -1:
                    raise ValueError(f"log2_1p domain error: {a}")
                nr[out_col] = math.log2(float(a) + 1.0)
            elif op == "log2":
                if a <= 0:
                    raise ValueError(f"log2 domain error: {a}")
                nr[out_col] = math.log2(float(a))
            elif op == "scale":
                nr[out_col] = float(a) * float(args.get("factor", 1.0)) + float(args.get("offset", 0.0))
            elif op == "round":
                nr[out_col] = round(float(a), int(args.get("decimals", 4)))
            else:
                b = r.get(col_b)
                if not _is_num(b):
                    nr[out_col] = None
                elif op == "add":
                    nr[out_col] = float(a) + float(b)
                elif op == "sub":
                    nr[out_col] = float(a) - float(b)
                elif op == "mul":
                    nr[out_col] = float(a) * float(b)
                elif op == "div":
                    nr[out_col] = None if float(b) == 0.0 else float(a) / float(b)
            out_rows.append(nr)
        tid = self._new_table_id(out_cols, out_rows)
        return {"table_id": tid, "columns": out_cols, "num_rows": len(out_rows)}

    def _group_aggregate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cols, rows = self._get_table(args["table_id"])
        gcols = args["group_by"]
        aggs = args["aggregations"]
        for g in gcols:
            if g not in cols:
                raise KeyError(f"Group column not found: {g}")
        for a in aggs:
            if a["column"] not in cols:
                raise KeyError(f"Agg column not found: {a['column']}")

        groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(tuple(r.get(g) for g in gcols), []).append(r)

        out_cols = list(gcols) + [a["out_col"] for a in aggs]
        out_rows = []
        for key, grows in groups.items():
            nr = {g: kv for g, kv in zip(gcols, key)}
            for a in aggs:
                vals = [gr.get(a["column"]) for gr in grows if gr.get(a["column"]) is not None]
                agg_fn = a["agg"]
                if agg_fn == "count":
                    nr[a["out_col"]] = len(vals)
                else:
                    nums = [float(v) for v in vals if _is_num(v)]
                    if not nums:
                        nr[a["out_col"]] = None
                    elif agg_fn == "mean":
                        nr[a["out_col"]] = sum(nums) / len(nums)
                    elif agg_fn == "sum":
                        nr[a["out_col"]] = sum(nums)
                    elif agg_fn == "min":
                        nr[a["out_col"]] = min(nums)
                    elif agg_fn == "max":
                        nr[a["out_col"]] = max(nums)
                    elif agg_fn == "median":
                        s = sorted(nums)
                        mid = len(s) // 2
                        nr[a["out_col"]] = s[mid] if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0
            out_rows.append(nr)
        tid = self._new_table_id(out_cols, out_rows)
        return {"table_id": tid, "columns": out_cols, "num_rows": len(out_rows)}

    def _sort_and_select(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cols, rows = self._get_table(args["table_id"])
        sort_by = args["sort_by"]
        gcols = args.get("group_by") or []
        top_k = args.get("top_k")
        for s in sort_by:
            if s["column"] not in cols:
                raise KeyError(f"Sort column not found: {s['column']}")
        for g in gcols:
            if g not in cols:
                raise KeyError(f"Group column not found: {g}")

        def sort_rows(sub_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            res = [dict(r) for r in sub_rows]
            for spec in reversed(sort_by):
                col = spec["column"]
                rev = spec["order"] == "desc"
                non_null = [r for r in res if r.get(col) is not None]
                nulls = [r for r in res if r.get(col) is None]
                non_null.sort(
                    key=lambda r: (0, float(r[col])) if _is_num(r[col]) else (1, str(r[col])),
                    reverse=rev,
                )
                res = non_null + nulls
            return res[:top_k] if isinstance(top_k, int) and top_k > 0 else res

        if gcols:
            groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
            for r in rows:
                groups.setdefault(tuple(r.get(g) for g in gcols), []).append(r)
            out_rows = []
            for key in sorted(groups.keys(), key=lambda k: tuple("" if x is None else str(x) for x in k)):
                out_rows.extend(sort_rows(groups[key]))
        else:
            out_rows = sort_rows(rows)

        tid = self._new_table_id(cols, out_rows)
        return {"table_id": tid, "columns": cols, "num_rows": len(out_rows)}

    def _export_table(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cols, rows = self._get_table(args["table_id"])
        out_cols = args["columns"]
        for c in out_cols:
            if c not in cols:
                raise KeyError(f"Export column not found: {c}")
        out_p = self._check_write_path(args["output_path"])
        fmt = args.get("fmt", "csv")
        missing_rep = args.get("missing_rep", "")

        if fmt == "csv":
            with open(out_p, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(out_cols)
                for r in rows:
                    row_vals = []
                    for c in out_cols:
                        v = r.get(c)
                        if v is None:
                            row_vals.append(missing_rep)
                        elif isinstance(v, float):
                            row_vals.append(f"{v:.6g}" if abs(v) >= 1e-4 or v == 0 else f"{v:.6f}")
                        else:
                            row_vals.append(str(v))
                    writer.writerow(row_vals)
        elif fmt == "json":
            payload = [{c: r.get(c) for c in out_cols} for r in rows]
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        else:
            raise ValueError(f"Unsupported export fmt: {fmt}")

        return {"output_path": str(out_p), "num_rows": len(rows), "columns": out_cols}

    def _read_fasta(self, args: Dict[str, Any]) -> Dict[str, Any]:
        p = self._check_read_path(args["fasta_path"])
        recs = []
        cur_id, cur_seq = None, []
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith(">"):
                    if cur_id is not None:
                        recs.append((cur_id, "".join(cur_seq).upper()))
                    cur_id = ln[1:].split()[0]
                    cur_seq = []
                else:
                    cur_seq.append(ln)
            if cur_id is not None:
                recs.append((cur_id, "".join(cur_seq).upper()))
        self._seq_counter += 1
        sid = f"seq_{self._seq_counter}"
        self.seqs[sid] = recs
        return {"seq_id": sid, "num_sequences": len(recs), "sequence_ids": [r[0] for r in recs[:10]]}

    def _compute_seq_metrics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        sid = args["seq_id"]
        if sid not in self.seqs:
            raise KeyError(f"Unknown seq_id: {sid}")
        metrics = args["metrics"]
        cols = ["sequence_id"] + list(metrics)
        rows = []
        for rec_id, seq in self.seqs[sid]:
            valid = [c for c in seq if c in "ACGT"]
            gc_frac = (sum(1 for c in valid if c in "GC") / len(valid)) if valid else 0.0
            row: Dict[str, Any] = {"sequence_id": rec_id}
            for m in metrics:
                if m == "length":
                    row["length"] = len(seq)
                elif m == "gc_percent":
                    row["gc_percent"] = round(gc_frac * 100.0, 4)
                elif m == "gc_fraction":
                    row["gc_fraction"] = round(gc_frac, 6)
            rows.append(row)
        tid = self._new_table_id(cols, rows)
        return {"table_id": tid, "columns": cols, "num_rows": len(rows)}

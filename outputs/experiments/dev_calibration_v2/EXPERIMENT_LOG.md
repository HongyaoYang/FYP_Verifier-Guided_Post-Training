# Week 3–4 Arm A Dev Calibration Log — Round 2 (2026-12-17)

- **Slurm Job ID**: `3343831` (XJTLU HPC `gpudebug`, `NVIDIA GeForce RTX 3090`, 24 GB)
- **Model**: `Qwen3-4B-Instruct-2507` (`bfloat16`, `TOOLS_SPEC v1.0`, `temperature=0.7`, `K=2`, 36 tasks = 72 multi-turn trajectories)
- **Change vs Round 1 (`Job 3343754`)**: Added sequential `table_id` instruction in `SYSTEM_PROMPT` + multi-turn tool-error feedback (no hard abort on first tool error).

## 1. Round 1 vs Round 2 Comparison (Same 36 Dev Tasks, 9 Template Families)

| Metric | Round 1 (`Job 3343754`) | Round 2 (`Job 3343831`) | Delta |
| --- | --- | --- | --- |
| **L1 Call Validity** | `100.0 %` (72/72) | `91.67 %` (66/72) | -8.33 pp (6 format errors on `geo_paired_log2fc`) |
| **L2 Sandbox Execution** | `45.83 %` (33/72) | **`66.67 %`** (48/72) | **+20.84 pp** |
| **L3 `pass@1`** | `22.22 %` (16/72) | **`31.94 %`** (23/72) | **+9.72 pp** |
| **L3 `pass@2`** | `27.78 %` (10/36) | **`38.89 %`** (14/36) | **+11.11 pp** (inside `35–65 %` target) |
| **Silent Error Rate (`L3 FAIL \| L1&L2 PASS`)** | `51.52 %` (17/33) | **`52.08 %`** (25/48) | **+0.56 pp** (well above `20–30 %` target) |
| **UNJUDGEABLE** | `0` (0/72) | **`0`** (0/72) | 0 bad tasks / verifier faults |
| Mean Turns / Mean Latency | `5.39` / `18.39 s` | `8.03` / `27.61 s` | Longer full trajectories completing L2 |

## 2. Per-Family Breakdown (Round 2)

| Template Family | L1 % | L2 % | L3 `pass@1` | L3 `pass@2` | Silent Error Rate (`L3 FAIL \| L1&L2`) | Dominant Failure Mode |
| --- | --- | --- | --- | --- | --- | --- |
| `geo_group_log2_topk` | 100.0 | 100.0 | **100.0%** | 100.0% | 0.0% (`0/8`) | None (jumped from 37.5% → 100%) |
| `geo_json_group_stats` | 100.0 | 100.0 | **100.0%** | 100.0% | 0.0% (`0/8`) | None |
| `tab_ratio_plate_top1` | 100.0 | 75.0 | **50.0%** | 75.0% | **33.3%** (`2/6`) | L3 boundary/ratio mismatch (2), missing file (2) |
| `geo_counts_scaled_summary` | 100.0 | 50.0 | **25.0%** | 50.0% | **50.0%** (`2/4`) | Missing file (3), L3 `missing_rows` + value mismatch (2) |
| `geo_paired_log2fc` | 25.0 | 12.5 | **12.5%** | 25.0% | 0.0% (`0/1`) | JSON/tag format error (6) |
| `refseq_annotation_group_summary` | 100.0 | 100.0 | **0.0%** | 0.0% | **100.0%** (`8/8`) | Inverted filter → fell back to unfiltered `tbl_3`! |
| `refseq_gc_unit_filter` | 100.0 | 100.0 | **0.0%** | 0.0% | **100.0%** (`8/8`) | Strict `>`/`<` instead of inclusive `>=`/`<=` |
| `tab_window_latest_per_event` | 100.0 | 62.5 | **0.0%** | 0.0% | **100.0%** (`5/5`) | Strict `>`/`<` window + null leak |
| `tab_unit_norm_batch_window` | 100.0 | 0.0 | **0.0%** | 0.0% | N/A (`0/0`) | Used `op='mul'` with scalar `factor` instead of `op='scale'` |

## 3. Empirical Scientific Findings (Ready for Series C & D)

1. **Four authentic, non-trivial L3 silent failure classes observed** (`25/48 = 52.1 %` of all L1+L2-passing trajectories):
   - **Inclusive boundary drift** (`refseq_gc_unit_filter`, `tab_window_latest_per_event`): model writes `>`/`<` instead of `>=`/`<=`, silently dropping boundary records.
   - **Silent fallback to unfiltered table** (`refseq_annotation_group_summary`): model inverted `exclude` into `filter_rows(qc != 'PASS')`, got 0 rows, and silently aggregated the unfiltered table `tbl_3` instead!
   - **Null/unit/ID corruption** (`tab_ratio_plate_top1`, `geo_counts_scaled_summary`, `tab_window_latest_per_event`).
2. **Matched-coverage audit (`dataset_builder.py`)**:
   - Token-budget matching between Arm C and Execution-Only achieved **`0.24 %` difference** (`16,487` vs `16,527` supervised tokens).
   - At `K=2`, overlap on covered tasks is high (`95.65 %`), confirming that **Series C requires `K = 8–12` rollouts/task** so individual tasks yield BOTH passing and L2-pass/L3-fail trajectories.
3. **Next Engineering Step**:
   - Build **Batched GPU Rollout Backend** (left-padded batching in `transformers`, ~4–6× speedup on RTX 3090/4090 without `vLLM`) + **Arm B Gold Reference Demonstration Generator**, then run an end-to-end 4-arm mini-pipeline smoke test before scaling to Series C.

# Week 3–4 Arm A Dev Calibration Log — Round 1 (2026-12-17)

- **Slurm Job ID**: `3343754` (XJTLU HPC `gpudebug`, `NVIDIA GeForce RTX 3090`, 24 GB)
- **Model**: `Qwen3-4B-Instruct-2507` (`bfloat16`, `TOOLS_SPEC v1.0`, `temperature=0.7`, `K=2` rollouts/task)
- **Benchmark**: 36 goal-oriented Dev tasks across 9 distinct template families (RefSeq 2, Real GEO `GSE52778`/`GSE60450` 4, General Scientific Tabular 3; UniProt & Synthetic Clinical strictly reserved for frozen OOD).

## 1. Overall Calibration Summary (72 Multi-Turn Trajectories)

| Metric | Result | Target / Notes |
| --- | --- | --- |
| Total Trajectories / Tasks | `72` / `36` | 9 families × 4 tasks × `K=2` |
| **L1 Call Validity** | **`100.0 %`** (`72/72`) | Native Qwen3 9-tool interface 100% stable |
| **L2 Sandbox Execution** | **`45.83 %`** (`33/72`) | Depressed by parallel dependent-call `table_id` hallucination (fixable in Round 2) |
| **L3 Pass@1** | **`22.22 %`** (`16/72`) | `pass@2 = 27.78 %`; covered tasks (`≥1` L3 PASS): `10/36` |
| **Silent Error Rate (`L3 FAIL \| L1&L2 PASS`)** | **`51.52 %`** (`17/33`) | Exceeds `20–30 %` target — rich real silent error signal |
| **UNJUDGEABLE** | **`0`** (`0/72`) | Verifier & gold artifacts 100% clean |
| Mean Turns / Mean Latency | `5.39` turns / `18.39 s` | Serial `transformers` on RTX 3090 (22m35s total) |

## 2. Per-Family Breakdown (9 Template Families)

| Template Family | Domain | L1 % | L2 % | L3 pass@1 | L3 pass@2 | Silent Error Rate (`L3 FAIL \| L1&L2`) | Mean Latency | Dominant Failure Cause |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `geo_json_group_stats` | GEO (`GSE52778`, JSON) | 100.0 | 100.0 | **100.0%** | 100.0% | 0.0% (`0/8`) | 23.79 s | None (all PASS) |
| `geo_group_log2_topk` | GEO (`GSE52778`) | 100.0 | 37.5 | **37.5%** | 50.0% | 0.0% (`0/3`) | 19.59 s | `join_tables:KeyError` (4) |
| `tab_ratio_plate_top1` | Tabular | 100.0 | 50.0 | **37.5%** | 75.0% | **25.0%** (`1/4`) | 22.85 s | `output_file_not_created` (3), L3 mismatch (1) |
| `geo_counts_scaled_summary` | GEO (`GSE60450`) | 100.0 | 50.0 | **25.0%** | 25.0% | **50.0%** (`2/4`) | 24.04 s | `output_file_not_created` (4), `missing_rows` + value mismatch (2) |
| `refseq_gc_unit_filter` | RefSeq | 100.0 | 100.0 | **0.0%** | 0.0% | **100.0%** (`8/8`) | 17.14 s | `missing_rows` (8 — inclusive bound bug `>`/`<`) |
| `refseq_annotation_group_summary` | RefSeq + CSV | 100.0 | 37.5 | **0.0%** | 0.0% | **100.0%** (`3/3`) | 16.44 s | `join_tables:KeyError` (3), `extra_rows` + value mismatch (3) |
| `tab_window_latest_per_event` | Tabular Time-Window | 100.0 | 37.5 | **0.0%** | 0.0% | **100.0%** (`3/3`) | 18.70 s | `transform_column:KeyError` (5), boundary/null L3 fail (3) |
| `geo_paired_log2fc` | GEO (`GSE52778`) | 100.0 | 0.0 | **0.0%** | 0.0% | N/A (`0/0`) | 11.23 s | `join_tables:KeyError` (8 — guessed `table_id`) |
| `tab_unit_norm_batch_window` | Tabular | 100.0 | 0.0 | **0.0%** | 0.0% | N/A (`0/0`) | 11.70 s | `transform_column:KeyError` (8 — guessed `table_id`) |

## 3. Root-Cause Diagnosis & Round 2 Action Plan

1. **L2 `KeyError` bottleneck (`28/39` of all L2 failures)**:
   - Qwen3 batched dependent calls in the same turn and hallucinated unreturned handles (e.g., `filtered_tbl_1`, `tbl_gc`, `filter_1`).
   - **Fix for Round 2**: Add an explicit 1-line instruction in `SYSTEM_PROMPT` to call dependent table tools sequentially (wait for returned `table_id` before referencing it).
2. **Rich L3 silent errors confirmed (`17/33 = 51.5%`)**:
   - Across 5 distinct families, Layer 3 caught real silent bugs (`missing_rows`, `extra_rows`, `value_or_unit_mismatch`, `string_field_mismatch`, `duplicate_key`) on trajectories that passed both L1 and L2 cleanly.
3. **Next Step (Round 2)**:
   - Apply the sequential-`table_id` prompt fix in `rollout.py` and re-run the 36-task Dev calibration (`K=2` or `K=4`) to verify L2 rises to ~80%+ and overall L3 `pass@1` lands cleanly inside the `35–65 %` target band with `20–40 %` silent error rate and high covered-task rate (`≥ 70 %` of tasks having `≥ 1` L3 PASS).

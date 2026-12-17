# Week 1–2 Vertical Slice Experiment Log (2026-12-17)

- **Slurm Job ID**: `3343673` (XJTLU HPC `gpudebug`, `NVIDIA GeForce RTX 3090`, 24 GB)
- **Model**: `Qwen3-4B-Instruct-2507` (`bfloat16`, native `tools=TOOLS_SPEC`, `temperature=0.7`, `K=6` rollouts/task)
- **Codebase**: `src/verifier_rft/{tools.py, verifier.py, rollout.py}` (`TOOLS_SPEC v1.0`, `VERIFIER_VERSION v1.0`) + `scripts/vertical_slice_week1.py`

## 1. Automated Unit Tests (7/7 PASS)

| Test | Expected | Actual Result |
| --- | --- | --- |
| `geo_exact_9tool_replay` | `L3 PASS` | `PASS` (`[]`) |
| `geo_l2pass_l3fail_missing_status_filter` | `L3 FAIL` | `FAIL` (`missing_rows`, `extra_rows`) |
| `clinical_exact_9tool_replay` | `L3 PASS` | `PASS` (`[]`) |
| `clinical_equivalence_row_order_and_int_float` | `L3 PASS` | `PASS` (`[]`) |
| `clinical_l2pass_l3fail_null_lab_leak` | `L3 FAIL` | `FAIL` (`string_field_mismatch`, `value_or_unit_mismatch`) |
| `clinical_l2pass_l3fail_unit_corrupted` | `L3 FAIL` | `FAIL` (`string_field_mismatch`) |
| `empty_artifact_rejected` | `L3 FAIL` | `FAIL` (`empty_artifact`) |

## 2. Live Qwen3-4B GPU Rollouts (12 Multi-Turn Trajectories)

| Task (`template_family`) | Data Source | N | L1 Pass | L2 Pass | L3 Pass | Silent Error Rate (`L3 FAIL \| L1&L2 PASS`) | Mean Turns | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `geo_dex_summary_v1` (`geo_group_summary`) | Real `GSE52778_All_Sample_FPKM_Matrix.txt` (25 genes × 16 samples + 4 QC edge rows) | 6 | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) | 0.0% | 9.0 | 29.49 s |
| `clinical_visit_lab_v1` (`clinical_visit_lab_window`) | Synthetic dev tables (`visits.csv` 8 visits, `labs.csv` 21 labs with boundaries/nulls/ties/mixed units) | 6 | 6/6 (100%) | 6/6 (100%) | 0/6 (0%) | **100.0% (6/6)** | 8.0 | 26.58 s |

## 3. Root-Cause Case Study: Natural L2-PASS / L3-FAIL Silent Boundary Error

On **6 out of 6** `clinical_visit_lab_v1` rollouts, Qwen3-4B executed all 8 turns cleanly with zero tool or runtime errors (`L1=PASS`, `L2=PASS`, valid CSV exported with exact schema), yet failed Layer 3 on Turn 5 by translating the inclusive window `0 <= hours_since_visit <= 24` into strict inequalities:

```json
{"column": "hours_since_visit", "op": ">", "value": 0},
{"column": "hours_since_visit", "op": "<", "value": 24}
```

**Downstream silent scientific corruption caught by Layer 3**:
1. Visit `V004` (only qualifying glucose lab `L301` at exact `0.0 h`) was silently dropped (`missing_rows: 1`).
2. Visit `V002` (latest qualifying glucose lab `L107` at exact `24.0 h`, `142.0 mg/dL`) silently fell back to an older lab `L108` (`10.0 h`, `135 mg/dL`) (`string_field_mismatch` + `value_or_unit_mismatch`).

## 4. Key Takeaways for Week 3–4 Dev Calibration (36 Tasks, Job 3343754)

1. **9-tool engine validated**: The exact same 7 tabular tools solved both real GEO multi-table RNA-seq analysis and synthetic clinical visit-lab time-window selection without any domain-specific one-off tools (`12/12` L1/L2 pass).
2. **Prompting & difficulty calibration**: Step-by-step prompts yield 100% L3 pass; Week 3–4 switches to goal-oriented prompts across 9 template families (`build_dev_benchmark.py` + `run_dev_calibration.py`).
3. **Throughput calibration**: Multi-step 8–9 turn trajectories averaged **`26.6–29.5 s/trajectory`** serially under `transformers` on RTX 3090 — confirming that plugging in **vLLM / batched generation** before Series C (~10,000 trajectories) is essential.

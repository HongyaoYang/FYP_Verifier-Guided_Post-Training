# End-to-End 4-Arm Closed-Loop Smoke Test Log (2026-12-17)

- **Slurm Job ID**: `3343956` (XJTLU HPC `gpudebug`, `NVIDIA GeForce RTX 3090`, 24 GB, total runtime `34m19s`, exit code `0`)
- **Pipeline**: `scripts/run_mini_4arm_e2e.py` using `src/verifier_rft/{tools.py, verifier.py, rollout.py, gold_demos.py, dataset_builder.py, trainer.py}`
- **Split**: Zero-leakage split of the 36 Dev tasks (9 template families): **27 Mini-Train** (3/family) vs **9 Frozen Mini-Test** (1/family).

## 1. Stage-by-Stage Engineering Verification

| Stage | Metric | Result |
| --- | --- | --- |
| **Stage 1: Batched GPU Rollout (`bs=9`, `K=4`)** | 108 trajectories (`27 × 4`) | `947.58 s` (**`8.77 s/traj`**, **3.15× faster** than serial `27.61 s/traj`); L1 `100/108` (`92.6%`), L2 `71/108` (`65.7%`), L3 `29/108` (`26.9%`), **Silent Error Rate `59.15%` (`42/71`)** |
| **Stage 2: Dataset Builder + Gold Demos** | Covered tasks / Token match | Covered `9/27` (`33.3%`), Arm C = `17` trajs, Exec-Only = `17` trajs (overlap `58.8%`, Exec-Only actual L3 pass `88.2%`), Arm B = `27/27` verified gold demos (`100%` L3 PASS) |
| **Stage 3: Controlled LoRA Training (`r=16`)** | Matched tokens / Peak VRAM / Time | Arm C: `40,653` tok, `15.70 GiB`, `141.1 s`; Exec-Only: `41,310` tok, `15.70 GiB`, `136.5 s`; Arm B: `41,176` tok, `14.83 GiB`, `165.6 s` |
| **Stage 4: Frozen Held-Out Eval (9 unseen tasks, greedy)** | L1 / L2 / L3 / Silent Error | See Table 2 below |

## 2. Four-Arm Frozen Held-Out Comparison (9 Unseen Tasks, 1 per Family)

| Arm | L1 Pass | L2 Pass | L3 Pass (Acc %) | Silent Error Rate (`L3 FAIL \| L1&L2 PASS`) | Δ vs Arm A |
| --- | --- | --- | --- | --- | --- |
| **Arm A (Original Qwen3-4B)** | 9/9 | 8/9 | **3/9 (`33.33 %`)** | `62.50 %` (`5/8`) | — |
| **Arm B (Standard SFT, 27 demos)** | 9/9 | 9/9 | **9/9 (`100.00 %`)** | `0.00 %` (`0/9`) | `+66.67 pp` |
| **Execution-Only (17 trajs, 9 covered tasks)** | 9/9 | 9/9 | **4/9 (`44.44 %`)** | `55.56 %` (`5/9`) | `+11.11 pp` |
| **Arm C (Verified RFT, 17 trajs, 9 covered tasks)** | 9/9 | 8/9 | **4/9 (`44.44 %`)** | `50.00 %` (`4/8`) | `+11.11 pp` |

## 3. Critical Scientific Insights (Before Scaling to Full Series C on RTX 4090)

1. **Full pipeline verified end-to-end with zero bugs**: Batched GPU rollout (`3.15×` speedup), verified Arm B gold demo generation (`100%` L3 PASS), matched-budget LoRA training (`14.8–15.7 GiB` VRAM, `<3 min`/arm), and 4-arm frozen adapter evaluation all ran cleanly in a single Slurm job.
2. **Empirically uncovered the "Zero-Pass Coverage Collapse" failure mode in pure zero-shot RFT**:
   - On 5 of 9 template families (`f1`, `f2`, `f7`, `f8`, `f9`), zero-shot Qwen3 had `0/12` passing rollouts (`coverage = 33.3%`), so Arm C received **zero** training examples from those 5 families, whereas Arm B received curated demos for all 9 families (`100%` coverage).
   - Meanwhile, on the 9 covered tasks, `Execution-Only` had `88.2%` L3-pass trajectories (only 2/17 L3-fail), leaving minimal contrast between Arm C and Execution-Only.
3. **Actionable Protocol Upgrade for Full-Scale Series C–E (on RTX 4090)**:
   - **Cold-Start Warmup → RFT (standard DeepSeek-R1 / ReTool protocol)** or **Ensuring Non-Zero Pass@K Coverage Across Every ID Family**: Before launching Series C on `gpu4090`, verify that `K=8–12` rollouts achieve **≥ 75–85% task coverage** across ID families AND that covered tasks exhibit genuine within-task L3-fail diversity (`Execution-Only` L3-pass rate ~`40–65%`, not `88%`).
   - **Evaluate on OOD Unseen Template Families (UniProt + Synthetic Clinical)**: Arm B's `9/9 (100%)` on same-family ID tasks confirms that **unseen OOD template families and perturbation tests** are crucial for separating template memorization from true tool-use reliability.

# Verifier-Guided Post-Training for Reliable Tool-Using Large Language Models: A Controlled Study with Bioinformatics Applications

**Module:** SCI301: Critical Thinking and Applied Skills in Science Research (CW002 Final Report — FYP Proposal)  
**Author:** Hongyao Yang | **Student ID:** `[Insert Student ID]`  
**Affiliation:** Academy of Life and Natural Sciences, Xi'an Jiaotong-Liverpool University (XJTLU)  
**Date:** December 2026

---

## Abstract

Large language models (LLMs) are increasingly paired with external software tools to automate scientific computing and bioinformatics workflows. However, a syntactically valid tool call that executes without runtime errors does not guarantee a scientifically valid answer, because semantic mistakes such as unit mismatches can silently corrupt output files. This proposal investigates whether verifier-guided post-training improves the end-to-end tool-use reliability and generalization of compact, locally deployable open-weight LLMs compared with standard supervised fine-tuning (SFT). Starting from one open-weight checkpoint (Qwen3-4B-Instruct-2507), a controlled three-arm design will compare an untrained zero-shot baseline (Arm A), standard Low-Rank Adaptation (LoRA) SFT on curated demonstrations (Arm B), and verifier-guided rejection-sampling fine-tuning (RFT; Arm C), where candidate rollouts run inside an isolated sandbox and pass a deterministic three-layer verifier checking call validity, execution status, and output artifact accuracy. A same-pool random selection ablation at matched token budgets will isolate verifier filtering from data-source bias, while template-grouped splits prevent test leakage across Python and Biopython tasks. Preliminary benchmarking on Xi'an Jiaotong-Liverpool University High-Performance Computing (XJTLU HPC) hardware confirmed single-GPU feasibility (7.51 GB peak memory of 24.0 GB on an NVIDIA RTX 3090). Expected results will quantify paired accuracy gains, error-layer shifts, and accuracy-per-GPU-hour trade-offs for trustworthy scientific agents.

**Keywords:** Large Language Models; Tool-Use Reliability; Verifier-Guided Post-Training; Rejection-Sampling Fine-Tuning; Low-Rank Adaptation; Bioinformatics Workflows.

## 1. Introduction

### 1.1 Broad Context and Motivation

Large language models (LLMs) have evolved rapidly from text generators into tool-augmented agents capable of invoking external software, querying biological databases, and executing code across scientific disciplines (Qin et al., 2024; Gao et al., 2024). In computational biology and bioinformatics, routine analyses chain heterogeneous command-line utilities, parse specialized formats such as FASTA sequence files and expression matrices, and enforce strict numerical consistency across multi-step workflows (Cock et al., 2009; Wratten, Wilm and Göke, 2021). Recent reviews show that while LLMs accelerate script drafting, their autonomous reliability remains limited by hallucinated arguments, fragile parameter choices, and poor reproducibility across runs (Lin et al., 2025; Gao et al., 2024).

This reliability bottleneck is especially urgent for compact, locally deployable open-weight models. Clinical and translational omics pipelines routinely process sensitive patient sequencing data or unpublished intellectual property that cannot be transmitted to external proprietary cloud providers (Zhou, Huang and Gao, 2024). Research institutions therefore require compact open-weight models that run securely on local High-Performance Computing (HPC) clusters without sacrificing analytical fidelity (Fa et al., 2026).

### 1.2 Specific Problem, Research Gap, and Scope

A central failure mode in scientific tool use is that technical execution success does not guarantee task correctness. Figure 1 illustrates this decoupling on a bioinformatics task requiring per-sequence Guanine-Cytosine (GC) content as a percentage in Comma-Separated Values (CSV) format. Although the model invokes a valid function with legal argument types (call validity passes) and executes without crashing to write a CSV file (execution passes), selecting a fractional unit writes 0.50 rather than 50.0 % into the gc_percent column. Without automated outcome verification, this silent semantic error corrupts downstream analysis.

![prop_fig1.png](figures/prop_fig1.png)

*Figure 1. Illustrative bioinformatics failure mode demonstrating the decoupling of tool-call validity, sandboxed execution success, and scientific outcome correctness. Although Layers 1 and 2 pass, the unit mismatch (0.50 versus 50.0 %) is detected only by Layer 3 deterministic artifact verification (Author's schematic; illustrative example, not actual model output).*

Existing post-training studies either optimize internal text reasoning without external tool execution (DeepSeek-AI et al., 2025), grade static reference calls rather than executed output files (Qian et al., 2025), or use execution benchmarks strictly for evaluation rather than training-data curation (Patil et al., 2025; Fa et al., 2026). Addressing this gap, this Final Year Project (FYP) allocates approximately 75 % of its effort to verifier-guided LLM post-training methodology and 25 % to bioinformatics workflow validation, testing whether deterministic output verification improves Low-Rank Adaptation (LoRA) fine-tuning over standard Supervised Fine-Tuning (SFT). The next section critically synthesizes these literature streams.

## 2. Literature Review

### 2.1 Tool-Augmented LLMs and Scientific Agents

Foundational tool-use studies showed that interleaving verbal reasoning with external actions reduces factual hallucination and calculation errors. Yao et al. (2023) introduced ReAct, demonstrating that alternating reasoning traces with environment observations improved multi-hop question answering over chain-of-thought prompting alone. Extending beyond prompting, Schick et al. (2023) proposed Toolformer, enabling a model to self-supervise Application Programming Interface (API) calls by retaining invocations that lowered next-token prediction loss; however, perplexity reduction is an indirect proxy that cannot verify numerical accuracy in generated files. To curb API hallucination, Patil et al. (2024) trained Gorilla with retriever-aware fine-tuning over documentation corpora, yet supervision still relied on static reference scripts rather than live execution outcomes.

Across the natural sciences, tool-augmented agents have demonstrated strong domain potential alongside practical deployment barriers. Boiko et al. (2023) developed Coscientist to combine proprietary LLMs with Python execution and laboratory hardware for chemical synthesis, while Bran et al. (2024) integrated 18 chemistry tools in ChemCrow. In genomics, Jin et al. (2024) introduced GeneGPT, using in-context demonstrations and augmented decoding to query National Center for Biotechnology Information (NCBI) web APIs, outperforming general and biomedical baselines on GeneTuring benchmarks. Critically, these frameworks depended heavily on prompting proprietary frontier models rather than post-training compact open-weight models for secure local deployment (Gao et al., 2024; Lin et al., 2025).

### 2.2 Verifiable Feedback, Rejection Sampling, and Post-Training

Recent post-training research replaces expensive human preference annotations with deterministic, rule-verifiable feedback. DeepSeek-AI et al. (2025) demonstrated in DeepSeek-R1 that Group Relative Policy Optimization (GRPO) with rule-based accuracy and format rewards boosted mathematical competition accuracy (AIME 2024 pass@1 rising from 15.6 % to 77.9 %) and elicited emergent self-verification without human demonstrations. Importantly, DeepSeek-AI et al. (2025) noted that DeepSeek-R1 could not invoke external tools and explicitly recommended rejection sampling followed by SFT when external verification is slow. This principle mirrors Reward rAnked FineTuning (RAFT; Dong et al., 2023), which filtered high-reward rollouts prior to supervised updates, avoiding the memory footprint and policy instability of online Reinforcement Learning (RL).

Emerging agentic RL studies have extended verifiable rewards to tool calling, yet notable limitations persist. Qian et al. (2025) proposed ToolRL, applying GRPO with fine-grained rewards across tool names, parameter keys, and parameter values. On Qwen2.5-3B trained on 4,000 samples, ToolRL beat matched SFT by 11.0 percentage points (53.0 % versus 42.0 %) and showed that fine-grained matching outperformed coarse binary scores while length incentives degraded accuracy. However, ToolRL matched static reference calls rather than verifying executed files; multi-turn accuracy stalled at 3.75 %, and gains did not transfer to Llama-3.2 (44.1 % versus 44.2 % for SFT). Similarly, Zou et al. (2026) introduced AutoTool, combining embedding-anchored tool selection with Plackett–Luce ranking across 886 unseen tools. Yet AutoTool required 8×A100-80 GB Graphics Processing Units (GPUs), 200,000 trajectories filtered via LLM-as-a-judge, and dual-phase RL, leaving untested whether lightweight single-GPU Rejection-Sampling Fine-Tuning (RFT) with LoRA (Hu et al., 2022) and deterministic output verification improves reliability without data-source confounding.

### 2.3 Evaluation Benchmarks and Bioinformatics Reliability

Modern tool-use benchmarks further show why single-turn syntax checks overestimate real-world reliability. Patil et al. (2025) developed the Berkeley Function Calling Leaderboard (BFCL) across 5,551 tasks spanning Abstract Syntax Tree (AST) matching, execution checks, and stateful multi-turn environments. Their results revealed sharp drops from single-turn AST to multi-turn execution (e.g., GPT-4o fell from 79.4 % to 59.0 %), identified environment-state misjudgment as the primary failure mode, and detected benchmark memorization via crowd-sourced perplexity shifts. In bioinformatics, Fa et al. (2026) evaluated agents on BioAgent Bench across 10 end-to-end workflows (including Ribonucleic Acid [RNA]-sequencing, variant calling, and metagenomics). Although frontier proprietary models reached up to 100 % completion, open-weight models lagged markedly (65.0–82.5 %), repeated trials showed low agreement (mean Jaccard overlap 0.43), and controlled perturbations exposed severe fragility: agents missed corrupted inputs in 3/10 tasks, misused decoy files in 2/10 tasks, and completed 28 % fewer steps under prompt bloat. Moreover, BioAgent Bench relied on an LLM grader prioritizing workflow completion over exact numerical verification, introducing potential rubric bias.

### 2.4 Synthesis of the Research Gap

Table 1 synthesizes these three literature themes. Existing work proves that verifiable feedback strengthens reasoning, yet open-weight models remain brittle on multi-step scientific workflows, and neither static call matching nor LLM-based grading guarantees artifact-level correctness. This proposal directly tests whether deterministic three-layer execution-outcome filtering during budget-matched RFT improves unseen and perturbed tool reliability on a locally deployable open-weight LLM, while explicitly controlling for data-source bias and quantifying GPU-hour cost.

**Table 1. Thematic and methodological synthesis of representative literature on tool-using LLMs, verifiable post-training, and bioinformatics agent evaluation.**

| Research Theme & Key Sources | Feedback / Evaluation Mechanism | Primary Methodological Strength | Key Limitation Addressing Our Gap |
| --- | --- | --- | --- |
| Scientific Tool Agents (Yao et al., 2023; Boiko et al., 2023; Bran et al., 2024; Jin et al., 2024) | In-context prompting, augmented decoding, or API retrieval | Demonstrates domain grounding across chemistry and genomics APIs | Relies mainly on proprietary frontier models; does not fine-tune local open-weight models with output verifiers |
| Verifiable Post-Training & RFT (Dong et al., 2023; DeepSeek-AI et al., 2025; Qian et al., 2025; Zou et al., 2026) | Rule-based math/code rewards (GRPO), reward-ranked SFT, static call matching, or ranking RL | Proves verifiable feedback and rejection sampling boost reasoning and single-turn tool accuracy | Omitted external tool execution (R1), skipped output-file verification with 3.75 % multi-turn accuracy (ToolRL), or required 8×A100 compute (AutoTool) |
| Tool & Bioinformatics Benchmarks (Patil et al., 2025; Fa et al., 2026; Lin et al., 2025) | AST matching, stateful execution checks, LLM-as-a-judge rubric, perturbation stress tests | Exposes multi-turn state failures, contamination, open-weight gaps, and perturbation fragility | Used strictly for evaluation rather than training curation; LLM graders introduce subjectivity on numerical fidelity |
| Proposed FYP Study (Current Proposal) | Deterministic 3-layer verifier (call + sandbox execution + output artifact) guiding LoRA RFT | Budget-matched 3-arm design + same-pool random ablation + GPU-hour accounting on local HPC | Scoped to deterministic computational tasks prior to cross-model replication and optional online RL |

## 3. Research Hypothesis and Objectives

Grounded in this gap, the primary hypothesis (H1) posits that fine-tuning a compact open-weight LLM on execution-verified trajectories via deterministic three-layer RFT (Arm C) will achieve a statistically significant higher end-to-end task success rate on held-out and Out-of-Distribution (OOD) tool tasks than budget-matched standard LoRA SFT on curated demonstrations (Arm B), and that this gain will persist over randomly selected rollouts from the same candidate pool. Under the null hypothesis (H0), deterministic verifier filtering provides no significant reliability advantage at matched training budgets.

Four measurable objectives translate H1 into an executable experimental plan: (1) construct a leak-free benchmark and deterministic three-layer verifier covering single tool calls, Python data processing, and multi-step Biopython workflows; (2) quantify the paired accuracy gain (Arm C minus Arm B) relative to the untrained baseline (Arm A) and isolate verifier attribution via a same-pool random ablation; (3) assess OOD generalization across unseen templates and perturbations (corrupted inputs, decoy files, prompt bloat), followed by replication on a second open-weight model family once single-model results stabilize; and (4) analyze error-layer shifts alongside complete GPU-hour accounting to evaluate accuracy-cost trade-offs.

## 4. Materials and Methodology

### 4.1 Controlled Three-Arm Study Design and Attribution Ablation

All experimental arms will start from one identical open-weight checkpoint, Qwen3-4B-Instruct-2507, and will be evaluated on the same frozen test suite (Figure 2). Arm A (Zero-Shot Baseline) evaluates the unmodified checkpoint to characterize native tool-use reliability. Arm B (Standard SFT) applies LoRA supervised fine-tuning on curated reference demonstrations drawn strictly from the training split. Arm C (Verifier-Guided RFT) samples candidate trajectories per training task, executes every tool call in a sandbox, retains only trajectories passing all three deterministic verifier layers, and trains via LoRA SFT under hyperparameters and token budgets strictly matched to Arm B.

Because Arm B trains on curated demonstrations whereas Arm C trains on on-policy model rollouts, a naive comparison could confound verifier quality with data-source differences. To isolate verifier attribution cleanly, a Same-Pool Selection Ablation will sample trajectories randomly from the exact same unverified rollout pool generated for Arm C at an identical token budget and LoRA configuration. Any superiority of Arm C over this same-pool control therefore isolates the causal benefit of execution verification.

![prop_fig2.png](figures/prop_fig2.png)

*Figure 2. Controlled three-arm post-training framework and same-pool selection ablation. All arms originate from a shared open-weight checkpoint and are evaluated on an identical frozen, template-grouped test suite combining general Python and bioinformatics tasks (Author's schematic).*

### 4.2 Theoretical Models and Mathematical Formulation

Let π_θ denote an autoregressive LLM parameterized by θ mapping task input x (instructions, tool schemas, and file paths) to a multi-step trajectory τ = (y₁, ..., y_T) interleaving reasoning, tool calls, and sandbox observations. Under standard SFT (Arm B), parameters minimize negative log-likelihood over curated demonstrations D_demo:

> `L_SFT(θ) = − 𝔼_(x, y*)~D_demo [ ∑_{t=1}^{|y*|} log π_θ(y*_t | x, y*_{<t}) ]      (1)`

with loss masking applied to system prompts and tool outputs so gradients update only model-generated tokens. For verifier-guided RFT (Arm C), the deterministic three-layer verifier assigns each executed trajectory a binary composite verdict:

> `V(x, τ) = V_call(τ) · V_exec(τ) · V_out(x, τ)  ∈  {0, 1}      (2)`

where V_call checks schema validity, V_exec checks crash-free sandbox execution, and V_out verifies recomputed file identifiers, numerical tolerances, and units. Following RAFT (Dong et al., 2023), Arm C samples K rollouts per training task from the frozen base policy π_{θ₀} and minimizes the verifier-filtered objective:

> `L_RFT(θ) = − 𝔼_{x~D_train, τ~π_{θ₀}(·|x)} [ V(x, τ) · ∑_{t=1}^{|τ|} log π_θ(τ_t | x, τ_{<t}) ]      (3)`

To train efficiently on a single 24.0 GB GPU without adding inference latency, Arms B, C, and the ablation employ LoRA (Hu et al., 2022), updating frozen weight matrices W₀ ∈ ℝ^{d×k} via low-rank adapters:

> `W = W₀ + (α / r) · B A,    B ∈ ℝ^{d×r},  A ∈ ℝ^{r×k},  r ≪ min(d, k)      (4)`

with rank r, scaling α, learning rate, and total training tokens held constant across arms. For inference on N frozen test tasks spanning M independent templates, the primary estimand is the paired accuracy difference Δ̂ = p̂_C − p̂_B, reported with 95 % template-clustered bootstrap Confidence Intervals (CIs; 10,000 resamples over templates) and paired McNemar tests to account for within-template correlation.

### 4.3 Task Suite, Anti-Leakage Partitioning, and Sandboxed Verifier

The benchmark spans three progressive tiers (Table 2): Level 1 (single structured tool calls), Level 2 (Python tabular cleaning and gene-expression matrix transformations), and Level 3 (multi-step bioinformatics workflows using Biopython [Cock et al., 2009], including FASTA parsing, GC-content percentage calculation, sequence filtering, motif counting, and CSV export). To prevent template memorization (Patil et al., 2025), tasks will be grouped by underlying template before splitting into Train, Development (Dev), Frozen Test, and OOD Test sets, with Test and OOD partitions cryptographically hashed and frozen before tuning. Following BioAgent Bench (Fa et al., 2026), OOD evaluation will include corrupted FASTA inputs, decoy directory files, and prompt bloat.

**Table 2. Planned benchmark taxonomy, deterministic verification criteria, and anti-leakage data partitioning protocol.**

| Complexity Tier | Representative Tasks & Tools | Deterministic Layer 3 Output Checks | Split & Perturbation Coverage |
| --- | --- | --- | --- |
| Level 1: Single Tool Calling | File inspection, parameter selection, unit-specified function calls | Exact tool schema, return payload type, unit & key validation | Train / Dev / Frozen Test (template-grouped) |
| Level 2: Data Processing | Python/pandas CSV filtering, gene-expression normalization, summary tables | Row/column IDs, numerical tolerance (≤ 1e-4), missing-value handling | Train / Dev / Frozen Test + unseen aggregation templates (OOD) |
| Level 3: Multi-Step Bioinformatics | Biopython FASTA parsing, GC content (%), sequence length/motif filtering, CSV export | Recomputed Biopython ground truth, exact units (%), schema & non-empty artifact checks | Train / Dev / Frozen Test + unseen bio templates + corrupted/decoy/bloat probes |

All tool calls will execute inside an isolated subprocess sandbox enforcing strict timeouts (30 s per call), memory caps, read-only input folders, and disabled network access. Every call, exit status, artifact check, and layer verdict (V_call, V_exec, V_out) will be logged in JavaScript Object Notation Lines (JSONL) format for full auditability.

### 4.4 Computational Environment, Cost Accounting, and Limitations

Experiments will run on the Xi'an Jiaotong-Liverpool University (XJTLU) HPC cluster using NVIDIA GeForce RTX 3090 GPUs with 24.0 GB Video Random Access Memory (VRAM) in an isolated Python 3.11 environment (PyTorch 2.6.0, Transformers 5.24.1, Accelerate 1.16.0, Biopython). Decoding seeds, turn caps, and token limits will be fixed identically across arms, while rollout GPU-hours, verification wall-clock time, LoRA training GPU-hours, and inference latency will be logged in full. After single-model results stabilize, the protocol will be replicated on a second open-weight model family to evaluate cross-architecture transfer.

Four key limitations and assumptions are explicitly controlled. First, data-source confounding between demonstrations and rollouts is controlled via the same-pool random ablation. Second, verifier bugs (false accepts or rejects) will be mitigated through adversarial unit tests (empty sequences, ambiguous nucleotide codes, unit swaps) and blind manual audits of sampled trajectories. Third, deterministic verification assumes programmatically verifiable outputs and therefore excludes open-ended wet-lab hypothesis interpretation; claims will remain scoped to verifiable computational workflows. Fourth, test-set size will be calibrated from pilot variance estimates, and single-model findings will be reported conservatively until cross-family replication is completed.

## 5. Preliminary Results, Expected Outcomes, and Conclusion

### 5.1 Preliminary Hardware Feasibility Results

A hardware feasibility benchmark was completed on the XJTLU HPC cluster (Slurm Job 3248483, 29 November 2026) using one NVIDIA GeForce RTX 3090 GPU (24.0 GB VRAM). Byte-verified local weights for Qwen3-4B-Instruct-2507 (7.6 GB on disk, bfloat16 precision) loaded in 13.90 s (Figure 3). Peak inference allocation reached 7.51 GB (31.3 %), leaving 16.49 GB (68.7 %) free VRAM headroom for LoRA adapters, optimizer states, and gradient checkpoints. A sanity prompt generated 18 tokens in 3.15 s (5.7 tokens/s). This preliminary check confirmed cluster readiness; tool execution, trajectory verification, and fine-tuning remain planned for the next phase.

![prop_fig3.png](figures/prop_fig3.png)

*Figure 3. Preliminary hardware feasibility measurements for Qwen3-4B-Instruct-2507 (bfloat16) on an XJTLU HPC NVIDIA GeForce RTX 3090 GPU (Slurm Job 3248483, 29 November 2026): (a) peak GPU memory allocation versus remaining headroom for LoRA fine-tuning; (b) single-run local weight loading and initial generation latency (Author's experimental measurement).*

### 5.2 Expected Outcomes, Current Knowledge, and Conclusion

Either empirical outcome will yield actionable findings. If Arm C achieves a significant paired accuracy gain over Arm B that survives the same-pool control on held-out and OOD bioinformatics templates, the study will establish that deterministic output filtering improves compact open-weight models and will quantify the exact accuracy gain per GPU-hour. If the gain proves modest, three-layer error decomposition will pinpoint whether formatting (Layer 1), runtime execution (Layer 2), or semantic output fidelity (Layer 3) remains the bottleneck, guiding whether online RL (e.g., GRPO) is warranted.

In summary, current research shows that while frontier LLMs handle single-turn tool calls well, multi-step state tracking, subtle scientific semantics, perturbation robustness, and local open-weight reliability remain open challenges. Key future directions include scaling deterministic verifiers to richer multi-omics workflows, integrating offline rejection sampling with lightweight online RL and dynamic unseen-tool selection, and evaluating cross-family transfer under strict compute budgets. Through a controlled three-arm design, same-pool attribution ablation, and transparent cost accounting, this proposed study will deliver a reproducible foundation for trustworthy local AI agents in bioinformatics and scientific computing.

---

## AI Use Disclosure Statement

I acknowledge the use of generative AI tools—specifically Google Gemini / Antigravity and OpenAI ChatGPT—in a limited, supportive role during the preparation of this proposal. Specifically, these tools were used to refine academic phrasing, verify grammar and tense consistency, structure the outline against the SCI301 assessment rubric, check Harvard reference formatting, and generate Python/Matplotlib scripts for the illustrative schematic diagrams (Figures 1 and 2) and the plot of my measured HPC benchmark data (Figure 3). Example supportive prompts included: "Help organize a thematic literature review outline contrasting verifiable post-training and bioinformatics agent benchmarks" and "Generate a clean Matplotlib script to visualize my measured RTX 3090 VRAM and latency results." All research questions, experimental controls, HPC feasibility measurements, factual claims, and cited peer-reviewed references have been independently verified against the primary academic sources. The intellectual design, critical analysis, synthesis, and conclusions presented in this proposal are my own work.

---

## References

- Boiko, D.A., MacKnight, R., Kline, B. and Gomes, G. (2023) 'Autonomous chemical research with large language models', *Nature*, 624(7992), pp. 570–578. doi:10.1038/s41586-023-06792-0.
- Bran, A.M., Cox, S., Schilter, O., Baldassari, C., White, A.D. and Schwaller, P. (2024) 'Augmenting large language models with chemistry tools', *Nature Machine Intelligence*, 6(5), pp. 525–535. doi:10.1038/s42256-024-00832-8.
- Cock, P.J.A., Antao, T., Chang, J.T., Chapman, B.A., Cox, C.J., Dalke, A., Friedberg, I., Hamelryck, T., Kauff, F., Wilczynski, B. and de Hoon, M.J.L. (2009) 'Biopython: freely available Python tools for computational molecular biology and bioinformatics', *Bioinformatics*, 25(11), pp. 1422–1423. doi:10.1093/bioinformatics/btp163.
- DeepSeek-AI et al. (2025) 'DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning', *Nature*, 645, pp. 633–638. doi:10.1038/s41586-025-09422-z.
- Dong, H., Xiong, W., Goyal, D., Zhang, Y., Chow, W., Pan, R., Diao, S., Zhang, J., Shum, K. and Zhang, T. (2023) 'RAFT: Reward rAnked FineTuning for generative foundation model alignment', *Transactions on Machine Learning Research (TMLR)*, 2023.
- Fa, D., Čuljak, M., Pandža, B. and Čupić, M. (2026) 'BioAgent Bench: An AI Agent Evaluation Suite for Bioinformatics', *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, PMLR 306.
- Gao, S., Fang, A., Huang, Y., Giunchiglia, V., Noori, A., Schwarz, J.R., Ektefaie, Y., Kondic, J. and Zitnik, M. (2024) 'Empowering biomedical discovery with AI agents', *Cell*, 187(22), pp. 6125–6151. doi:10.1016/j.cell.2024.09.022.
- Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2022) 'LoRA: Low-Rank Adaptation of Large Language Models', *International Conference on Learning Representations (ICLR 2022)*.
- Jin, Q., Yang, Y., Chen, Q. and Lu, Z. (2024) 'GeneGPT: augmenting large language models with domain tools for improved access to biomedical information', *Bioinformatics*, 40(2), btae075. doi:10.1093/bioinformatics/btae075.
- Lin, A., Ye, J., Qi, C., Zhu, L., Mou, W., Gan, W., Zeng, D., Tang, B., Xiao, M., Chu, G., Peng, S., Wong, H.Z.H., Zhang, L., Zhang, H., Deng, X., Li, K., Zhang, J., Jiang, A., Li, Z. and Luo, P. (2025) 'Bridging artificial intelligence and biological sciences: a comprehensive review of large language models in bioinformatics', *Briefings in Bioinformatics*, 26(4), bbaf357. doi:10.1093/bib/bbaf357.
- Patil, S.G., Mao, H., Yan, F., Ji, C.C.-J., Suresh, V., Stoica, I. and Gonzalez, J.E. (2025) 'The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models', *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, PMLR 267.
- Patil, S.G., Zhang, T., Wang, X. and Gonzalez, J.E. (2024) 'Gorilla: Large Language Model Connected with Massive APIs', *Advances in Neural Information Processing Systems (NeurIPS 2024)*, 37, pp. 126544–126565.
- Qian, C., Acikgoz, E.C., He, Q., Wang, H., Chen, X., Hakkani-Tür, D., Tur, G. and Ji, H. (2025) 'ToolRL: Reward is All Tool Learning Needs', *Advances in Neural Information Processing Systems (NeurIPS 2025)*, 38.
- Qin, Y., Hu, S., Lin, Y., Chen, W., Ding, N., Cui, G., Zeng, Z., Zhou, X., Huang, Y., Xiao, C. et al. (2024) 'Tool learning with foundation models', *ACM Computing Surveys*, 57(4), pp. 1–40. doi:10.1145/3704435.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N. and Scialom, T. (2023) 'Toolformer: Language Models Can Teach Themselves to Use Tools', *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36, pp. 68539–68551.
- Wratten, L., Wilm, A. and Göke, J. (2021) 'Reproducible, scalable, and shareable analysis pipelines with bioinformatics workflow managers', *Nature Methods*, 18, pp. 1161–1168. doi:10.1038/s41592-021-01254-9.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. and Cao, Y. (2023) 'ReAct: Synergizing Reasoning and Acting in Language Models', *International Conference on Learning Representations (ICLR 2023)*.
- Zhou, J., Huang, C. and Gao, X. (2024) 'Patient privacy in AI-driven omics methods', *Trends in Genetics*, 40(5), pp. 383–386. doi:10.1016/j.tig.2024.03.004.
- Zou, J., Yang, L., Qi, Y., Chen, S., Ai, M., Shen, K., He, J. and Wang, M. (2026) 'AutoTool: Dynamic Tool Selection and Integration for Agentic Reasoning', *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, PMLR 306.

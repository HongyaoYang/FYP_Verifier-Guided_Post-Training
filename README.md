# FYP | Verifier-Guided Post-Training

**Research question.** Can fine-tuning on execution-verified tool calls improve an LLM’s reliability on unseen data analysis and bioinformatics tasks?

**研究问题。** 用执行验证筛选工具调用样本，再微调模型，能否提高它完成未见数据分析与生信任务的成功率？

## Progress · 30 November 2026

| 状态 | 进展 |
| --- | --- |
| Completed | 已确定研究方向，整理五篇核心论文并完成组会材料。 |
| Completed | 已下载 Qwen3-4B-Instruct-2507，并在学校 HPC 成功运行一次 “Hello” 文本生成。 |
| Next | 实现首个工具调用与独立验证器，记录工具输入、执行结果和判定。 |
| Planned | 在同一组未见任务上比较原始模型、标准 SFT 和执行验证筛选后的 SFT。 |
| Later | 记录训练与验证成本。首轮单模型实验稳定后，再评估第二个模型家族。 |

当前运行证据仅覆盖权重下载和单次文本生成。工具调用、验证器、微调和正式评测均属于后续实验。

## Milestones · 实验路线

1. **First tool-use demo.** 用短小的示例 FASTA 文件生成序列长度与 GC 比例表，通过独立程序检查输出。
2. **Benchmark and verifier.** 定义任务、划分和判定标准，分别记录调用合法性、执行状态和最终结果。
3. **Single-model comparison.** 从同一个 Qwen checkpoint 出发，比较原始模型、标准示范 SFT 和用执行验证筛选轨迹做的 SFT。
4. **Evaluation.** 在未见任务上报告成功率、失败类型与开销。根据首轮结果确定跨模型验证范围。

See the [issue tracker](https://github.com/HongyaoYang/fyp-progress/issues) for milestones and acceptance criteria.

## Reading list · 五篇核心论文

- [DeepSeek-R1](https://www.nature.com/articles/s41586-025-09422-z) — 可验证奖励与推理后训练。
- [ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) — 工具调用的细粒度奖励。
- [AutoTool](https://proceedings.mlr.press/v306/zou26p.html) — 动态选择与未见工具泛化。
- [BFCL](https://proceedings.mlr.press/v267/patil25a.html) — 工具调用结构、执行与多轮评测。
- [BioAgent Bench](https://proceedings.mlr.press/v306/fa26a.html) — 生信工作流的产物和稳健性评估。

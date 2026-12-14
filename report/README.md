# Project Report

**Teaching Arithmetic Reasoning with Canonical Scratchpads and GRPO**

Zishen Peng. NYU Deep Learning, Fall 2026, Project 2.

| File | Format |
|---|---|
| [`ZishenPeng_Project2_Report.pdf`](ZishenPeng_Project2_Report.pdf) | PDF, 8 pages. **This is the official submitted version.** |
| [`Zishen_Peng_Project2_Report_Final.docx`](Zishen_Peng_Project2_Report_Final.docx) | Word source of the same report, for reference |

If the two files ever differ, the PDF is authoritative.

## Method in brief

Every training expression is rewritten into a deterministic, place-value **canonical arithmetic scratchpad** that
ends in its official answer, and the model is first trained on these scratchpads with supervised fine-tuning.
The SFT model then **screens** the training questions by sampling eight answers each. Questions it already
solves every time are dropped, and the remaining ones are used for **GRPO** with exact rewards for the final
answer and for correct intermediate values. The SFT adapter and the GRPO checkpoints are compared on validation
only (**validation-only checkpoint selection**), and the best one is used for one greedy completion per test
question.

The final LoRA adapter is applied to `q_proj`, `v_proj` and `o_proj` with rank 9 and alpha 18, giving
**995,328 trainable parameters** on the frozen Qwen2.5-0.5B-Instruct base model.

## Results

| Metric | Result |
|---|---:|
| Validation accuracy | 99.33% (298/300) |
| Kaggle Public leaderboard accuracy | 98.888% (178/180) |
| Kaggle Private leaderboard accuracy | 99.285% (417/420) |
| Combined test accuracy (public + private) | 99.17% (595/600) |
| Final leaderboard rank | 34 |

The code, the final adapter, the submitted predictions and the saved run outputs behind these numbers are
described in the [repository README](../README.md).

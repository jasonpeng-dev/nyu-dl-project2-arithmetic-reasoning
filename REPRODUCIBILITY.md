# Reproducing the final run

This document explains how to re-run the full pipeline that produced `adapter/`, `results/` and
`submission/submission.csv`, and how to run inference with the saved adapter only. Nothing here uses test answers.
None are available, and nothing computes them.

## 1. Files

| What | Where it comes from |
|---|---|
| Code, configs, tests, notebooks | this repository |
| `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv` | the course starter kit; copy them into the repository root ([`data/README.md`](data/README.md)) |
| Base model `Qwen/Qwen2.5-0.5B-Instruct` | downloaded from Hugging Face at run time (internet required) |

### Where the reported numbers come from

| Result | Source |
|---|---|
| Frozen base 46.67%, Official GRPO 47.00% | Saved records from early in the project, kept as the reference results in `results/report_summary.json`. The final run artifact does not contain their per-question outputs. The official configuration is still in `configs/official_baseline.json` and can be re-run with `experiment.py`. |
| Group-8 48.33%, answer-only SFT + GRPO 59.33% | `results/report_summary.json`; checked against the saved artifacts of those earlier runs, which are not included here. |
| Scratchpad SFT 99.00%, final 99.33% | The final run artifact (`results/`); fully checkable from the files in this repository. |
| Kaggle Public leaderboard accuracy 0.98888, Kaggle Private leaderboard accuracy 0.99285, final rank 34 | Confirmed by the author on Kaggle after the competition (`results/kaggle_leaderboard.json`). They are equivalent to 178/180 on the public part and 417/420 on the private part of the test set, 595/600 (99.17%) in total. They are not computed by any code in this repository. |

Per-question validation predictions and traces are not included in this repository, so that the course
validation questions and labels are not republished. A re-run writes them to `experiments/final01/`.

## 2. Environment

The reported run used Kaggle with Python 3.13.16 and torch 2.11.0+cu130 (preinstalled), plus:

```bash
pip install -r requirements.txt   # transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0
```

The notebooks install these versions themselves. torch is not pinned, so the platform's CUDA build is used.

## 3. CPU-only checks (no GPU, no model)

Run these from the repository root, with the four CSVs in place:

```bash
python reward.py                                          # "Parser and reward tests passed."
python -m unittest discover -s tests                      # unit tests (2 tests skip without transformers>=4.37 + peft)
python final01.py check --config configs/final01.json     # config, data guards, 1,800 scratchpads, parameter counts
python experiment.py check-submission --file submission/submission.csv
python scripts/verify_release.py                          # release checks and SHA256 manifest
python scripts/build_kaggle_bundle.py --dry-run           # CSV checks and bundle file list; writes nothing
```

`final01.py check` computes the LoRA parameter count from the Qwen2.5-0.5B layer shapes, rebuilds and checks all
1,800 train scratchpads, and dry-runs the SFT and GRPO sampling plans. It loads no model. When transformers and
peft are installed, `tests/test_final01.py` also builds both adapters on a weightless (meta-device) Qwen2
architecture and confirms 995,328 and 992,256 parameters. Nothing is downloaded.

## 4. Kaggle: GPU T4 x2, but only `cuda:0`

1. `python scripts/build_kaggle_bundle.py` → `dist/project2_kaggle_bundle.zip`: 27 files (code, configs, the three
   pipeline test files, docs, the four CSVs), CRC-checked, plus `dist/project2_kaggle_bundle.manifest.json`.

   **This bundle differs from the historical one.** The original training run used the bundle saved at the time.
   `build_kaggle_bundle.py` builds a release bundle that contains this repository's latest documentation
   (`README.md`, `EXPERIMENTS.md`, `REFERENCES.md`). The model code, configs, tests and data interface are the same,
   and the documentation differences do not affect training or inference. The new bundle is **not** claimed to be byte-identical to the historical one.
2. On Kaggle, use **File → Import Notebook** to import `notebooks/Project2_Kaggle.ipynb`.
3. Under **Settings**, choose **GPU T4 x2** and turn **Internet** on.
4. Use **Add Input → Upload → New Dataset** to upload the zip. The first cell searches `/kaggle/input/**` for it,
   and also accepts a copy that Kaggle has already extracted. It then copies the project to
   `/kaggle/working/project2`.
5. Choose **Run All**, or **Save Version → Save & Run All**.

The first cell stops at once if no GPU is visible. Every phase runs as its own subprocess with
`CUDA_VISIBLE_DEVICES=0`, `TOKENIZERS_PARALLELISM=false`, `WANDB_DISABLED=true` and `PYTHONUNBUFFERED=1`. With two
visible GPUs and no launcher, the Hugging Face Trainer would wrap the model in DataParallel, so only `cuda:0` is
exposed. There is no distributed training. Any phase that fails stops the notebook.

## 5. Training order

The notebook runs these commands in order. They are the same on any CUDA machine:

```bash
python final01.py check       --config configs/final01.json
python final01.py prepare     --config configs/final01.json
python final01.py sft --candidate qvo        --config configs/final01.json
python final01.py sft --candidate all_linear --config configs/final01.json
python final01.py sft-select  --config configs/final01.json
python final01.py screen      --config configs/final01.json
python final01.py grpo        --config configs/final01.json
python final01.py select      --config configs/final01.json
python final01.py final       --config configs/final01.json
python final01.py report      --config configs/final01.json
```

`grpo` runs `grpo-run --micro 0` (micro-batch 8 × accumulation 4 = 2 prompts × G=16). If the GPU runs out of
memory, it retries with 4 × 8 and then 2 × 16, so G stays 16. The reported run completed with 8 × 4.

## 6. Expected outputs of each phase

Everything is written under `experiments/final01/`, which is not committed.

| Phase | Output | Reported run |
|---|---|---|
| `prepare` | `scratchpad/target_examples.json`, `scratchpad/validation_report.json`, `config.json` | 1,800/1,800 scratchpads end in the official answer; longest target 99 tokens |
| `sft --candidate qvo` / `all_linear` | `sft_candidates/<arch>/epoch_{1..4}/` (adapter + validation), `epoch_validation.csv`, `history.json`, `stats.json`, `sft_loss.png` | 995,328 / 992,256 parameters |
| `sft-select` | `sft_selection.csv`, `sft_best/` | `qvo_epoch2`, 99.00% |
| `screen` | `screening/summary.json`, `screening.csv`, `screening_samples.jsonl`, `success_rate_histogram.png` | 1,717 MASTERED, 82 MIXED, 1 PROCESS_PROGRESS, 0 DEAD |
| `grpo` | `grpo/checkpoints/step_{50,...,600}/` (adapter + validation), `history.json`, `history_live.jsonl`, `stats.json`, `sampling_plan.json`, `reward_curve.png`, `diagnostics.png` | 600/600 steps |
| `select` | `checkpoint_validation.csv`, `best_checkpoint.json` | `grpo_step_50`, 99.33% |
| `final` | `final/adapter/`, `final/validation_*`, `final/submission.csv`, `final/submission_check.json`, `submission.csv`, `stats.json` | 298/300; 600 rows, 0 invalid |
| `report` | `report_summary.json`, `report_tables.csv` | |

The last notebook cell checks `/kaggle/working/submission.csv` (600 rows, `id,answer`). It then packs
`experiments/final01/` and the code into `/kaggle/working/final_run_artifacts.zip`. This repository's `adapter/`,
`results/` and `submission/` were copied from that archive (see `MANIFEST.json`).

## 7. Training time (one Tesla T4)

| Phase | Seconds |
|---|---:|
| qvo SFT, including validation after each epoch | 504.47 |
| all-linear SFT, including validation after each epoch | 654.74 |
| Both SFT candidates | 1,159.21 |
| Screening (1,800 questions × 8 samples) | 435.25 |
| GRPO (600 steps) | 3,847.38 |
| Final validation inference (300) | 40.73 |
| Test inference (600) | 81.88 |

Total: **approximately 102 minutes end-to-end on one Tesla T4, excluding Kaggle version finalization.** The
phase times above come from the saved files (`results/config.json`, `results/stats.json`,
`results/screening_summary.json`) and can be checked.

## 8. Model selection rule

Only `validation.csv` is used to select a model. Test data and leaderboard scores are never used.

1. **SFT:** 2 architectures × 4 epochs. The best by overall, then hard, then medium, then the earlier epoch, then
   fewer parameters, is selected: `qvo_epoch2`.
2. **Final:** the SFT adapter and the GRPO checkpoints at 50/100/150/200/300/400/500/600. The best by overall,
   then hard, then medium, then the earlier candidate, is selected: `grpo_step_50`. Exactly one adapter is copied
   to `final/adapter` and used for the submission.

## 9. Inference and submission checks

`inference.py` uses the fixed `final01` prompt (only the expression is substituted), with one greedy completion
(`do_sample=False`, one sequence, no beams), at most 128 new tokens, and `repetition_penalty=1.0` from
`adapter/inference_config.json`. The answer is whatever `reward.parse_answer` reads from the text. Before
`submission.csv` is written, it is checked for 600 rows, every test id in order, and integer answers. You can
check it again with `python experiment.py check-submission --file submission/submission.csv` or
`python scripts/verify_release.py`.

## 10. Known non-determinism

- Screening and GRPO sample with T = 1.0 on the GPU. Even with seed 42, CUDA kernels and fp16 accumulation are not
  bit-reproducible, so screening classes, GRPO trajectories and checkpoint scores can differ slightly between runs.
- Because the top validation scores differ by only one or two questions (99.00% vs 99.33%), a re-run can select a
  different checkpoint.
- Greedy inference is deterministic for a fixed adapter, GPU type and batch size. A different batch size changes
  padding, and so fp16 numerics, so use `--batch 32` to match the run.
- A different GPU type (bf16 on compute capability ≥ 8.0, fp16 on the T4) is not bit-identical.

## 11. Inference only, from the saved adapter

This needs a CUDA GPU and internet access for the base model. It does no training.

```bash
pip install -r requirements.txt
python inference.py --adapter adapter --data validation.csv --out-dir outputs/validation --batch 32
python inference.py --adapter adapter --data test.csv       --out-dir outputs/test       --batch 32
```

The validation run should report 298/300 if the GPU and software match. `outputs/test/submission.csv` can be
compared with `submission/submission.csv`.

- The exact inference code path (`inference.run_validation` / `inference.run_test`, called by
  `final01.py final`) ran successfully during the final Kaggle run. It produced `results/validation_metrics.json`
  and `submission/submission.csv`.
- The standalone commands above were not re-run separately for this release. Small fp16 differences on other hardware are possible.
- The adapter, the prompt and `adapter/inference_config.json` all come from that successful run's artifact.

## 12. No hidden test answers

This repository contains no test labels, and nothing in it computes test answers. `test.csv` has no answer column,
and the code reads only its ids and expressions. The only test-related file is `submission/submission.csv`, which
holds the model's own predictions. Training code refuses non-train rows: `exp_utils.load_train_rows`, and
`scratchpad.check_train_row` for the scratchpad and reward builders. The inference path imports no training code
and contains no `eval`, solver or calculator; `tests/` and `scripts/verify_release.py` check this.

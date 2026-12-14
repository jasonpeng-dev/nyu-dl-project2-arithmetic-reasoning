# Teaching Qwen2.5-0.5B Arithmetic Reasoning with Canonical Scratchpads and GRPO

**Author:** Zishen Peng. NYU Deep Learning, Fall 2026, Project 2.

**Repository:** https://github.com/jasonpeng-dev/nyu-dl-project2-arithmetic-reasoning

This project fine-tunes a LoRA adapter of at most 1,000,000 parameters on `Qwen/Qwen2.5-0.5B-Instruct` so that it
evaluates integer expressions such as `66 * 78 - 26` exactly. The model writes a short, fixed-format scratchpad and
ends with `FINAL: <integer>`. Training is supervised fine-tuning on canonical scratchpads of the provided training
questions, followed by GRPO with exact rewards. Model selection uses validation only.

## Project Report

The final report is [`report/ZishenPeng_Project2_Report.pdf`](report/ZishenPeng_Project2_Report.pdf)
(8 pages, the official submitted version). See [`report/README.md`](report/README.md) for an overview and the
final public and private leaderboard results.

## Results

All numbers are validation accuracy on the 300 questions of `validation.csv`, except the Kaggle rows.

| | Overall | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Frozen base model | 46.67% | 95% | 42% | 3% |
| Official GRPO baseline | 47.00% | 96% | 43% | 2% |
| Group-8 variation (G = 8) | 48.33% | 97% | 45% | 3% |
| Answer-only SFT + GRPO (best checkpoint) | 59.33% | 99% | 69% | 10% |
| **Scratchpad SFT only** (`qvo_epoch2`) | **99.00%** | 100% | 100% | 97% |
| **Final: scratchpad SFT + GRPO** (`grpo_step_50`) | **99.33% (298/300)** | **100%** | **100%** | **98%** |

| Final model | |
|---|---|
| Kaggle Public leaderboard accuracy | **0.98888** (178/180, 98.888%) |
| Kaggle Private leaderboard accuracy | **0.99285** (417/420, 99.285%) |
| Combined test accuracy (public + private) | **595/600 (99.17%)** |
| Final leaderboard rank | **34** |
| Trainable parameters | 995,328 (LoRA on q/v/o, rank 9, alpha 18) |
| Base model | Qwen2.5-0.5B-Instruct |
| GPU | one Tesla T4 (Kaggle) |
| Seed | 42 |

The Kaggle public leaderboard uses 180 of the 600 test questions (about 30%) and the private leaderboard uses the
other 420. Together the submission answers 595 of the 600 test questions correctly (99.17%), and it finished
34th on the final leaderboard.

By template (validation), the final adapter gets 100% on `a±b` (100/100), `a*b` (50/50), `a±b*c` (50/50) and
`(a-b)*c` (50/50), and 96% on `a*b±c` (48/50). There are no invalid-format answers and no truncated completions.

<p align="center">
  <img src="results/validation_comparison.png" width="680" alt="Validation accuracy by approach"><br>
  <img src="results/checkpoint_accuracy.png" width="680" alt="Validation accuracy of the SFT adapter and GRPO checkpoints">
</p>

### Where each number comes from

| Result | Source | How it can be checked |
|---|---|---|
| Frozen base 46.67%, Official GRPO 47.00% | saved records from early in the project, stored as the reference results in `results/report_summary.json` (`reference_validation_accuracy`) | The final run artifact does not contain their per-question outputs. The official configuration is still in `configs/official_baseline.json`. |
| Group-8 48.33%, answer-only SFT + GRPO 59.33% | `results/report_summary.json` | checked against the saved artifacts of those earlier runs (not included here) |
| Scratchpad SFT 99.00%, final 99.33% | the final run artifact: `results/best_checkpoint.json`, `validation_metrics.json`, `checkpoint_validation.csv`, `sft_selection.csv`, `stats.json` | fully checkable from the files in this repository |
| Kaggle Public leaderboard accuracy 0.98888, Kaggle Private leaderboard accuracy 0.99285, final rank 34 | confirmed by the author on Kaggle after the competition (`results/kaggle_leaderboard.json`) | equivalent to 178/180 on the public part and 417/420 on the private part, 595/600 (99.17%) in total. Not computed by any code in this repository. |

`notebooks/results.ipynb` shows all of these on a CPU.

## Method

1. **Canonical scratchpad SFT** (`scratchpad.py`). Each of the 1,800 training questions is rewritten into
   place-value steps that end in its official answer. Every multiplication is
   `X * m = <tens part> + <ones part> = <result>`, so each partial product is a single-digit product followed by
   zeros. Templates `a*b`, `(a-b)*c` and `a*b±c` all reuse this one step.
   ```
   66 * 78 - 26  ->  STEP1: 66 * 70 = 4200 + 420 = 4620
                     STEP2: 66 * 8 = 480 + 48 = 528
                     STEP3: 4620 + 528 = 5148
                     STEP4: 5148 - 26 = 5122
                     FINAL: 5122
   ```
2. **LoRA architectures.** Two adapters under the cap were compared: q/v/o rank 9, alpha 18 (995,328 parameters),
   and an all-linear mix (q/v/o rank 5 plus k/gate/up/down rank 1; 992,256 parameters). The q/v/o adapter won.
3. **Template-balanced SFT.** Each epoch has 1,800 examples, 20% per template, drawn only from existing train rows.
   There are 4 epochs per architecture, with validation after every epoch. The best SFT adapter was `qvo_epoch2`
   (99.00%).
4. **Screening.** The SFT adapter sampled 8 answers per training question at T = 1.0. Of the 1,800 questions,
   1,717 were MASTERED (8/8), 82 were MIXED (1–7/8), 1 was PROCESS_PROGRESS (0/8 but with some correct
   intermediate values) and 0 were DEAD. Only MIXED and PROCESS_PROGRESS questions go to GRPO.
5. **GRPO with G = 16** (TRL `GRPOTrainer`). The same adapter continues training with T = 1.0, top_p = 1.0,
   beta = 0, learning rate 5e-6 with a cosine schedule, `loss_type="grpo"`, and 600 steps in two stages. There are
   checkpoints at steps 50, 100, 150, 200, 300, 400, 500 and 600.
6. **Exact rewards** (`algorithmic_v1`). The reward is 1.00 for an exact final answer, 0.02 for a valid `FINAL`
   line, 0.03 for the STEP structure, and 0.35 × the fraction of exact canonical intermediate integers. It is 0 if
   the format is invalid. There is no reward for "numerically close".
7. **Validation-only selection.** The SFT adapter and all 8 GRPO checkpoints were scored on validation. The rule
   is highest overall, then hard, then medium, then the earlier candidate. It picked `grpo_step_50` (99.33%).
8. **Fixed greedy inference** (`inference.py`). The `final01` prompt is used, with only the expression
   substituted. Decoding is one greedy completion (`do_sample=False`), at most 128 new tokens,
   `repetition_penalty=1.0`, and the official `reward.parse_answer`.

### What the model uses and does not use

- The final pipeline trains only on the **1,800 provided training questions and their labels** (`train.csv`).
- **No extra training questions were generated.** The scratchpads are deterministic rewrites of the existing rows.
- **Validation and test data are never used for training.** Validation is used only to select checkpoints.
- There is **no calculator at inference time**: no `eval`, no solver, and no arithmetic in code.
- **Test predictions come entirely from the model's text output**, read by the fixed parser.
- One adapter, one greedy generation per question, and a fixed prompt and parser are used for every question.

## Environment

The reported run used Kaggle, with one Tesla T4 (`cuda:0`):

| Package | Version |
|---|---|
| Python | 3.13.16 |
| torch | 2.11.0+cu130 (preinstalled on Kaggle) |
| transformers | 4.52.4 |
| trl | 0.18.1 |
| peft | 0.15.2 |
| accelerate | 1.7.0 |
| datasets | 3.6.0 |

`requirements.txt` pins everything except torch. The CPU checks and `notebooks/results.ipynb` also need
`pandas`, `matplotlib`, `nbformat`, `nbclient` and `ipykernel`.

## Data preparation

The course CSVs are not redistributed here. Copy `train.csv`, `validation.csv`, `test.csv` and
`sample_submission.csv` from the course starter kit into the repository root. They are git-ignored. See
[`data/README.md`](data/README.md).

## CPU checks

These run without a GPU, need the four CSVs in the repository root, and load no model:

```bash
python reward.py                                          # official parser/reward self-test
python -m unittest discover -s tests                      # unit tests
python final01.py check --config configs/final01.json     # config, data and parameter-count dry run
python experiment.py check-submission --file submission/submission.csv   # format check against test.csv ids
python scripts/verify_release.py                          # release checks + SHA256 manifest
```

## Full run on Kaggle

1. `python scripts/build_kaggle_bundle.py` checks the CSVs and writes `dist/project2_kaggle_bundle.zip` (27 files).
2. On Kaggle, use **File → Import Notebook** to import `notebooks/Project2_Kaggle.ipynb`.
3. Under **Settings**, set Accelerator to **GPU T4 x2** (only `cuda:0` is used) and turn **Internet** on, for pip
   and the Hugging Face download.
4. Use **Add Input → Upload → New Dataset** to upload `project2_kaggle_bundle.zip`. If Kaggle extracts it
   automatically, that is handled.
5. Choose **Run All**, or **Save Version → Save & Run All**. No input is needed. The reported run took
   approximately 102 minutes end-to-end on one Tesla T4, excluding Kaggle version finalization. The phase times
   that can be checked against the saved files are: qvo SFT including validation 504.47 s, all-linear SFT
   including validation 654.74 s, both SFT candidates 1,159.21 s, screening 435.25 s, and GRPO 3,847.38 s.
6. The outputs are `/kaggle/working/submission.csv` and `/kaggle/working/final_run_artifacts.zip`. Download them
   from the links in the last cell or from the Output panel.

`notebooks/Project2_Colab.ipynb` runs the same pipeline on Colab. Build its bundle with
`python scripts/build_kaggle_bundle.py --name project2_colab_bundle.zip`.

The step-by-step commands, phase outputs and timings are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Inference with the saved adapter only

This needs a CUDA GPU. It downloads the base model, but no training is done.

```bash
pip install -r requirements.txt
python inference.py --adapter adapter --data validation.csv --out-dir outputs/validation --batch 32
python inference.py --adapter adapter --data test.csv       --out-dir outputs/test       --batch 32
```

`inference.py` reads the prompt, the token limit and `repetition_penalty` from `adapter/inference_config.json`.
The first command writes `validation_metrics.json`, `validation_predictions.csv` and `validation_traces.jsonl`.
The second writes `submission.csv`, `submission_traces.jsonl` and `submission_check.json`. Use `--batch 32` to
match the run, because padding can change fp16 numerics slightly.

- The exact inference code path (`inference.run_validation` / `inference.run_test`, called by
  `final01.py final`) ran successfully during the final Kaggle run. It produced `results/validation_metrics.json`
  and `submission/submission.csv`.
- The standalone commands above were not re-run separately for this release.
- The adapter, the prompt and `inference_config.json` all come from that successful run's artifact.

## Output files

| Path | Contents |
|---|---|
| `adapter/` | the selected LoRA adapter (`grpo_step_50`) and its `inference_config.json` |
| `submission/submission.csv` | the submitted predictions: 600 rows, `id,answer` |
| `results/config.json` | the fully resolved run config, including exact TRL/PEFT arguments and phase timings |
| `results/stats.json` | final summary: selection, accuracy, parameters, times, GRPO diagnostics |
| `results/best_checkpoint.json`, `checkpoint_validation.csv` | validation of the SFT adapter and every GRPO checkpoint, plus the selection |
| `results/sft_selection.csv` | 2 architectures × 4 SFT epochs on validation |
| `results/report_summary.json`, `report_tables.csv` | all comparison tables in one place |
| `results/screening_summary.json`, `success_rate_histogram.png` | screening classes and success-rate histogram |
| `results/grpo_stats.json`, `grpo_history.json`, `reward_curve.png`, `diagnostics.png` | GRPO logs and curves |
| `results/validation_metrics.json` | final validation: per difficulty, invalid-format count, inference settings |
| `results/report_summary.json` → `representative_examples` | a few saved completions per template, plus the two final validation failures |
| `results/submission_check.json` | run-time submission format check |
| `results/train.log` | the complete training log of the run |
| `results/validation_comparison.png`, `checkpoint_accuracy.png` | figures re-drawn from the saved files (`scripts/make_figures.py`) |
| `results/kaggle_leaderboard.json` | final Kaggle Public and Private leaderboard accuracy and rank, as confirmed by the author on Kaggle |
| `MANIFEST.json` | SHA256 of every file, plus the source of every copied file |

Per-question validation predictions and traces are deliberately not included, so that the course validation
questions and labels are not republished. The run artifact contains them, and the aggregate metrics above are
computed from them.

## Repository structure

```
├── README.md  REPRODUCIBILITY.md  ACKNOWLEDGMENTS.md  REFERENCES.md  EXPERIMENTS.md  MANIFEST.json
├── requirements.txt  .gitignore  .gitattributes
├── final01.py          final pipeline: check, prepare, sft, sft-select, screen, grpo, select, final, report
├── scratchpad.py       canonical scratchpad targets and the algorithmic_v1 reward (training only)
├── screening.py        8-sample screening and GRPO sampling plan (training only)
├── inference.py        the competition inference script (validation + submission)
├── prompts.py          fixed prompt templates
├── reward.py, baseline.py          official starter code (unchanged)
├── experiment.py, exp_utils.py, variants.py, max01.py   experiment framework and the earlier answer-only SFT + GRPO pipeline
├── configs/            official_baseline, exp01_group8, max01, final01, smoke
├── tests/              CPU unit tests
├── notebooks/          Project2_Kaggle.ipynb, Project2_Colab.ipynb, results.ipynb (CPU, saved outputs)
├── adapter/            the final LoRA adapter
├── report/             the final report (PDF, DOCX) and its README
├── results/            run outputs and figures
├── submission/         submission.csv
├── scripts/            build_kaggle_bundle.py, verify_release.py, make_figures.py, build_results_notebook.py
└── data/README.md      where to get and put the course CSVs
```

## Limitations

- Validation is 99.33%, not 100%. Two hard `a*b-c` questions are still wrong. On `78 * 97 - 68` the model makes a
  borrow error in the last subtraction. On `15 * 15 - 63` it decomposes the multiplier incorrectly in the first
  step.
- GRPO helped only a little and only early: 99.00% → 99.33% at step 50. Later checkpoints declined to 98.33% by
  steps 400–600. Selecting on validation is what kept the gain.
- Screening found only one PROCESS_PROGRESS question, so both GRPO stages drew almost only MIXED questions
  (597 MIXED / 3 PROCESS_PROGRESS per stage). The planned 80/20 and 60/40 mixes could not be met.
- On the test set, 5 of the 600 answers are still wrong (595/600: 178/180 public, 417/420 private). Test labels are
  not available, so these errors cannot be inspected.
- Exact reproduction is limited by GPU non-determinism. Sampling during screening and GRPO, and fp16 kernels on
  the T4, are not bit-identical between runs, so a re-run can select a different checkpoint or differ by a few
  questions.
- Generalisation is only measured on the five expression templates of this task.

## External tools and citations

The method builds on LoRA (Hu et al., 2022), GRPO from DeepSeekMath (Shao et al., 2024), Qwen2.5 (Qwen Team, 2024),
Hugging Face PEFT and TRL, and *Teaching Arithmetic to Small Transformers* (Lee et al., ICLR 2024). The design
ideas taken from public GitHub repositories are listed with their licenses in [`REFERENCES.md`](REFERENCES.md).
No code was copied from repositories without a license.

Coding assistants were used and are disclosed in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md): Anthropic Claude Code
and OpenAI ChatGPT/Codex. All training, model selection and reported metrics come from the saved run outputs in
this repository.

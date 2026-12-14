# Experiment framework

`experiment.py` wraps the official starter code with configs, run folders, progress output, and rule checks.
**`baseline.py` and `reward.py` are not modified.** You can still run the original starter-kit commands, such as `python baseline.py train`.

| File | Purpose |
|---|---|
| `experiment.py` | Command-line runner: `train`, `validate`, `submit`, `check`, `gpu`, `plot`, `summary`, `check-submission` |
| `exp_utils.py` | Helpers that need no GPU: data guards, parameter cap, GPU diagnostics, logging, plots, metrics, submission checks |
| `variants.py` | Registries for reward / prompt / sampling variants: `official`, plus the training rewards and curriculum sampler of the later pipelines |
| `configs/official_baseline.json` | The official baseline settings. Copy it for new experiments; do not edit it |
| `configs/smoke.json` | 5-step pipeline check |
| `tests/test_framework.py` | Tests that run on a CPU only (`python -m unittest discover -s tests`) |
| `configs/exp01_group8.json` | Group-8 variation: group size G = 4 → 8, same 300 training questions |
| `notebooks/Project2_Kaggle.ipynb`, `notebooks/Project2_Colab.ipynb` | One-click notebooks: build the bundle with `scripts/build_kaggle_bundle.py`, upload it, then Run All |

## Commands

```bash
pip install -r requirements.txt

# Official baseline (exact reproduction of `python baseline.py train`)
python experiment.py check    --config configs/official_baseline.json   # CPU dry run
python experiment.py train    --config configs/official_baseline.json
python experiment.py validate --name official_baseline
python experiment.py submit   --name official_baseline                  # -> experiments/official_baseline/submission.csv

# Frozen base model (no adapter)
python experiment.py validate --base                                    # -> experiments/frozen_base/

# A controlled variation: start from the official config, override ONE flag
python experiment.py train --config configs/official_baseline.json --name exp01 --temperature 1.0

python experiment.py summary          # table of all runs -> experiments/summary.csv
python experiment.py plot --name exp01
python experiment.py gpu
```

Settings are applied in this order: code defaults (= official baseline) < `--config` JSON < command-line flags.
Every config key is also a flag (`lora_rank` → `--lora-rank`). The short aliases `--lr`, `--rank`, `--alpha`,
`--group-size` and `--kl-beta` also work. Write `none` to set an optional value to None.
`lora_alpha: null` means `2 * lora_rank`, the rule `baseline.py` uses.
Optional trainer settings (`epsilon`, `scale_rewards`, `lr_scheduler_type`, `warmup_ratio`, `weight_decay`,
`max_grad_norm`, `optim`, `repetition_penalty`) are passed to TRL only when you set them. Otherwise the library
defaults apply, as in the baseline.

## Experiment folder

```
experiments/<name>/
  config.json                 full resolved config + _meta (status, command, exact GRPOConfig/LoraConfig kwargs, library versions, plan)
  train.log                   everything printed during training
  history_live.jsonl          metrics appended at every logging step (kept even if the run crashes)
  history.json                trainer.state.log_history (as baseline.py)
  stats.json                  trainable/total params, GPU, dtype, training seconds, peak memory, steps, mean GRPO diagnostics
  reward_curve.png            reward vs optimizer step
  diagnostics.png             reward, reward_std, frac_reward_zero_std, KL, completion length, learning rate
  adapter/                    LoRA adapter + tokenizer (the checkpoint to submit)
  validation.log
  validation_metrics.json     overall/easy/medium/hard accuracy, invalid-format counts, truncation rate, inference settings
  validation_predictions.csv  id, answer (prediction), label, correct, difficulty, expression
  validation_traces.jsonl     full completions
  test.log, submission.csv, submission_traces.jsonl, submission_check.json   (only after `submit`)
```

`train` will not overwrite an existing folder unless you pass `--overwrite`, which deletes the folder first.

## Rule checks built into the code (course project handout)

* **Parameter cap.** The LoRA count is estimated from the config before anything runs. The real count is then
  taken from the built PEFT model, and the run stops before training if it is above 1,000,000. The run also stops
  if any non-LoRA parameter is trainable. Adapters loaded for inference are counted again.
* **Model.** Only `Qwen/Qwen2.5-0.5B-Instruct` is accepted. The adapter's `base_model_name_or_path` is checked
  at inference.
* **Training data.** Only `train.csv` is accepted: `validation.csv`/`test.csv` are refused, and every row id must
  start with `train_`. Sampling strategies may only filter, reorder or repeat unmodified training rows. This is
  checked.
* **Inference** (`validate`/`submit`) follows the same steps as `baseline.py predict`: the experiment's fixed
  prompt variant (it receives only the expression text), greedy decoding, one completion, at most 128 new tokens
  (default 64), and the fixed `parse_answer`. There is no sampling, reranking, voting, ensembling, or arithmetic
  in code. Labels are attached only after generation, to score the predictions.
* **GPU.** No CPU fallback: commands stop at once if CUDA is not available.

## Adding a variant

Add a function to the right registry in `variants.py` and select it with `--reward NAME`, `--prompt NAME` or
`--sampling NAME`. The contracts are documented in that file, and each run's `config.json` records the variants it used.

## Reproducibility notes

* The seed is set at the same point as in `baseline.py`. TRL re-seeds when the trainer is created, and its
  `RepeatSampler` shuffles `train.csv` with the seed.
* BF16 is used on compute capability 8.0 or higher (A100, L4); FP16 otherwise (T4, V100). Runs on different GPU
  types are therefore not bit-identical. Sampling on the GPU is also not fully deterministic, so a re-run on the
  same GPU type can differ slightly.
* With the default batching, each optimizer step uses 8 completions = 2 prompts × G=4. The 150-step baseline sees
  300 prompts (1/6 of `train.csv`).

## Earlier pipeline: answer-only SFT + GRPO (`max01.py`, `configs/max01.json`)

| File | Purpose |
|---|---|
| `max01.py` | Phases: `check`, `sft`, `eval`, `grpo`, `select`, `final`, `report`, `all` |
| `inference.py` | The exact competition inference script (validation + submission). It never imports the training rewards |
| `prompts.py` | Fixed prompt templates (`official`, `max01`) |
| `variants.py` | Training rewards (`official`, `shaped_v1`) and the weighted curriculum sampler |
| `tests/test_max01.py` | Tests for the reward, curriculum, SFT data, inference rules, selection and parameter count |

```bash
python max01.py check  --config configs/max01.json     # CPU dry run
python max01.py all    --config configs/max01.json --overwrite
python inference.py --adapter experiments/max01/final/adapter --data test.csv --out-dir my_check
```

Pipeline:
1. SFT on train.csv. The target is only `FINAL: <official answer>`.
2. Validate the SFT-only adapter.
3. GRPO continues the same LoRA adapter for 1,000 steps: stage A (300 steps, easy/medium/hard weights
   0.2/0.5/0.3), then stage B (700 steps, 0.1/0.35/0.55). The KL reference is a frozen copy of the SFT
   adapter.
4. Validate the SFT adapter and the GRPO checkpoints at steps 250/500/750/1000, then copy the single best one
   (by overall accuracy; ties go to hard, then medium) to `final/adapter`.
5. Run final validation and test inference with that one adapter.

Outputs are in `experiments/max01/`: `sft/`, `grpo/{stage_a,stage_b,checkpoints/step_*}/`,
`checkpoint_validation.csv`, `best_checkpoint.json`, `final/` (adapter, validation files, `submission.csv`),
plus `history.json`, `history_live.jsonl`, `stats.json`, `reward_curve.png`, `diagnostics.png` and `train.log`.

`shaped_v1` training reward: 1.0 for an exact answer; 0.0 for an invalid format; otherwise
`0.10 + 0.30 * exp(-|pred - gold| / max(5, 0.1 * |gold|))`, which is always in [0.10, 0.40).
`gold` is the train.csv label. This reward is used only during training.


## Final pipeline: scratchpad SFT + GRPO (`final01.py`, `configs/final01.json`; run by the Kaggle and Colab notebooks)

**Why the answer-only pipeline was not enough.**
- Its SFT target was only `FINAL: <answer>`, so the model wrote about 7 tokens and had no tokens left for computation.
- It scored 96-99% on one-step templates, but 42% on `a+b*c`, 14% on `(a-b)*c` and 6% on `a*b-c`.
- The closeness reward paid for "nearly right" answers, even though the competition metric is exact match.
- Training GRPO for longer did not help; the best checkpoint was step 250.

**What the final pipeline changes.**

1. **Algorithmic scratchpad SFT** (`scratchpad.py`).
   - Each existing train row is rewritten deterministically into place-value steps. No new problems are created.
   - The final line must equal the official answer, otherwise the build fails. Validation and test rows are rejected.
   - Every multiplication becomes `X * m = <tens part> + <ones part> = <result>`, where each part is a single-digit product followed by zeros.
   - The longest target is 99 tokens, under the 128 limit.
   ```
   69 - 41        STEP1: 69 - 41 = 28 / FINAL: 28
   17 * 9         STEP1: 17 * 9 = 90 + 63 = 153 / FINAL: 153
   50 + 8 * 9     STEP1: 8 * 9 = 72 / STEP2: 50 + 72 = 122 / FINAL: 122
   (75 - 23) * 7  STEP1: 75 - 23 = 52 / STEP2: 52 * 7 = 350 + 14 = 364 / FINAL: 364
   66 * 78 - 26   STEP1: 66 * 70 = 4200 + 420 = 4620 / STEP2: 66 * 8 = 480 + 48 = 528 /
                  STEP3: 4620 + 528 = 5148 / STEP4: 5148 - 26 = 5122 / FINAL: 5122
   ```
   This deliberately differs from an earlier version of the format (`78 = 70 + 8`, then `66 * 8 = 528` in one step). In that version, `a*b-c` still needed two direct 2-digit × 1-digit products, which is exactly the error type left in the answer-only pipeline. In the final format every product is a single-digit product, a*b / (a-b)*c / a*b±c share one primitive, and the trace is shorter.
2. **Two LoRA architectures.**
   - A: q/v/o rank 9, alpha 18 (995,328 parameters).
   - B: q/v/o rank 5, alpha 10, plus k/gate/up/down rank 1, alpha 2, via PEFT `rank_pattern`/`alpha_pattern` (992,256 parameters).
   - Each candidate gets 4 epochs of 1,800 template-balanced examples (20% per template, existing rows only, seeded). The adapter is saved and the full validation set is run after every epoch.
   - Best by overall, then hard, then medium, then earlier epoch, then fewer parameters. The winner goes to `sft_best/adapter`.
3. **Offline screening** (`screening.py`).
   - 8 samples per train prompt at T=1.0.
   - MASTERED (8/8) and DEAD (0/8, with no correct intermediate value or no reward variance) are excluded.
   - MIXED (1-7/8) and PROCESS_PROGRESS (0/8, but some correct intermediate value and a varying reward) feed GRPO.
4. **Reward `algorithmic_v1`.**
   - Total = 1.00 × exact final + 0.02 × valid FINAL + 0.03 × STEP structure + 0.35 × fraction of exact canonical intermediate integers.
   - Everything is 0 if the FINAL line is invalid.
   - There is no numeric closeness term. TRL logs the four parts separately.
5. **GRPO.**
   - TRL `GRPOTrainer` starting from the best SFT adapter, continuing the same adapter.
   - G=16, T=1.0, top_p=1.0, beta=0, lr 5e-6 cosine (warmup 0.05), `loss_type="grpo"`, 600 steps.
   - Each step uses 2 prompts × 16 = 32 completions, as micro-batch 8 × accumulation 4. On OOM it falls back to 4×8, then 2×16; G is never reduced.
   - Stage A (steps 1-300) draws 80% MIXED and 20% PROCESS_PROGRESS; stage B (steps 301-600) draws 60/40.
   - Checkpoints at steps 50/100/150/200/300/400/500/600.
   - Sampling uses the KV cache (see REFERENCES.md, TRL item).
6. **Selection.** Best SFT and all GRPO checkpoints are validated; best by overall, then hard, then medium, then earlier. Exactly one adapter goes to `final/adapter`.
7. **Inference.** `inference.py` with the fixed `final01` prompt, one greedy completion, ≤128 new tokens, `repetition_penalty=1.0`, and the official parser.

**Commands:**
```
python final01.py check | prepare | sft --candidate qvo | sft --candidate all_linear | sft-select | screen | grpo | select | final | report | all
```

**Outputs:**
- Each output is written to `experiments/final01/`.
- `scratchpad/`
- `sft_candidates/<arch>/epoch_<k>/`
- `sft_selection.csv`
- `sft_best/`
- `screening/`
- `grpo/` (history, stats, plots)
- `checkpoints/`
- `checkpoint_validation.csv`
- `best_checkpoint.json`
- `final/`: validation and submission files plus their traces.
- `stats.json`
- `report_summary.json`
- `report_tables.csv`

**Rule compliance.** The scratchpad targets are derived from the train expressions and official answers with integer arithmetic at *training* time only. This is the same kind of label use as an RLVR reward. No new questions are generated, and nothing from validation or test is used. Inference never calls arithmetic, the reward, or an evaluator. Nothing in the final pipeline uses test data or test scores for any decision.


## Final results (Kaggle run, one Tesla T4)

The saved outputs of this run are in `results/`, the selected adapter is in `adapter/`, and the submission is in
`submission/submission.csv`. `notebooks/results.ipynb` shows them on a CPU.

| Stage | Validation overall (%) | Notes |
|---|---|---|
| SFT qvo, epochs 1-4 | 96.67 / **99.00** / 98.67 / 98.67 | best SFT: `qvo_epoch2` (easy 100, medium 100, hard 97) |
| SFT all-linear, epochs 1-4 | 96.67 / 98.67 / 98.67 / 98.67 | |
| Screening | | 1,717 MASTERED, 82 MIXED, 1 PROCESS_PROGRESS, 0 DEAD |
| GRPO step 50 (**selected**) | **99.33** | 298/300; easy 100, medium 100, hard 98 |
| GRPO steps 100 / 150 / 200 | 99.00 / 99.00 / 99.00 | |
| GRPO steps 300 / 400 / 500 / 600 | 98.67 / 98.33 / 98.33 / 98.33 | later checkpoints declined |

- Timings: qvo SFT 504.47 s, all-linear SFT 654.74 s (both 1,159.21 s), screening 435.25 s, GRPO 3,847.38 s.
  Approximately 102 minutes end-to-end on one Tesla T4, excluding Kaggle version finalization.
- Kaggle Public leaderboard accuracy: 0.98888 (178/180) and Kaggle Private leaderboard accuracy: 0.99285
  (417/420), confirmed by the author on Kaggle; 595/600 (99.17%) on all 600 test questions; final leaderboard rank 34.
- Only one PROCESS_PROGRESS question existed, so each GRPO stage drew 597 MIXED and 3 PROCESS_PROGRESS prompts (at
  most 3 repeats per question). The shortfall was filled from MIXED, as designed.
- The two remaining validation errors are both `a*b-c`: a borrow error in the final subtraction (`78 * 97 - 68`),
  and a wrong decomposition of the multiplier (`15 * 15 - 63`).

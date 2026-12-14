# Design references

Paper citations and the disclosure of AI assistants are in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).

No code was copied from any of these sources. Only design ideas were borrowed, and every one was re-implemented and unit-tested in this project. Four of the repositories have no LICENSE file, which is one more reason not to copy their code. All design decisions are made on this project's own `validation.csv`. The rules in the course project handout take precedence over anything in these references.

| # | Source | License | What was read |
|---|--------|---------|---------------|
| 1 | https://github.com/naumov-alex/reasoning | none found | scoring.py, data.py, train.py, evaluate.py, compare.py, REPORT.md, tests/test_scoring.py |
| 2 | https://github.com/Vivek-Chaudhari30/GRPO-Zero | none found | src/grpo.py, src/verifier.py, configs/grpo_gsm8k.yaml (test file names only) |
| 3 | https://github.com/DrEternity/gsm8k-post-training | none found | README, scripts/sft_train.py, scripts/filter_grpo.py, scripts/grpo_train.py |
| 4 | https://github.com/abhishuoza/GRPO_Qwen | none found | rewards.py, train.py, config.yaml, eval.py |
| 5 | https://github.com/lee-ny/teaching_arithmetic and Lee et al., *Teaching Arithmetic to Small Transformers*, ICLR 2024 | MIT | README and the paper abstract |
| 6 | https://github.com/huggingface/trl, tag v0.18.1 (the pinned version) | Apache-2.0 | trl/trainer/grpo_config.py and grpo_trainer.py, read in full, plus the installed 0.18.1 sources |

## What each source contributed

**1. naumov-alex/reasoning** (Qwen2.5-0.5B + LoRA + GRPO on GSM8K)
- *Adopted:*
  - Correctness and format rewards are separate, and partial format credit is far smaller than correctness. That project gives 1.0 for a correct answer and 0.1 for a valid but wrong one.
  - Every run saves its resolved config, timings and sample completions.
  - Intermediate checkpoints are evaluated.
  - Greedy evaluation is kept separate from training sampling.
- *Lesson taken:* its REPORT.md shows reward hacking. A `<validate>` section collapsed to "wait", and later to near-automatic approval. That is why the final method's structure reward is tiny (0.03) and its process reward only counts **exact canonical integers**, never free text.
- *Not adopted:* GSM8K data, its tags and prompt, Unsloth, vLLM, 1024-token completions, and its last-number fallback parser. We keep the official strict parser.
- *Implemented in:* `scratchpad.py` (reward), `tests/test_final01.py`, `final01.py` (artifacts).

**2. GRPO-Zero** (from-scratch GRPO)
- *Adopted (as checks, not code):*
  - When a group's rewards have zero variance, the advantage is 0 and the policy term vanishes. This motivates the screening step and the `frac_reward_zero_std` diagnostic.
  - The verifier is deterministic.
  - The format bonus is separate from correctness.
  - Greedy pass@1 evaluation is fixed.
  - Its reported Qwen2.5-0.5B GSM8K result (42.76% → 47.16%) shows that plain binary-reward GRPO gives limited gains. The extra capability has to come from the data format and the SFT warm start.
- *Not adopted:* its hand-written GRPO loop (we keep TRL's `GRPOTrainer`) and its last-number fallback.
- *Implemented in:* `screening.py`, `scratchpad.py`.

**3. DrEternity/gsm8k-post-training** (SFT → screening → G=16 GRPO)
- *Adopted:*
  - After SFT, every training prompt is sampled 8 times and prompts solved 8/8 are dropped.
  - GRPO uses G=16, lr 5e-6, a cosine schedule and beta=0.
  - Checkpoints are frequent, because its best checkpoint came mid-run and later ones declined. Our earlier answer-only SFT + GRPO run behaved the same way: step 250 beat steps 500 to 1000.
- *Changed:* we also split 0/8 questions into PROCESS_PROGRESS and DEAD using our process reward, and we pick checkpoints on `validation.csv`. That repository names no validation split.
- *Not adopted:* Qwen2.5-1.5B, OpenMathInstruct and the Llama-generated CoT data, its pretrained adapter, rank-32 LoRA (over our cap), SC@8 or multiple samples at test time, and the DAPO / Dr.GRPO loss variants. We use `loss_type="grpo"`.
- *Implemented in:* `screening.py`, `final01.py` (screen, grpo, select phases), `configs/final01.json`.

**4. GRPO_Qwen** (structured reasoning, multi-component reward)
- *Adopted:*
  - Correctness, format and valid-integer rewards are separate functions, so TRL logs each one.
  - Structure rewards must not replace correctness.
  - Strict and lenient accuracy are reported separately. We only ever report strict accuracy, using the official parser.
  - Cosine schedule with warmup.
- *Not adopted:* rank 16 (over the 1M cap), the 1.5B model, GSM8K, multi-GPU or vLLM, and its lenient last-number scoring.
- *Implemented in:* `scratchpad.py` (functions `alg_final_correct`, `alg_format`, `alg_scratchpad` and `alg_process`, logged as `rewards/<name>/mean`).

**5. Teaching Arithmetic to Small Transformers** (Lee et al., ICLR 2024; MIT)
- *Adopted (main idea of the final method):*
  - Data format strongly affects arithmetic learning.
  - Training data with intermediate results improves accuracy, sample efficiency and convergence at the same time.
  - A small transformer should not be asked to produce a multi-digit result in one shot.
- *Our design:* one place-value multiplication step, `X * m = tens part + ones part = result` (for example `17 * 9 = 90 + 63 = 153`). Every part is a single-digit product followed by zeros. Templates a*b, (a-b)*c and a*b±c all reuse this one step.
- *Not adopted:* their synthetic datasets, extra generated problems, NanoGPT models and digit-reversal formats. The final method only rewrites the existing 1,800 train rows and their official answers.
- *Implemented in:* `scratchpad.py`, `prompts.py` (`final01` prompt).

**6. TRL v0.18.1** (the pinned version)
- *Verified in the installed 0.18.1 source:*
  - `num_generations` must divide `generation_batch_size`, which is `per_device_train_batch_size × steps_per_generation` and defaults to the gradient-accumulation steps. Generation happens once per accumulation cycle.
  - `beta=0.0` means no reference model and no KL term.
  - The default `loss_type` is `bnpo`, so we set `grpo` explicitly.
  - `scale_rewards=True` is the default.
  - Reward kwargs are the dataset columns other than `prompt`.
  - Metric names include `frac_reward_zero_std`, `rewards/<fn>/mean` and `completions/mean_length`.
- *Our finding:* with `gradient_checkpointing=True`, sampling runs in train mode, and Qwen2 then forces `use_cache=False`. Every generated token re-encodes the whole sequence. The final pipeline wraps only `generate()` in eval mode (`final01.eval_mode_generate`). Dropout is 0, so the sampling distribution is unchanged. The loss, advantages and logging are TRL's own.
- *Implemented in:* `final01.py` (`cmd_grpo_run`, `eval_mode_generate`, configuration checks).

## Other design decisions made here (not taken from the references)

- **Plain greedy decoding (`repetition_penalty=1.0`).** Qwen's own generation config has `repetition_penalty>1`, and `model.generate(do_sample=False, ...)` applies it to every token already in the prompt, including digits. TRL samples during training without that penalty. The final pipeline stores `repetition_penalty: 1.0` in each adapter's `inference_config.json`, and `inference.py` passes it explicitly. Validation and test then use plain argmax decoding, matching what the model was trained on. Older adapters, such as the official baseline and the answer-only SFT + GRPO run, keep the model default.
- **No closeness reward.** The earlier answer-only pipeline's `shaped_v1` rewarded numerically close wrong answers. The final method rewards only exact values: the exact final answer and exact intermediate integers.

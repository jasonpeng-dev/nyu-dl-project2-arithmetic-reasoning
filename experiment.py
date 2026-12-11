"""Experiment runner for LoRA + GRPO on Qwen2.5-0.5B-Instruct (NYU DL Fall 2026, Project 2).

Wraps the starter code (baseline.py / reward.py are left untouched) with:
  * one config object (JSON file + command-line overrides) whose defaults ARE the official baseline;
  * a hard trainable-parameter check (<= 1,000,000) on the real PEFT model before training;
  * visible progress for every slow step, GRPO diagnostics every `logging_steps` steps;
  * one directory per experiment: experiments/<name>/ (config, stats, history, plots, adapter, ...);
  * inference identical to baseline.py `predict` (fixed prompt, greedy, single completion, parser).

Commands (run `python experiment.py <command> --help` for all options):
  train     python experiment.py train --config configs/official_baseline.json
  validate  python experiment.py validate --name official_baseline     (or --base for the frozen model)
  submit    python experiment.py submit   --name official_baseline     (writes submission.csv)
  check     python experiment.py check    --config configs/official_baseline.json   (CPU only)
  gpu       python experiment.py gpu
  plot      python experiment.py plot     --name official_baseline
  summary   python experiment.py summary
  check-submission  python experiment.py check-submission --file experiments/x/submission.csv
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import typing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

import exp_utils as U
import inference
from inference import model_in_cache
from prompts import PROMPTS
# variants.py (training rewards / sampling) is imported lazily inside the training functions only,
# so `validate` and `submit` never import any training reward.

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


# ===================================================================================== config
@dataclass
class Config:
    """Every default below equals the official baseline (baseline.py, `train` defaults)."""
    name: str = ''
    model_name: str = MODEL
    seed: int = 42
    # --- LoRA
    lora_rank: int = 8
    lora_alpha: Optional[float] = None          # None -> 2 * lora_rank (the baseline.py rule)
    lora_dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ['q_proj', 'v_proj'])
    # --- GRPO
    learning_rate: float = 2e-5
    steps: int = 150                            # optimizer steps (GRPOConfig.max_steps)
    num_generations: int = 4                    # group size G
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: Optional[int] = None
    beta: float = 0.02                          # KL penalty
    max_prompt_length: int = 128
    max_completion_length: int = 64
    per_device_train_batch_size: int = 2        # completions per micro-batch
    gradient_accumulation_steps: int = 4
    loss_type: str = 'grpo'
    num_iterations: int = 1
    gradient_checkpointing: bool = True
    logging_steps: int = 5                      # how often metrics are logged/printed (no effect on math)
    # --- Optional trainer knobs. None = not passed = TRL/Transformers default (what the baseline uses).
    epsilon: Optional[float] = None             # PPO-style clip range (TRL default 0.2)
    scale_rewards: Optional[bool] = None        # divide advantages by group std (TRL default True)
    repetition_penalty: Optional[float] = None  # for training-time sampling (TRL default 1.0)
    lr_scheduler_type: Optional[str] = None     # Transformers default 'linear'
    warmup_ratio: Optional[float] = None        # default 0.0
    weight_decay: Optional[float] = None        # default 0.0
    max_grad_norm: Optional[float] = None       # default 1.0
    optim: Optional[str] = None                 # Transformers default optimizer
    # --- Training strategy (see variants.py)
    reward: str = 'official'
    sampling: str = 'official'
    prompt: str = 'official'                    # used for BOTH training and inference
    train_data: str = 'train.csv'
    # --- Inference (applies to validate/submit for this experiment)
    inference_max_new_tokens: int = 64          # competition maximum is 128
    inference_batch_size: int = 8


# Optional trainer knobs forwarded to GRPOConfig only when not None.
TRAINER_OPTIONAL_KEYS = ('epsilon', 'scale_rewards', 'repetition_penalty', 'lr_scheduler_type',
                         'warmup_ratio', 'weight_decay', 'max_grad_norm', 'optim')

ALIASES = {'lr': 'learning_rate', 'rank': 'lora_rank', 'alpha': 'lora_alpha', 'group_size': 'num_generations',
           'kl_beta': 'beta'}


def _to_bool(s):
    s = str(s).strip().lower()
    if s in ('1', 'true', 'yes', 'y'):
        return True
    if s in ('0', 'false', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'expected true/false, got {s!r}')


def _field_types():
    """field name -> (converter, is_list, optional)"""
    hints = typing.get_type_hints(Config)
    out = {}
    for f in fields(Config):
        tp = hints[f.name]
        args = typing.get_args(tp)
        optional = typing.get_origin(tp) is typing.Union and type(None) in args
        if optional:
            tp = next(a for a in args if a is not type(None))
        is_list = typing.get_origin(tp) is list
        conv = str if is_list else (_to_bool if tp is bool else tp)
        out[f.name] = (conv, is_list, optional)
    return out


def add_config_args(p):
    p.add_argument('--config', type=Path, help='JSON config file (CLI flags override it)')
    types = _field_types()
    defaults = asdict(Config())
    for f in fields(Config):
        conv, is_list, optional = types[f.name]
        typ = (lambda c: (lambda s: None if s.lower() == 'none' else c(s)))(conv) if optional else conv
        names = ['--' + f.name.replace('_', '-')]
        names += ['--' + a.replace('_', '-') for a, t in ALIASES.items() if t == f.name]
        p.add_argument(*names, dest=f.name, type=typ, nargs='+' if is_list else None,
                       default=argparse.SUPPRESS, help=f'default: {defaults[f.name]}')


def config_from_dict(d, source='config'):
    cfg = Config()
    valid = {f.name for f in fields(Config)}
    for k, v in d.items():
        if k.startswith('_'):
            continue  # comments / metadata
        if k not in valid:
            raise SystemExit(f'ERROR: unknown key {k!r} in {source}. Valid keys: {sorted(valid)}')
        setattr(cfg, k, v)
    return cfg


def build_config(args):
    d = {}
    if getattr(args, 'config', None):
        d.update(json.loads(Path(args.config).read_text(encoding='utf-8')))
    d.update({f.name: getattr(args, f.name) for f in fields(Config) if hasattr(args, f.name)})
    cfg = config_from_dict(d, source=str(getattr(args, 'config', None) or 'arguments'))
    if cfg.lora_alpha is None:
        cfg.lora_alpha = 2 * cfg.lora_rank
    if float(cfg.lora_alpha).is_integer():
        cfg.lora_alpha = int(cfg.lora_alpha)
    cfg.target_modules = list(cfg.target_modules)
    return cfg


def validate_config(cfg):
    """Fail fast (before any GPU work) on anything invalid or against the competition rules."""
    from variants import REWARDS, SAMPLING
    e = []
    if not re.fullmatch(r'[A-Za-z0-9_.\-]+', cfg.name or ''):
        e.append('name must be non-empty and contain only letters, digits, "_", "-", "." (use --name)')
    if cfg.model_name != MODEL:
        e.append(f'model_name must be {MODEL} (no other pretrained model is allowed)')
    for key, reg in (('reward', REWARDS), ('prompt', PROMPTS), ('sampling', SAMPLING)):
        if getattr(cfg, key) not in reg:
            e.append(f'{key}={getattr(cfg, key)!r} is not registered in variants.py ({sorted(reg)})')
    if cfg.steps < 1:
        e.append('steps must be >= 1')
    if cfg.lora_rank < 1 or not cfg.target_modules:
        e.append('lora_rank must be >= 1 and target_modules non-empty')
    if cfg.num_generations < 2:
        e.append('num_generations must be >= 2 (GRPO needs a group)')
    per_step = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    if per_step % cfg.num_generations:
        e.append(f'per_device_train_batch_size * gradient_accumulation_steps ({per_step}) must be divisible '
                 f'by num_generations ({cfg.num_generations})')
    if cfg.temperature <= 0:
        e.append('temperature must be > 0 (training samples completions)')
    if not 1 <= cfg.inference_max_new_tokens <= U.MAX_INFERENCE_TOKENS:
        e.append(f'inference_max_new_tokens must be in [1, {U.MAX_INFERENCE_TOKENS}] (competition rule)')
    if Path(cfg.train_data).name.lower() in ('validation.csv', 'test.csv', 'sample_submission.csv'):
        e.append('train_data must be train.csv (validation/test may never be used for training)')
    est = U.estimate_lora_params(cfg.lora_rank, cfg.target_modules)
    if est is not None and est > U.PARAM_CAP:
        e.append(f'estimated trainable parameters {est:,} exceed the {U.PARAM_CAP:,} cap')
    if e:
        raise SystemExit('ERROR: invalid experiment configuration:\n  - ' + '\n  - '.join(e))
    return est


def training_plan(cfg, n_rows):
    completions = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    prompts = completions // cfg.num_generations
    total_prompts = cfg.steps * prompts // cfg.num_iterations
    return {'completions_per_step': completions, 'prompts_per_step': prompts,
            'total_prompts': total_prompts, 'total_completions': total_prompts * cfg.num_generations,
            'passes_over_data': total_prompts / n_rows if n_rows else None}


def lora_kwargs(cfg):
    return dict(task_type='CAUSAL_LM', r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                target_modules=list(cfg.target_modules), lora_dropout=cfg.lora_dropout, bias='none')


def grpo_kwargs(cfg, output_dir, bf16, shuffle=True):
    """Exact GRPOConfig arguments. For the default Config this equals baseline.py (tests check it)."""
    kw = dict(output_dir=str(output_dir), max_steps=cfg.steps,
              per_device_train_batch_size=cfg.per_device_train_batch_size,
              gradient_accumulation_steps=cfg.gradient_accumulation_steps,
              num_generations=cfg.num_generations, max_prompt_length=cfg.max_prompt_length,
              max_completion_length=cfg.max_completion_length, learning_rate=cfg.learning_rate,
              temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, beta=cfg.beta,
              loss_type=cfg.loss_type, num_iterations=cfg.num_iterations, fp16=not bf16, bf16=bf16,
              gradient_checkpointing=cfg.gradient_checkpointing,
              gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False,
              logging_steps=cfg.logging_steps, save_strategy='no', report_to='none',
              remove_unused_columns=False, seed=cfg.seed)
    for k in TRAINER_OPTIONAL_KEYS:
        if getattr(cfg, k) is not None:
            kw[k] = getattr(cfg, k)
    if not shuffle:
        kw['shuffle_dataset'] = False
    return kw


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else U.ROOT / path


def print_config(cfg, est, n_rows=None):
    U.say('Configuration')
    U.say(f'  LoRA:     rank={cfg.lora_rank} alpha={cfg.lora_alpha} dropout={cfg.lora_dropout} '
          f'target_modules={cfg.target_modules}')
    U.say(f'            estimated trainable parameters: {est:,}' if est is not None else
          '            estimated trainable parameters: n/a (custom modules; real count checked later)')
    U.say(f'  GRPO:     lr={cfg.learning_rate} steps={cfg.steps} G={cfg.num_generations} '
          f'temperature={cfg.temperature} top_p={cfg.top_p} top_k={cfg.top_k} beta={cfg.beta}')
    U.say(f'            max_prompt_length={cfg.max_prompt_length} max_completion_length={cfg.max_completion_length} '
          f'loss_type={cfg.loss_type} num_iterations={cfg.num_iterations}')
    extra = {k: getattr(cfg, k) for k in TRAINER_OPTIONAL_KEYS if getattr(cfg, k) is not None}
    U.say(f'            non-default trainer options: {extra or "none (library defaults, as in baseline)"}')
    U.say(f'  Batching: per_device_train_batch_size={cfg.per_device_train_batch_size} '
          f'gradient_accumulation_steps={cfg.gradient_accumulation_steps}')
    if n_rows:
        p = training_plan(cfg, n_rows)
        U.say(f'            -> {p["completions_per_step"]} completions = {p["prompts_per_step"]} prompt groups per '
              f'optimizer step; {p["total_prompts"]} prompts total ({p["passes_over_data"]:.2f} passes over '
              f'{n_rows} rows)')
    U.say(f'  Strategy: reward={cfg.reward} sampling={cfg.sampling} prompt={cfg.prompt} seed={cfg.seed}')
    U.say(f'  Inference: greedy, 1 completion, max_new_tokens={cfg.inference_max_new_tokens}, '
          f'batch={cfg.inference_batch_size}')


# ===================================================================================== train
def make_progress_callback(total_steps, live_path, stage_of=None):
    """GRPO progress: a readable block at every logging step + raw logs appended to `live_path`.
    stage_of(step) -> stage name (optional, for staged curricula)."""
    from tqdm import tqdm
    from transformers import TrainerCallback

    def fmt(v, spec):
        return format(v, spec) if isinstance(v, (int, float)) else 'n/a'

    class TrainProgress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.t0 = time.monotonic()
            tqdm.write(f'Training started: {total_steps} optimizer steps. Metrics are printed every '
                       f'{args.logging_steps} steps (step 1 timing is printed as soon as it finishes).')

        def on_step_end(self, args, state, control, **kw):
            if state.global_step == 1:
                dt = time.monotonic() - self.t0
                tqdm.write(f'Step 1/{total_steps} finished in {dt:.1f}s -> rough ETA '
                           f'{U.fmt_time(dt * (total_steps - 1))} | {U.gpu_line()}')

        def on_log(self, args, state, control, logs=None, **kw):
            logs = dict(logs or {})
            step = state.global_step
            stage = stage_of(step) if stage_of else None
            record = {'step': step, **({'stage': stage} if stage else {}), **logs}
            with open(live_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            if 'train_runtime' in logs:
                return
            el = time.monotonic() - self.t0
            eta = el / step * (total_steps - step) if step else 0
            g = logs.get
            parts = [f'{k.split("/")[1]} {v:.3f}' for k, v in logs.items()
                     if k.startswith('rewards/') and k.endswith('/mean') and isinstance(v, (int, float))]
            lines = [
                f'{"[" + stage + "] " if stage else ""}Step {step}/{total_steps} ({100 * step / total_steps:.0f}%)'
                f' | elapsed {U.fmt_time(el)} | ETA {U.fmt_time(eta)}',
                f'  reward {fmt(g("reward"), ".4f")} | reward_std {fmt(g("reward_std"), ".4f")} | '
                f'frac_reward_zero_std {fmt(g("frac_reward_zero_std"), ".3f")}',
            ]
            if len(parts) > 1:
                lines.append('  reward parts: ' + ' | '.join(parts))
            lines += [
                f'  loss {fmt(g("loss"), ".5f")} | kl {fmt(g("kl"), ".5f")} | lr {fmt(g("learning_rate"), ".2e")} | '
                f'grad_norm {fmt(g("grad_norm"), ".4f")}',
                f'  completion length mean {fmt(g("completions/mean_length"), ".1f")} | '
                f'clipped ratio {fmt(g("completions/clipped_ratio"), ".3f")}',
                f'  {U.gpu_line()}',
            ]
            tqdm.write('\n' + '\n'.join(lines))

    return TrainProgress()


def cmd_train(args):
    cfg = build_config(args)
    out = U.EXPERIMENTS_DIR / (cfg.name or '_unnamed')
    est = validate_config(cfg)
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f'ERROR: {out} already exists. Choose a new --name, or pass --overwrite to delete '
                             'it and start again.')
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    U.start_log(out / 'train.log')
    U.banner('Experiment', cfg.name, cfg.seed)
    train_path = resolve(cfg.train_data)
    rows = U.load_train_rows(train_path)
    print_config(cfg, est, len(rows))

    meta = {'status': 'running', 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'command': ' '.join([Path(sys.executable).name] + sys.argv), 'config_file': str(args.config or ''),
            'lora_config_kwargs': lora_kwargs(cfg)}
    cfg_path = out / 'config.json'
    U.write_json(cfg_path, {**asdict(cfg), '_meta': meta})
    try:
        _run_training(cfg, out, rows, est, meta, cfg_path, train_path)
    except BaseException as exc:  # record failed / interrupted runs in config.json, then re-raise
        meta['status'] = f'failed ({type(exc).__name__}: {exc})'[:300]
        U.write_json(cfg_path, {**asdict(cfg), '_meta': meta})
        raise


def _run_training(cfg, out, rows, est, meta, cfg_path, train_path):
    from variants import REWARDS, SAMPLING
    stage = U.Stage(8)
    with stage('Importing torch / transformers / peft / trl (can take 10-60 s)...'):
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        from transformers.trainer_callback import ProgressCallback
        from trl import GRPOConfig, GRPOTrainer
    meta['library_versions'] = U.library_versions()
    U.say(f'      {meta["library_versions"]}')

    set_seed(cfg.seed)  # same position as baseline.py: before model loading / LoRA init
    bf16, dtype = U.pick_dtype()

    with stage('Loading tokenizer...'):
        tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

    with stage(f'Loading {MODEL} ({"bfloat16" if bf16 else "float16"})...'):
        if not model_in_cache():
            U.say('      Model not in local Hugging Face cache: downloading ~1 GB, this can take a few minutes...')
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to('cuda')
        device = next(model.parameters()).device
        U.say(f'      Model device: {device}')
        if device.type != 'cuda':
            raise SystemExit('ERROR: model is not on the GPU.')
        U.say(f'      {U.gpu_line()}')

    with stage('Attaching LoRA adapters and checking the parameter cap...'):
        model = get_peft_model(model, LoraConfig(**lora_kwargs(cfg)))
        # FP32 trainable adapters are important for FP16 gradient scaling (as in baseline.py).
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        non_lora = [n for n, p in model.named_parameters() if p.requires_grad and 'lora_' not in n]
        n_modules = sum(1 for n, _ in model.named_modules() if n.endswith('lora_A'))
        U.say(f'      rank={cfg.lora_rank} alpha={cfg.lora_alpha} target_modules={cfg.target_modules} '
              f'({n_modules} adapted matrices)')
        U.say(f'      Trainable parameters: {n_train:,}')
        U.say(f'      Total parameters:     {n_total:,}')
        U.say(f'      Trainable percentage: {100 * n_train / n_total:.4f}%')
        U.say(f'      Parameter cap:        {U.PARAM_CAP:,}')
        if non_lora:
            raise SystemExit(f'ERROR: non-LoRA parameters are trainable (base weights must stay frozen): {non_lora[:3]}')
        if est is not None and est != n_train:
            U.say(f'      NOTE: real count differs from the formula estimate ({est:,}).')
        U.enforce_param_cap(n_train)
        U.say('      Parameter cap check passed. LoRA setup completed.')

    with stage('Building the training dataset...'):
        sel_rows, shuffle = SAMPLING[cfg.sampling](rows, cfg)
        U.check_strategy_rows(rows, sel_rows)
        prompt_fn = PROMPTS[cfg.prompt]
        records = [{'prompt': prompt_fn(r['expression']), 'answer': int(r['answer'])} for r in sel_rows]
        if cfg.reward != 'official':  # official dataset stays identical to baseline.py
            for rec, r in zip(records, sel_rows):
                rec['difficulty'] = r['difficulty']
        ds = Dataset.from_list(records)
        plan = training_plan(cfg, len(sel_rows))
        c = U.difficulty_counts(sel_rows)
        U.say(f'      Source file:         {train_path.name} ({len(rows)} rows)')
        U.say(f'      Sampling strategy:   {cfg.sampling} (trainer shuffle={shuffle})')
        U.say(f'      Training examples:   {len(sel_rows)} (easy {c["easy"]}, medium {c["medium"]}, hard {c["hard"]})')
        U.say(f'      Optimizer steps:     {cfg.steps}')
        U.say(f'      num_generations (G): {cfg.num_generations}')
        U.say(f'      Batch size:          {cfg.per_device_train_batch_size} completions per micro-batch')
        U.say(f'      Grad accumulation:   {cfg.gradient_accumulation_steps}')
        U.say(f'      Effective batch:     {plan["completions_per_step"]} completions = {plan["prompts_per_step"]} '
              f'prompts x {cfg.num_generations} per optimizer step')
        U.say(f'      Prompts seen:        {plan["total_prompts"]} ({plan["passes_over_data"]:.2f} passes over the data)')
        U.say(f'      Reward:              {cfg.reward} ({reward_names(REWARDS[cfg.reward])})')

    with stage('Initializing GRPOTrainer...'):
        gkw = grpo_kwargs(cfg, out, bf16, shuffle)
        meta['grpo_config_kwargs'] = gkw
        meta['training_plan'] = plan
        U.write_json(cfg_path, {**asdict(cfg), '_meta': meta})
        trainer = GRPOTrainer(model=model, args=GRPOConfig(**gkw), processing_class=tok,
                              reward_funcs=REWARDS[cfg.reward], train_dataset=ds,
                              callbacks=[make_progress_callback(cfg.steps, out / 'history_live.jsonl')])
        # Keep the tqdm bar but stop it from dumping raw log dicts (our callback prints a readable block).
        if any(isinstance(cb, ProgressCallback) for cb in trainer.callback_handler.callbacks):
            class QuietProgressCallback(ProgressCallback):
                def on_log(self, *a, **k):
                    pass
            trainer.remove_callback(ProgressCallback)
            trainer.add_callback(QuietProgressCallback)
        U.say('      GRPOTrainer initialized successfully.')

    stage('GRPO training...')
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    seconds = time.monotonic() - start
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_res = torch.cuda.max_memory_reserved() / 2 ** 30

    with stage('Saving adapter, history, stats and plots...'):
        adapter_dir = out / 'adapter'
        trainer.save_model(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))
        inference.write_inference_config(adapter_dir, cfg.prompt, cfg.inference_max_new_tokens)
        history = trainer.state.log_history
        U.write_json(out / 'history.json', history)
        stats = {
            # keys produced by baseline.py
            'trainable_parameters': n_train, 'seconds': seconds, 'peak_allocated_gib': peak_alloc,
            'gpu': torch.cuda.get_device_name(), 'steps': cfg.steps, 'seed': cfg.seed,
            # extra
            'total_parameters': n_total, 'trainable_percent': 100 * n_train / n_total,
            'training_seconds': seconds, 'steps_completed': trainer.state.global_step,
            'peak_reserved_gib': peak_res, 'dtype': 'bfloat16' if bf16 else 'float16',
            **U.history_summary(history), 'library_versions': meta['library_versions'],
        }
        U.write_json(out / 'stats.json', stats)
        plots = U.plot_history(history, out, cfg.name)
        meta['status'] = 'completed'
        meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        U.write_json(cfg_path, {**asdict(cfg), '_meta': meta})

    U.rule()
    U.say('Training completed.')
    U.say(f'  Total training time:  {U.fmt_time(seconds)} ({seconds:.1f} s)')
    U.say(f'  Steps completed:      {trainer.state.global_step} / {cfg.steps}')
    U.say(f'  Trainable parameters: {n_train:,}')
    U.say(f'  Peak GPU memory:      {peak_alloc:.2f} GiB allocated, {peak_res:.2f} GiB reserved')
    if 'mean_frac_reward_zero_std' in stats:
        U.say(f'  Mean reward:          {stats["mean_reward"]:.4f} | mean frac_reward_zero_std '
              f'{stats["mean_frac_reward_zero_std"]:.3f}')
    U.say(f'  Output directory:     {out}')
    U.say(f'  Adapter checkpoint:   {adapter_dir}')
    U.say(f'  history.json:         {out / "history.json"}')
    U.say(f'  stats.json:           {out / "stats.json"}')
    for p in plots:
        U.say(f'  Plot:                 {p}')
    U.say(f'Next: python experiment.py validate --name {cfg.name}')
    U.rule()


# ================================================================================= inference
# Generation, scoring and submission writing live in inference.py (the exact inference script).


def reward_names(fns):
    return '+'.join(f.__name__ for f in (fns if isinstance(fns, (list, tuple)) else [fns]))


def _inference_setup(args, split):
    """Resolve experiment dir, its config, adapter and inference settings for validate/submit."""
    if args.base:
        name = args.name or 'frozen_base'
        out = U.EXPERIMENTS_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        cfg = read_cfg = U.read_json(out / 'config.json')
        if not cfg:
            cfg = {**asdict(Config(name=name)), '_meta': {'status': 'frozen base model (no adapter)'}}
            U.write_json(out / 'config.json', cfg)
        if read_cfg and read_cfg.get('_meta', {}).get('status') != 'frozen base model (no adapter)':
            raise SystemExit(f'ERROR: {out} is a trained experiment; do not use --base with this name.')
        adapter = None
    else:
        if not args.name:
            raise SystemExit('ERROR: pass --name <experiment> (or --base for the frozen model).')
        out = U.EXPERIMENTS_DIR / args.name
        cfg = U.read_json(out / 'config.json')
        adapter = out / 'adapter'
        if not cfg or not (adapter / 'adapter_config.json').exists():
            raise SystemExit(f'ERROR: {out} has no config.json or trained adapter/. Train it first.')
        base = U.read_json(adapter / 'adapter_config.json', {}).get('base_model_name_or_path')
        if base != MODEL:
            raise SystemExit(f'ERROR: adapter was trained on {base!r}, expected {MODEL}.')
    if cfg.get('model_name', MODEL) != MODEL or cfg.get('prompt', 'official') not in PROMPTS:
        raise SystemExit('ERROR: experiment config has an unknown model or prompt variant.')
    cfg.setdefault('prompt', 'official')
    max_new = args.max_new_tokens or cfg.get('inference_max_new_tokens', 64)
    batch = args.batch or cfg.get('inference_batch_size', 8)
    U.start_log(out / f'{split}.log')
    U.banner('Validation' if split == 'validation' else 'Test inference', out.name)
    return out, cfg, adapter, max_new, batch


def cmd_validate(args):
    out, cfg, adapter, max_new, batch = _inference_setup(args, 'validation')
    rows = U.read_rows(resolve(args.data))
    suffix = ''
    if args.limit:
        rows, suffix = rows[:args.limit], f'_limit{args.limit}'
        U.say(f'NOTE: --limit {args.limit}: evaluating only the first {len(rows)} rows (not a full validation).')
    inference.run_validation(adapter, rows, out, cfg['prompt'], max_new, batch, suffix=suffix)


def cmd_submit(args):
    out, cfg, adapter, max_new, batch = _inference_setup(args, 'test')
    inference.run_test(adapter, U.read_rows(resolve(args.data)), out, cfg['prompt'], max_new, batch)


# ================================================================================== utilities
def cmd_check(args):
    """CPU-only dry run: validate the config, estimate parameters, show data counts and the plan."""
    from variants import SAMPLING
    cfg = build_config(args)
    est = validate_config(cfg)
    rows = U.load_train_rows(resolve(cfg.train_data))
    sel, shuffle = SAMPLING[cfg.sampling](rows, cfg)
    U.check_strategy_rows(rows, sel)
    U.rule()
    U.say(f'Config check: {cfg.name}  (no GPU used)')
    U.rule()
    print_config(cfg, est, len(sel))
    c = U.difficulty_counts(sel)
    U.say(f'  Data:     {len(sel)} training rows after strategy (easy {c["easy"]}, medium {c["medium"]}, '
          f'hard {c["hard"]}); trainer shuffle={shuffle}')
    U.say('  GRPOConfig kwargs (fp16/bf16 are chosen from the GPU at run time):')
    for k, v in grpo_kwargs(cfg, U.EXPERIMENTS_DIR / cfg.name, bf16=False, shuffle=shuffle).items():
        if k not in ('fp16', 'bf16'):
            U.say(f'    {k} = {v!r}')
    U.say(f'  Parameter cap: estimate {est:,} <= {U.PARAM_CAP:,}' if est is not None else
          '  Parameter cap: estimate unavailable; the real count is enforced at training time.')
    U.say('Config OK.')


def cmd_gpu(args):
    U.banner('GPU check', '-')
    U.print_gpu_report()


def cmd_plot(args):
    out = U.EXPERIMENTS_DIR / args.name
    history = U.read_json(out / 'history.json')
    if history is None:
        raise SystemExit(f'ERROR: {out / "history.json"} not found.')
    for p in U.plot_history(history, out, args.name):
        U.say(f'Saved {p}')
    for k, v in U.history_summary(history).items():
        U.say(f'  {k}: {v:.4f}')


def cmd_summary(args):
    rows = []
    for d in sorted(U.EXPERIMENTS_DIR.glob('*/config.json')):
        d = d.parent
        c = U.read_json(d / 'config.json', {})
        s = U.read_json(d / 'stats.json', {})
        v = U.read_json(d / 'validation_metrics.json', {})
        a = v.get('accuracy', {})
        trained = (d / 'adapter').exists()
        rows.append({
            'name': d.name, 'status': c.get('_meta', {}).get('status', ''),
            'steps': c.get('steps') if trained else 0, 'lr': c.get('learning_rate') if trained else '',
            'rank': c.get('lora_rank') if trained else '', 'alpha': c.get('lora_alpha') if trained else '',
            'modules': '+'.join(c.get('target_modules', [])) if trained else '',
            'G': c.get('num_generations') if trained else '', 'temp': c.get('temperature') if trained else '',
            'beta': c.get('beta') if trained else '', 'reward': c.get('reward') if trained else '',
            'sampling': c.get('sampling') if trained else '', 'seed': c.get('seed') if trained else '',
            'trainable_params': s.get('trainable_parameters', ''), 'train_s': _r(s.get('training_seconds'), 0),
            'peak_gib': _r(s.get('peak_allocated_gib'), 2), 'gpu': s.get('gpu', ''),
            'mean_reward': _r(s.get('mean_reward'), 3), 'mean_zero_std': _r(s.get('mean_frac_reward_zero_std'), 3),
            'val_overall': _pct(a.get('overall')), 'val_easy': _pct(a.get('easy')),
            'val_medium': _pct(a.get('medium')), 'val_hard': _pct(a.get('hard')),
        })
    if not rows:
        U.say('No experiments found in experiments/.')
        return
    cols = list(rows[0])
    U.write_csv(U.EXPERIMENTS_DIR / 'summary.csv', rows, cols)
    show = ['name', 'steps', 'lr', 'rank', 'modules', 'G', 'temp', 'beta', 'reward', 'sampling',
            'trainable_params', 'train_s', 'mean_zero_std', 'val_overall', 'val_easy', 'val_medium', 'val_hard']
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in show}
    U.say('  '.join(k.ljust(widths[k]) for k in show))
    for r in rows:
        U.say('  '.join(str(r[k]).ljust(widths[k]) for k in show))
    U.say(f'\nSaved {U.EXPERIMENTS_DIR / "summary.csv"}')


def _r(x, n):
    return round(x, n) if isinstance(x, (int, float)) else ''


def _pct(x):
    return f'{100 * x:.2f}' if isinstance(x, (int, float)) else ''


def cmd_check_submission(args):
    pred_rows = U.read_rows(args.file)
    report = U.check_submission(pred_rows, U.read_rows(resolve(args.test)), resolve('sample_submission.csv'))
    U.say(f'Submission OK: {json.dumps(report)}')


# ====================================================================================== main
def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    t = sub.add_parser('train', help='train a LoRA adapter with GRPO (needs CUDA)')
    add_config_args(t)
    t.add_argument('--overwrite', action='store_true', help='delete experiments/<name>/ first if it exists')
    t.set_defaults(func=cmd_train)

    c = sub.add_parser('check', help='validate a config without a GPU (dry run)')
    add_config_args(c)
    c.set_defaults(func=cmd_check)

    for cmd, func, data, helptext in (('validate', cmd_validate, 'validation.csv', 'evaluate on validation.csv'),
                                      ('submit', cmd_submit, 'test.csv', 'create a Kaggle submission.csv')):
        e = sub.add_parser(cmd, help=helptext + ' (needs CUDA)')
        e.add_argument('--name', help='experiment name (directory under experiments/)')
        e.add_argument('--base', action='store_true',
                       help='use the frozen base model, no adapter (default name: frozen_base)')
        e.add_argument('--data', default=data, help=f'default: {data}')
        e.add_argument('--max-new-tokens', type=int, help='override the experiment setting (<= 128)')
        e.add_argument('--batch', type=int, help='override the inference batch size (default 8)')
        if cmd == 'validate':
            e.add_argument('--limit', type=int, default=0, help='only the first N rows (quick check)')
        e.set_defaults(func=func)

    g = sub.add_parser('gpu', help='print GPU diagnostics')
    g.set_defaults(func=cmd_gpu)
    pl = sub.add_parser('plot', help='re-create plots from experiments/<name>/history.json')
    pl.add_argument('--name', required=True)
    pl.set_defaults(func=cmd_plot)
    s = sub.add_parser('summary', help='table of all experiments -> experiments/summary.csv')
    s.set_defaults(func=cmd_summary)
    cs = sub.add_parser('check-submission', help='validate a submission CSV against test.csv')
    cs.add_argument('--file', required=True)
    cs.add_argument('--test', default='test.csv')
    cs.set_defaults(func=cmd_check_submission)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()

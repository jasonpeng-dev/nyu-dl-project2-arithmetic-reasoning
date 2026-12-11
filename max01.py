"""Max01 pipeline: LoRA SFT warm start -> long staged GRPO -> checkpoint selection -> submission.

  python max01.py check  --config configs/max01.json   # CPU-only dry run of the whole plan
  python max01.py sft    --config configs/max01.json   # SFT on train.csv answers ("FINAL: <answer>")
  python max01.py eval   --config configs/max01.json --checkpoint sft   # SFT-only validation
  python max01.py grpo   --config configs/max01.json   # GRPO from the SFT adapter, checkpoints
  python max01.py select --config configs/max01.json   # validate every checkpoint, pick ONE
  python max01.py final  --config configs/max01.json   # final validation + test -> submission.csv
  python max01.py report --config configs/max01.json   # summary tables
  python max01.py all    --config configs/max01.json   # all of the above, one fresh process each

Everything is written to experiments/<name>/ (see EXPERIMENTS.md). One LoRA adapter is created in the SFT
phase. GRPO continues training that same adapter: no second adapter, base weights stay frozen, and the
trainable parameter count is measured on the real model and must be <= 1,000,000.
Training uses only train.csv. Validation is used only to score checkpoints and pick one. Test inference is
inference.py: one greedy completion per question with one fixed prompt.
"""
import argparse
import contextlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import exp_utils as U
import inference
from prompts import PROMPTS

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
DEVICE = 'cuda'          # no CPU fallback (tests may patch this for a tiny-model smoke test)
SCHEDULERS = ('linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant', 'constant_with_warmup')
REFERENCE_ZERO_STD = {'Official GRPO baseline (G=4)': 0.713, 'Exp01 group-8 (G=8)': 0.623}
REFERENCE_ACCURACY = {  # validation %, as reported for earlier runs
    'Frozen base model': (46.67, 95.0, 42.0, 3.0),
    'Official GRPO baseline': (47.00, 96.0, 43.0, 2.0),
    'Exp01 group-8': (48.33, 97.0, 45.0, 3.0),
}


# ===================================================================================== config
def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    return {k: v for k, v in cfg.items()}


def prompts_per_step(g):
    return g['per_device_train_batch_size'] * g['gradient_accumulation_steps'] // g['num_generations']


def candidates(cfg):
    """Checkpoints considered for selection, in order: SFT-only, then the GRPO checkpoints."""
    return ['sft'] + [f'step_{s}' for s in cfg['grpo']['checkpoint_steps']]


def validate_config(cfg, training=False):
    """Fail fast on anything invalid or against the rules. Returns the LoRA parameter estimate.
    training=True also checks the reward name (imports variants.py; inference phases never do)."""
    LEVELS = U.LEVELS
    e = []
    if not re.fullmatch(r'[A-Za-z0-9_.\-]+', str(cfg.get('name', ''))):
        e.append('name must be non-empty: letters, digits, "_", "-", "."')
    if cfg.get('model_name') != MODEL:
        e.append(f'model_name must be {MODEL}')
    if cfg.get('prompt') not in PROMPTS:
        e.append(f'prompt must be one of {sorted(PROMPTS)}')
    lo, s, g, inf = cfg['lora'], cfg['sft'], cfg['grpo'], cfg['inference']
    if lo['rank'] < 1 or not lo['target_modules']:
        e.append('lora.rank >= 1 and non-empty lora.target_modules required')
    est = U.estimate_lora_params(lo['rank'], lo['target_modules'])
    if est is not None and est > U.PARAM_CAP:
        e.append(f'estimated LoRA parameters {est:,} exceed the {U.PARAM_CAP:,} cap')
    if s['target_format'] != 'final_only':
        e.append('sft.target_format must be "final_only" (targets come only from train.csv answers)')
    if s['epochs'] < 1 or s['learning_rate'] <= 0 or s['per_device_batch_size'] < 1 or s['gradient_accumulation_steps'] < 1:
        e.append('sft: epochs >= 1, learning_rate > 0, batch sizes >= 1 required')
    if s['lr_scheduler'] not in SCHEDULERS or g['lr_scheduler_type'] not in SCHEDULERS:
        e.append(f'schedulers must be one of {SCHEDULERS}')
    for name, w in (('sft', s['warmup_ratio']), ('grpo', g['warmup_ratio'])):
        if not 0 <= w < 1:
            e.append(f'{name}.warmup_ratio must be in [0, 1)')
    if training:
        from variants import REWARDS
        if g['reward'] not in REWARDS:
                e.append(f'grpo.reward must be one of {sorted(REWARDS)}')
    if g['num_generations'] < 2:
        e.append('grpo.num_generations must be >= 2')
    per_step = g['per_device_train_batch_size'] * g['gradient_accumulation_steps']
    if per_step % g['num_generations']:
        e.append(f'per_device_train_batch_size * gradient_accumulation_steps ({per_step}) must be divisible by '
                 f'num_generations ({g["num_generations"]})')
    if g['temperature'] <= 0 or not 0 < g['top_p'] <= 1 or g['beta'] < 0:
        e.append('grpo: temperature > 0, 0 < top_p <= 1, beta >= 0 required')
    if g['kl_reference'] not in ('sft', 'base'):
        e.append('grpo.kl_reference must be "sft" or "base"')
    if sum(st['steps'] for st in g['stages']) != g['steps']:
        e.append('sum of grpo.stages[].steps must equal grpo.steps')
    for st in g['stages']:
        w = st['weights']
        if set(w) - set(LEVELS) or any(v < 0 for v in w.values()) or abs(sum(w.values()) - 1) > 1e-6:
            e.append(f'stage {st.get("name")}: weights must be non-negative over {LEVELS} and sum to 1')
    cks = g['checkpoint_steps']
    if cks != sorted(set(cks)) or not cks or cks[0] < 1 or cks[-1] != g['steps']:
        e.append('grpo.checkpoint_steps must be increasing, >= 1, and end with grpo.steps')
    if not 1 <= inf['max_new_tokens'] <= U.MAX_INFERENCE_TOKENS:
        e.append(f'inference.max_new_tokens must be in [1, {U.MAX_INFERENCE_TOKENS}] (competition rule)')
    if g['max_completion_length'] > inf['max_new_tokens']:
        e.append('grpo.max_completion_length should not exceed inference.max_new_tokens')
    if e:
        raise SystemExit('ERROR: invalid Max01 configuration:\n  - ' + '\n  - '.join(e))
    return est


def lora_kwargs(cfg):
    lo = cfg['lora']
    return dict(task_type='CAUSAL_LM', r=lo['rank'], lora_alpha=lo['alpha'], target_modules=list(lo['target_modules']),
                lora_dropout=lo['dropout'], bias='none')


def exp_dir(cfg):
    return U.EXPERIMENTS_DIR / cfg['name']


def adapter_path(cfg, name):
    out = exp_dir(cfg)
    return out / 'sft' / 'adapter' if name == 'sft' else out / 'grpo' / 'checkpoints' / name / 'adapter'


def eval_dir(cfg, name):
    return adapter_path(cfg, name).parent


def update_meta(cfg, phase, **kw):
    path = exp_dir(cfg) / 'config.json'
    data = U.read_json(path, {}) or {k: v for k, v in cfg.items()}
    meta = data.setdefault('_meta', {})
    meta.setdefault('phases', {}).setdefault(phase, {}).update(kw)
    U.write_json(path, data)


# ===================================================================================== data
def sft_target(row):
    """The ONLY supervision used in SFT: the official train.csv answer in the required format."""
    return f'FINAL: {int(row["answer"])}'


def check_train_only(rows):
    bad = [r.get('id') for r in rows if not str(r.get('id', '')).startswith('train_')]
    if bad:
        raise SystemExit(f'ERROR: only train.csv rows may be used for training (got {bad[:3]})')


def build_sft_examples(rows, tok, prompt_fn, max_length):
    """Tokenized (prompt, target) pairs. Loss only on the target 'FINAL: <answer>' + end-of-turn token.
    The prompt is exactly the inference prompt (chat template + generation prompt)."""
    check_train_only(rows)
    end_id = tok.convert_tokens_to_ids('<|im_end|>')
    if end_id is None or end_id == getattr(tok, 'unk_token_id', None):
        end_id = tok.eos_token_id
    examples = []
    for r in rows:
        p_text = tok.apply_chat_template(prompt_fn(r['expression']), tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_text, add_special_tokens=False)['input_ids']
        c_ids = tok(sft_target(r), add_special_tokens=False)['input_ids'] + [end_id]
        ids = p_ids + c_ids
        if len(ids) > max_length:
            raise SystemExit(f'ERROR: SFT example {r["id"]} has {len(ids)} tokens > sft.max_length={max_length}; '
                             'increase max_length (examples are never truncated).')
        examples.append({'id': r['id'], 'input_ids': ids, 'labels': [-100] * len(p_ids) + c_ids})
    return examples


def collate(batch, pad_id):
    import torch
    n = max(len(b['input_ids']) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):  # right padding for training
        L = len(b['input_ids'])
        ids[i, :L] = torch.tensor(b['input_ids'])
        labels[i, :L] = torch.tensor(b['labels'])
        mask[i, :L] = 1
    return ids, mask, labels


def grpo_plan(cfg, rows):
    """Ordered GRPO prompts (staged, difficulty-weighted; only existing train rows) + per-stage report."""
    from variants import weighted_curriculum
    check_train_only(rows)
    g = cfg['grpo']
    ordered, report = weighted_curriculum(rows, g['stages'], prompts_per_step(g), cfg['seed'])
    U.check_strategy_rows(rows, ordered)
    return ordered, report


def stage_of_fn(report):
    def stage_of(step):
        for st in report:
            if st['first_step'] <= step <= st['last_step']:
                return st['name']
        return report[-1]['name']
    return stage_of


# ===================================================================================== model
def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(dtype):
    from transformers import AutoModelForCausalLM
    if not inference.model_in_cache():
        U.say('      Model not in local Hugging Face cache: downloading ~1 GB...')
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(DEVICE)
    U.say(f'      Model device: {next(model.parameters()).device} | {U.gpu_line()}')
    return model


def precision_flags(bf16):
    return {'fp16': not bf16, 'bf16': bf16}


def check_trainable(model, est=None):
    """Real trainable-parameter count on the built model; stop if > cap or if any base weight is trainable."""
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    non_lora = [n for n, p in model.named_parameters() if p.requires_grad and 'lora_' not in n]
    n_mod = sum(1 for n, _ in model.named_modules() if n.endswith('lora_A'))
    U.say(f'      Adapted matrices:     {n_mod}')
    U.say(f'      Trainable parameters: {n_train:,}  (cap {U.PARAM_CAP:,})')
    U.say(f'      Total parameters:     {n_total:,}')
    U.say(f'      Trainable percentage: {100 * n_train / n_total:.4f}%')
    if non_lora:
        raise SystemExit(f'ERROR: non-LoRA parameters are trainable (base weights must stay frozen): {non_lora[:3]}')
    if est is not None and est != n_train:
        U.say(f'      NOTE: real count differs from the formula estimate ({est:,}).')
    U.enforce_param_cap(n_train)
    U.say('      Parameter cap check passed (real count from the built model).')
    return n_train, n_total


def fp32_trainable(model):
    # FP32 trainable adapter weights are needed for FP16 gradient scaling (as in baseline.py).
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


# ===================================================================================== phases
def phase_header(cfg, title, overwrite_dir=None, overwrite=False):
    out = exp_dir(cfg)
    if overwrite_dir is not None and overwrite_dir.exists() and any(overwrite_dir.iterdir()):
        if not overwrite:
            raise SystemExit(f'ERROR: {overwrite_dir} already exists; pass --overwrite to replace it.')
        shutil.rmtree(overwrite_dir)
    out.mkdir(parents=True, exist_ok=True)
    U.start_log(out / 'train.log')
    U.banner(f'Max01 [{title}]', cfg['name'], cfg['seed'])
    return out


def cmd_check(cfg, args):
    est = validate_config(cfg, training=True)
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    s, g, inf = cfg['sft'], cfg['grpo'], cfg['inference']
    micro = math.ceil(len(rows) / s['per_device_batch_size'])
    sft_steps = s['epochs'] * math.ceil(micro / s['gradient_accumulation_steps'])
    _, report = grpo_plan(cfg, rows)
    U.rule()
    U.say(f'Max01 config check: {cfg["name"]}  (no GPU used)')
    U.rule()
    lo = cfg['lora']
    U.say(f'LoRA:   rank={lo["rank"]} alpha={lo["alpha"]} dropout={lo["dropout"]} target_modules={lo["target_modules"]}')
    U.say(f'        estimated trainable parameters {est:,} (cap {U.PARAM_CAP:,}); the real count is checked '
          'on the built model before any training' if est is not None else '        estimate n/a')
    U.say(f'Prompt: {cfg["prompt"]} (same template for training, validation and test)')
    U.say(f'SFT:    {len(rows)} train rows -> target "FINAL: <answer>", epochs={s["epochs"]}, lr={s["learning_rate"]}, '
          f'{s["lr_scheduler"]} warmup={s["warmup_ratio"]}, batch {s["per_device_batch_size"]} x accum '
          f'{s["gradient_accumulation_steps"]} -> {sft_steps} optimizer steps, max_length={s["max_length"]}')
    U.say(f'GRPO:   {g["steps"]} steps from the SFT adapter, G={g["num_generations"]}, T={g["temperature"]}, '
          f'top_p={g["top_p"]}, beta={g["beta"]} (KL reference: {g["kl_reference"]}), lr={g["learning_rate"]} '
          f'{g["lr_scheduler_type"]} warmup={g["warmup_ratio"]}, max_completion_length={g["max_completion_length"]}, '
          f'reward={g["reward"]}')
    U.say(f'        batch {g["per_device_train_batch_size"]} x accum {g["gradient_accumulation_steps"]} = '
          f'{g["per_device_train_batch_size"] * g["gradient_accumulation_steps"]} completions = '
          f'{prompts_per_step(g)} prompts x G per optimizer step')
    for st in report:
        U.say(f'        {st["name"]}: steps {st["first_step"]}-{st["last_step"]}, {st["prompts"]} prompts, '
              f'weights {st["weights"]} -> counts {st["counts"]} ({st["unique_rows"]} unique rows)')
    U.say(f'        checkpoints: {g["checkpoint_steps"]}')
    U.say(f'Select: {candidates(cfg)} on validation; best overall (ties: hard, then medium) -> final/adapter')
    U.say(f'Infer:  greedy, 1 completion, max_new_tokens={inf["max_new_tokens"]}, batch={inf["batch_size"]}')
    U.say('Config OK.')


def cmd_sft(cfg, args):
    est = validate_config(cfg, training=True)
    out = phase_header(cfg, 'SFT warm start', exp_dir(cfg), args.overwrite)
    U.write_json(out / 'config.json', {**cfg, '_meta': {'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                                                        'command': ' '.join(sys.argv)}})
    update_meta(cfg, 'sft', status='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
    s = cfg['sft']
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    sft_dir = out / 'sft'
    sft_dir.mkdir(parents=True, exist_ok=True)
    stage = U.Stage(6)
    with stage('Importing torch / transformers / peft...'):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import get_scheduler, set_seed
        from tqdm import tqdm
    set_seed(cfg['seed'])
    bf16, dtype = U.pick_dtype()
    with stage('Loading tokenizer...'):
        tok = load_tokenizer()
    with stage(f'Loading {MODEL}...'):
        model = load_base_model(dtype)
    with stage('Creating the LoRA adapter (used by SFT and continued by GRPO)...'):
        lo = cfg['lora']
        U.say(f'      rank={lo["rank"]} alpha={lo["alpha"]} dropout={lo["dropout"]} target_modules={lo["target_modules"]}')
        model = get_peft_model(model, LoraConfig(**lora_kwargs(cfg)))
        fp32_trainable(model)
        n_train, n_total = check_trainable(model, est)
        U.say('      LoRA setup completed.')
    with stage('Building SFT examples from train.csv (target = "FINAL: <official answer>")...'):
        examples = build_sft_examples(rows, tok, PROMPTS[cfg['prompt']], s['max_length'])
        lens = [len(x['input_ids']) for x in examples]
        c = U.difficulty_counts(rows)
        U.say(f'      {len(examples)} examples (easy {c["easy"]}, medium {c["medium"]}, hard {c["hard"]}); tokens '
              f'min {min(lens)} / mean {sum(lens) / len(lens):.1f} / max {max(lens)} (max_length {s["max_length"]})')
        U.say(f'      Example target: {sft_target(rows[0])!r} for {rows[0]["expression"]!r}')

    stage('SFT training...')
    bs, ga, epochs = s['per_device_batch_size'], s['gradient_accumulation_steps'], s['epochs']
    micro_per_epoch = math.ceil(len(examples) / bs)
    steps_per_epoch = math.ceil(micro_per_epoch / ga)
    total = epochs * steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s['learning_rate'], weight_decay=s['weight_decay'])
    sched = get_scheduler(s['lr_scheduler'], opt, num_warmup_steps=round(s['warmup_ratio'] * total),
                          num_training_steps=total)
    use_scaler = dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    U.say(f'      {epochs} epochs x {steps_per_epoch} optimizer steps = {total} steps | batch {bs} x accum {ga} | '
          f'lr {s["learning_rate"]} {s["lr_scheduler"]} warmup {round(s["warmup_ratio"] * total)} steps | '
          f'{"fp16 autocast + GradScaler" if use_scaler else str(dtype).replace("torch.", "")}')
    gen = torch.Generator().manual_seed(cfg['seed'])
    model.train()
    model.config.use_cache = False
    history, step, t0 = [], 0, time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    bar = tqdm(total=total, desc='SFT', unit='step', mininterval=1.0)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(examples), generator=gen).tolist()
        micro = [perm[i:i + bs] for i in range(0, len(perm), bs)]
        losses = []
        for mi, idx in enumerate(micro):
            group = min(ga, len(micro) - (mi // ga) * ga)
            ids, mask, labels = (t.to(DEVICE) for t in collate([examples[j] for j in idx], tok.pad_token_id))
            amp = contextlib.nullcontext() if dtype == torch.float32 else torch.autocast(DEVICE, dtype=dtype)
            with amp:
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            scaler.scale(loss / group).backward()
            losses.append(loss.item())
            if (mi + 1) % ga == 0 or mi == len(micro) - 1:
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(params, s['max_grad_norm']).item()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                rec = {'step': step, 'epoch': epoch, 'loss': sum(losses) / len(losses), 'grad_norm': gnorm,
                       'learning_rate': sched.get_last_lr()[0]}
                history.append(rec)
                losses = []
                bar.update(1)
                if step % s['log_every'] == 0 or step == 1 or step == total:
                    el = time.monotonic() - t0
                    tqdm.write(f'[SFT] epoch {epoch}/{epochs} | step {step}/{total} | loss {rec["loss"]:.4f} | '
                               f'lr {rec["learning_rate"]:.2e} | grad_norm {gnorm:.3f} | elapsed {U.fmt_time(el)} | '
                               f'ETA {U.fmt_time(el / step * (total - step))} | {U.gpu_line()}')
    bar.close()
    seconds = time.monotonic() - t0
    model.save_pretrained(str(sft_dir / 'adapter'))
    tok.save_pretrained(str(sft_dir / 'adapter'))
    inference.write_inference_config(sft_dir / 'adapter', cfg['prompt'], cfg['inference']['max_new_tokens'])
    stats = {'phase': 'sft', 'trainable_parameters': n_train, 'total_parameters': n_total,
             'trainable_percent': 100 * n_train / n_total, 'examples': len(examples), 'epochs': epochs,
             'steps': total, 'seconds': seconds, 'first_loss': history[0]['loss'], 'final_loss': history[-1]['loss'],
             'final_epoch_mean_loss': sum(h['loss'] for h in history if h['epoch'] == epochs) / steps_per_epoch,
             'peak_allocated_gib': U.gpu_stats().get('peak_allocated_gib'), 'gpu': U.gpu_stats().get('gpu'),
             'dtype': 'bfloat16' if bf16 else 'float16', 'library_versions': U.library_versions()}
    U.write_json(sft_dir / 'stats.json', stats)
    U.write_json(sft_dir / 'history.json', history)
    plot_sft_loss(history, sft_dir / 'sft_loss.png')
    update_meta(cfg, 'sft', status='completed', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    U.rule()
    U.say('SFT completed.')
    U.say(f'  Steps {total} | time {U.fmt_time(seconds)} | loss {stats["first_loss"]:.4f} -> {stats["final_loss"]:.4f} | '
          f'peak GPU {stats["peak_allocated_gib"] or 0:.2f} GiB')
    U.say(f'  Adapter: {sft_dir / "adapter"}')
    U.rule()


def plot_sft_loss(history, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([h['step'] for h in history], [h['loss'] for h in history], lw=1)
    ax.set_xlabel('SFT optimizer step')
    ax.set_ylabel('Loss (target tokens)')
    ax.set_title('SFT warm-start loss')
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(cfg, name, reuse=True):
    """Full validation of one candidate adapter (reuses an existing result with identical settings)."""
    d, adapter = eval_dir(cfg, name), adapter_path(cfg, name)
    if not (adapter / 'adapter_config.json').exists():
        raise SystemExit(f'ERROR: checkpoint {name} not found at {adapter}')
    inf = cfg['inference']
    old = U.read_json(d / 'validation_metrics.json')
    if reuse and old and old.get('n') == 300 and old.get('inference', {}).get('max_new_tokens') == inf['max_new_tokens'] \
            and old['inference'].get('prompt') == cfg['prompt'] and old['inference'].get('batch_size') == inf['batch_size']:
        U.say(f'      Reusing existing validation result for {name} (same prompt / tokens / batch).')
        U.print_accuracy(old['by_level'], f'Validation Results: {name}')
        return old
    rows = U.read_rows(U.ROOT / 'validation.csv')
    return inference.run_validation(adapter, rows, d, cfg['prompt'], inf['max_new_tokens'], inf['batch_size'],
                                    desc='Validation', title=f'Validation Results: {name}')


def cmd_eval(cfg, args):
    validate_config(cfg)
    phase_header(cfg, f'validation of {args.checkpoint}')
    m = evaluate_checkpoint(cfg, args.checkpoint, reuse=False)
    if args.checkpoint == 'sft':
        U.say('\nSFT-only validation score (reported separately in the final report):')
        U.say('  ' + ' | '.join(f'{k} {100 * v:.2f}%' for k, v in m['accuracy'].items()))


def cmd_grpo(cfg, args):
    from variants import REWARDS
    est = validate_config(cfg, training=True)
    out = exp_dir(cfg)
    sft_adapter = out / 'sft' / 'adapter'
    if not (sft_adapter / 'adapter_config.json').exists():
        raise SystemExit(f'ERROR: SFT adapter not found at {sft_adapter}; run the sft phase first.')
    phase_header(cfg, 'GRPO from the SFT adapter', out / 'grpo', overwrite=True)
    g = cfg['grpo']
    grpo_dir = out / 'grpo'
    grpo_dir.mkdir(parents=True, exist_ok=True)
    for f in ('history_live.jsonl',):
        (out / f).unlink(missing_ok=True)
    update_meta(cfg, 'grpo', status='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    ordered, report = grpo_plan(cfg, rows)
    U.write_json(grpo_dir / 'sampling_counts.json', report)
    stage_of = stage_of_fn(report)

    stage = U.Stage(7)
    with stage('Importing torch / transformers / peft / trl...'):
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import TrainerCallback, set_seed
        from transformers.trainer_callback import ProgressCallback
        from trl import GRPOConfig, GRPOTrainer
        import experiment
    set_seed(cfg['seed'])
    bf16, dtype = U.pick_dtype()
    with stage('Loading tokenizer...'):
        tok = load_tokenizer()
    with stage(f'Loading {MODEL} + the SFT adapter (trainable; GRPO continues the same adapter)...'):
        model = load_base_model(dtype)
        model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=True)
        fp32_trainable(model)
        n_train, n_total = check_trainable(model, est)
    with stage('Building the staged GRPO prompt sequence (only existing train.csv rows)...'):
        prompt_fn = PROMPTS[cfg['prompt']]
        records = [{'prompt': prompt_fn(r['expression']), 'answer': int(r['answer']), 'difficulty': r['difficulty']}
                   for r in ordered]
        p_lens = [len(tok.apply_chat_template(prompt_fn(e), tokenize=True, add_generation_prompt=True))
                  for e in sorted({r['expression'] for r in ordered})]
        if max(p_lens) > g['max_prompt_length']:
            raise SystemExit(f'ERROR: prompts have up to {max(p_lens)} tokens > grpo.max_prompt_length.')
        ds = Dataset.from_list(records)
        for st in report:
            U.say(f'      {st["name"]}: steps {st["first_step"]}-{st["last_step"]} | {st["prompts"]} prompts | '
                  f'weights {st["weights"]} | sampled easy {st["counts"]["easy"]}, medium {st["counts"]["medium"]}, '
                  f'hard {st["counts"]["hard"]} ({st["unique_rows"]} unique rows)')
        U.say(f'      {prompts_per_step(g)} prompts x G={g["num_generations"]} = '
              f'{g["per_device_train_batch_size"] * g["gradient_accumulation_steps"]} completions per optimizer step '
              f'(micro-batch {g["per_device_train_batch_size"]}, accumulation {g["gradient_accumulation_steps"]}); '
              f'longest prompt {max(p_lens)} tokens (limit {g["max_prompt_length"]})')
        U.say(f'      Reward: {g["reward"]} ({experiment.reward_names(REWARDS[g["reward"]])}); '
              f'checkpoints at steps {g["checkpoint_steps"]}')

    save_at = {s: grpo_dir / 'checkpoints' / f'step_{s}' / 'adapter' for s in g['checkpoint_steps']}
    for st in report:
        save_at.setdefault(st['last_step'], None)

    class SaveAdapters(TrainerCallback):
        def on_step_end(self, args_, state, control, model=None, **kw):
            step = state.global_step
            targets = [p for p in (save_at.get(step),) if p] + \
                      [grpo_dir / st['name'] / 'adapter' for st in report if st['last_step'] == step]
            for path in targets:
                m = getattr(model, 'module', model)
                m.save_pretrained(str(path))
                inference.write_inference_config(path, cfg['prompt'], cfg['inference']['max_new_tokens'])
                print(f'\n>>> Saved adapter at step {step}: {path}', flush=True)

    with stage('Initializing GRPOTrainer...'):
        gkw = dict(output_dir=str(grpo_dir / 'trainer'), max_steps=g['steps'],
                   per_device_train_batch_size=g['per_device_train_batch_size'],
                   gradient_accumulation_steps=g['gradient_accumulation_steps'], num_generations=g['num_generations'],
                   max_prompt_length=g['max_prompt_length'], max_completion_length=g['max_completion_length'],
                   learning_rate=g['learning_rate'], lr_scheduler_type=g['lr_scheduler_type'],
                   warmup_ratio=g['warmup_ratio'], temperature=g['temperature'], top_p=g['top_p'], top_k=g['top_k'],
                   beta=g['beta'], loss_type=g['loss_type'], num_iterations=g['num_iterations'],
                   **precision_flags(bf16), gradient_checkpointing=g['gradient_checkpointing'],
                   gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False,
                   logging_steps=g['logging_steps'], save_strategy='no', report_to='none',
                   remove_unused_columns=False, seed=cfg['seed'], shuffle_dataset=False)
        update_meta(cfg, 'grpo', grpo_config_kwargs=gkw)
        trainer = GRPOTrainer(model=model, args=GRPOConfig(**gkw), processing_class=tok,
                              reward_funcs=REWARDS[g['reward']], train_dataset=ds,
                              callbacks=[experiment.make_progress_callback(g['steps'], out / 'history_live.jsonl',
                                                                           stage_of), SaveAdapters()])
        if any(isinstance(cb, ProgressCallback) for cb in trainer.callback_handler.callbacks):
            class QuietProgressCallback(ProgressCallback):
                def on_log(self, *a, **k):
                    pass
            trainer.remove_callback(ProgressCallback)
            trainer.add_callback(QuietProgressCallback)
        if g['beta'] > 0 and g['kl_reference'] == 'sft':
            # TRL's default KL reference for a PEFT model is the base model with the adapter disabled. Here the
            # reference is a frozen copy of the SFT adapter instead (never trained, never saved).
            if trainer.ref_model is not None:
                raise SystemExit('ERROR: unexpected TRL reference-model setup.')
            ref = PeftModel.from_pretrained(load_base_model(dtype), str(sft_adapter), is_trainable=False)
            ref.eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            trainer.ref_model = trainer.accelerator.prepare_model(ref, evaluation_mode=True)
            U.say('      KL reference: frozen SFT adapter (separate copy, no trainable parameters).')
        else:
            U.say(f'      KL reference: {"none (beta = 0)" if g["beta"] == 0 else "base model (adapter disabled)"}.')
        if sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) != n_train:
            raise SystemExit('ERROR: trainable parameter count changed after trainer setup.')
        U.say('      GRPOTrainer initialized successfully.')

    stage(f'GRPO training ({g["steps"]} optimizer steps)...')
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    seconds = time.monotonic() - t0
    peak_alloc, peak_res = torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30
    shutil.rmtree(grpo_dir / 'trainer', ignore_errors=True)  # empty: save_strategy='no'

    history = [dict(h, stage=stage_of(h['step'])) if 'step' in h else h for h in trainer.state.log_history]
    U.write_json(out / 'history.json', history)
    per_stage = {}
    for st in report:
        part = [h for h in history if h.get('stage') == st['name']]
        per_stage[st['name']] = {**U.history_summary(part), 'sampled_counts': st['counts'], 'steps': st['steps']}
    stats = {'phase': 'grpo', 'trainable_parameters': n_train, 'total_parameters': n_total,
             'trainable_percent': 100 * n_train / n_total, 'seconds': seconds, 'steps': g['steps'],
             'steps_completed': trainer.state.global_step, 'peak_allocated_gib': peak_alloc,
             'peak_reserved_gib': peak_res, 'gpu': torch.cuda.get_device_name(),
             'dtype': 'bfloat16' if bf16 else 'float16', **U.history_summary(history), 'per_stage': per_stage,
             'library_versions': U.library_versions()}
    U.write_json(grpo_dir / 'stats.json', stats)
    markers = [(st['last_step'], st['name']) for st in report[:-1]]
    plots = U.plot_history(history, out, f'{cfg["name"]} GRPO', markers=markers)
    update_meta(cfg, 'grpo', status='completed', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    U.rule()
    U.say('GRPO training completed.')
    U.say(f'  Steps {trainer.state.global_step}/{g["steps"]} | time {U.fmt_time(seconds)} | peak GPU {peak_alloc:.2f} GiB '
          f'allocated, {peak_res:.2f} GiB reserved')
    print_signal(stats)
    for p in plots:
        U.say(f'  Plot: {p}')
    U.rule()


def print_signal(grpo_stats):
    U.say('\nGRPO learning signal (means over all logging steps):')
    U.say(f'  mean reward {grpo_stats.get("mean_reward", float("nan")):.4f} | mean reward_std '
          f'{grpo_stats.get("mean_reward_std", float("nan")):.4f} | mean KL {grpo_stats.get("mean_kl", float("nan")):.5f}')
    for name, v in REFERENCE_ZERO_STD.items():
        U.say(f'  {name:30s} frac_reward_zero_std ~ {v:.3f}')
    U.say(f'  {"Max01 (this run)":30s} frac_reward_zero_std = {grpo_stats.get("mean_frac_reward_zero_std", float("nan")):.3f}')
    for name, st in grpo_stats.get('per_stage', {}).items():
        U.say(f'    {name}: reward {st.get("mean_reward", float("nan")):.4f} | reward_std '
              f'{st.get("mean_reward_std", float("nan")):.4f} | zero_std {st.get("mean_frac_reward_zero_std", float("nan")):.3f}'
              f' | sampled {st["sampled_counts"]}')


def select_best(results):
    """results: {name: {'overall','easy','medium','hard'}} in candidate order -> ONE name.
    Highest overall; ties -> higher hard; then higher medium; then the earlier candidate."""
    names = list(results)
    return max(names, key=lambda n: (results[n]['overall'], results[n]['hard'], results[n]['medium'],
                                     -names.index(n)))


def cmd_select(cfg, args):
    validate_config(cfg)
    out = phase_header(cfg, 'checkpoint selection on validation')
    names = candidates(cfg)
    results = {}
    for i, name in enumerate(names, 1):
        U.say(f'\nCheckpoint {i}/{len(names)}: {name}  ({adapter_path(cfg, name)})')
        results[name] = evaluate_checkpoint(cfg, name)['accuracy']
    best = select_best(results)
    rows = [{'checkpoint': n, **{k: round(100 * results[n][k], 2) for k in ('overall', 'easy', 'medium', 'hard')},
             'selected': n == best} for n in names]
    U.write_csv(out / 'checkpoint_validation.csv', rows, ['checkpoint', 'overall', 'easy', 'medium', 'hard', 'selected'])
    final_adapter = out / 'final' / 'adapter'
    if final_adapter.exists():
        shutil.rmtree(final_adapter)
    shutil.copytree(adapter_path(cfg, best), final_adapter)
    U.write_json(out / 'best_checkpoint.json', {
        'selected': best, 'source_adapter': str(adapter_path(cfg, best)), 'final_adapter': str(final_adapter),
        'validation_accuracy': results[best], 'rule': 'highest overall; ties -> hard, then medium, then earlier',
        'candidates': {n: results[n] for n in names}, 'note': 'a single adapter is used for the submission'})
    print_checkpoint_table(rows)
    U.say(f'\nSelected ONE checkpoint: {best} -> copied to {final_adapter}')
    update_meta(cfg, 'select', status='completed', selected=best)


def print_checkpoint_table(rows):
    U.say('\nCheckpoint      Overall    Easy  Medium    Hard')
    for r in rows:
        U.say(f'{r["checkpoint"]:12s} {r["overall"]:8.2f} {r["easy"]:7.2f} {r["medium"]:7.2f} {r["hard"]:7.2f}'
              f'{"   <- selected" if r["selected"] else ""}')


def cmd_final(cfg, args):
    validate_config(cfg)
    out = phase_header(cfg, 'final validation + test inference')
    final_dir = out / 'final'
    adapter = final_dir / 'adapter'
    if not (adapter / 'adapter_config.json').exists():
        raise SystemExit('ERROR: final/adapter not found; run the select phase first.')
    best = U.read_json(out / 'best_checkpoint.json', {})
    inf = cfg['inference']
    U.say(f'Final adapter: {adapter} (selected checkpoint: {best.get("selected")})')
    stage = U.Stage(2)
    stage('Final validation (300 questions, single greedy completion each)...')
    m = inference.run_validation(adapter, U.read_rows(U.ROOT / 'validation.csv'), final_dir, cfg['prompt'],
                                 inf['max_new_tokens'], inf['batch_size'], title='Final Validation Results')
    stage('Test inference (600 questions, single greedy completion each)...')
    rep = inference.run_test(adapter, U.read_rows(U.ROOT / 'test.csv'), final_dir, cfg['prompt'],
                             inf['max_new_tokens'], inf['batch_size'])
    sft, grpo = U.read_json(out / 'sft' / 'stats.json', {}), U.read_json(out / 'grpo' / 'stats.json', {})
    U.write_json(out / 'stats.json', {
        'trainable_parameters': grpo.get('trainable_parameters', sft.get('trainable_parameters')),
        'gpu': grpo.get('gpu', sft.get('gpu')), 'sft_seconds': sft.get('seconds'), 'grpo_seconds': grpo.get('seconds'),
        'training_seconds': (sft.get('seconds') or 0) + (grpo.get('seconds') or 0),
        'peak_allocated_gib': max(sft.get('peak_allocated_gib') or 0, grpo.get('peak_allocated_gib') or 0),
        'selected_checkpoint': best.get('selected'), 'final_validation_accuracy': m['accuracy'],
        'sft_validation_accuracy': (U.read_json(out / 'sft' / 'validation_metrics.json', {}) or {}).get('accuracy'),
        'submission_rows': rep['rows'], 'invalid_format_test_predictions': rep['invalid_format_predictions'],
        **{k: v for k, v in grpo.items() if k.startswith(('mean_', 'last_'))}, 'grpo_per_stage': grpo.get('per_stage'),
        'sft': sft, 'grpo': {k: v for k, v in grpo.items() if k != 'per_stage'}})
    update_meta(cfg, 'final', status='completed', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    U.say(f'\nSubmission: {final_dir / "submission.csv"}')


def cmd_report(cfg, args):
    out = exp_dir(cfg)
    sft = U.read_json(out / 'sft' / 'stats.json', {})
    sftv = U.read_json(out / 'sft' / 'validation_metrics.json', {})
    grpo = U.read_json(out / 'grpo' / 'stats.json', {})
    best = U.read_json(out / 'best_checkpoint.json', {})
    fin = U.read_json(out / 'final' / 'validation_metrics.json', {})
    U.rule('=', 72)
    U.say(f'Max01 report: {out}')
    U.rule('=', 72)
    n_train = grpo.get('trainable_parameters') or sft.get('trainable_parameters') or 0
    U.say(f'Trainable parameters: {n_train:,} (cap {U.PARAM_CAP:,}) | GPU: {grpo.get("gpu", sft.get("gpu"))} ({grpo.get("dtype", sft.get("dtype"))})')
    U.say(f'Training time: SFT {(sft.get("seconds") or 0) / 60:.1f} min + GRPO {(grpo.get("seconds") or 0) / 60:.1f} min'
          f' | peak GPU {max(sft.get("peak_allocated_gib") or 0, grpo.get("peak_allocated_gib") or 0):.2f} GiB')
    U.say('\nValidation accuracy (%)            Overall    Easy  Medium    Hard')
    for name, (o, e, m, h) in REFERENCE_ACCURACY.items():
        U.say(f'{name + " (reported)":34s} {o:8.2f} {e:7.2f} {m:7.2f} {h:7.2f}')
    for name, met in (('Max01 SFT-only', sftv), ('Max01 final (selected checkpoint)', fin)):
        a = met.get('accuracy')
        if a:
            U.say(f'{name:34s} {100 * a["overall"]:8.2f} {100 * a["easy"]:7.2f} {100 * a["medium"]:7.2f} '
                  f'{100 * a["hard"]:7.2f}')
    rows = U.read_rows(out / 'checkpoint_validation.csv') if (out / 'checkpoint_validation.csv').exists() else []
    if rows:
        print_checkpoint_table([{**r, **{k: float(r[k]) for k in ('overall', 'easy', 'medium', 'hard')},
                                 'selected': r['selected'] == 'True'} for r in rows])
        U.say(f'Selected checkpoint: {best.get("selected")}')
    if grpo:
        print_signal(grpo)
    sub = out / 'final' / 'submission.csv'
    if sub.exists():
        U.say(f'\nsubmission.csv: {sub} ({len(U.read_rows(sub))} rows)')


def cmd_all(cfg, args):
    for phase in (['sft', '--overwrite'] if args.overwrite else ['sft'],
                  ['eval', '--checkpoint', 'sft'], ['grpo'], ['select'], ['final'], ['report']):
        r = subprocess.run([sys.executable, '-u', __file__, phase[0], '--config', str(args.config), *phase[1:]])
        if r.returncode:
            raise SystemExit(f'ERROR: phase {phase[0]} failed (exit code {r.returncode}).')


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check', 'sft', 'eval', 'grpo', 'select', 'final', 'report', 'all'])
    p.add_argument('--config', type=Path, default=Path('configs/max01.json'))
    p.add_argument('--checkpoint', default='sft', help='for eval: sft or step_<N>')
    p.add_argument('--overwrite', action='store_true', help='sft/all: delete experiments/<name>/ first')
    a = p.parse_args(argv)
    cfg = load_config(a.config if a.config.is_absolute() else U.ROOT / a.config)
    {'check': cmd_check, 'sft': cmd_sft, 'eval': cmd_eval, 'grpo': cmd_grpo, 'select': cmd_select,
     'final': cmd_final, 'report': cmd_report, 'all': cmd_all}[a.command](cfg, a)


if __name__ == '__main__':
    main()

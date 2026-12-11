"""Final01 pipeline: algorithmic-scratchpad SFT (2 LoRA architectures x 4 epochs) -> offline screening ->
G=16 GRPO on the informative train questions -> checkpoint selection on validation -> one submission.

  python final01.py check                                  # CPU-only dry run of the whole plan (no model)
  python final01.py prepare                                # build + check all train scratchpads, token lengths
  python final01.py sft --candidate qvo                    # SFT candidate A, validation after every epoch
  python final01.py sft --candidate all_linear             # SFT candidate B
  python final01.py sft-select                             # best (architecture, epoch) -> sft_best/adapter
  python final01.py screen                                 # 8 samples per train prompt -> screening.csv
  python final01.py grpo                                   # GRPO from sft_best (auto micro-batch fallback)
  python final01.py select                                 # validate GRPO checkpoints, pick ONE adapter
  python final01.py final                                  # final validation + test -> submission.csv
  python final01.py report                                 # report_summary.json / report_tables.csv
  python final01.py all                                    # everything above, one fresh process per phase

Rules (project2.pdf): Qwen2.5-0.5B-Instruct + ONE LoRA adapter (<= 1,000,000 trainable parameters, counted on the
real model; base weights frozen). Training uses only train.csv (SFT targets are deterministic scratchpads of the
existing train rows and their official answers; the GRPO reward compares with train labels only). Validation is
used only to choose epochs/checkpoints. Test inference = inference.py: fixed prompt, one greedy completion,
<= 128 new tokens, the official parser; no reward, no evaluator, no test labels.
"""
import argparse
import json
import math
import random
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
DEVICE = 'cuda'
CONFIG = Path('configs/final01.json')
SCHEDULERS = ('linear', 'cosine', 'constant', 'constant_with_warmup')
OOM_EXIT = 75  # grpo-run exit code when CUDA runs out of memory (the driver retries with a smaller micro-batch)
REFERENCE_ACCURACY = {  # validation %, reported for earlier runs (overall, easy, medium, hard)
    'Frozen base model': (46.67, 95.0, 42.0, 3.0),
    'Official GRPO baseline': (47.00, 96.0, 43.0, 2.0),
    'Exp01 group-8': (48.33, 97.0, 45.0, 3.0),
    'Max01 SFT-only': (57.33, 100.0, 64.0, 8.0),
    'Max01 GRPO best (step 250)': (59.33, 99.0, 69.0, 10.0),
}


# ===================================================================================== config
def load_config(path=None):
    path = Path(path or CONFIG)
    return json.loads((path if path.is_absolute() else U.ROOT / path).read_text(encoding='utf-8'))


def lora_kwargs(spec):
    """PEFT LoraConfig kwargs. Heterogeneous ranks use PEFT rank_pattern / alpha_pattern."""
    ranks, alphas = spec['ranks'], spec['alphas']
    base_r = min(ranks.values())
    base_a = next(alphas[m] for m in spec['target_modules'] if ranks[m] == base_r)
    kw = dict(task_type='CAUSAL_LM', r=base_r, lora_alpha=base_a, target_modules=list(spec['target_modules']),
              lora_dropout=spec['dropout'], bias='none')
    rp = {m: r for m, r in ranks.items() if r != base_r}
    ap = {m: a for m, a in alphas.items() if a != base_a}
    if rp:
        kw['rank_pattern'] = rp
    if ap:
        kw['alpha_pattern'] = ap
    return kw


def prompts_per_step(g, micro=None):
    bs, ga = micro or (g['per_device_train_batch_size'], g['gradient_accumulation_steps'])
    return bs * ga // g['num_generations']


def validate_config(cfg, training=False):
    """Fail fast on anything invalid or against the rules. Returns {candidate: estimated parameters}."""
    e = []
    if not re.fullmatch(r'[A-Za-z0-9_.\-]+', str(cfg.get('name', ''))):
        e.append('name must be letters/digits/_-.')
    if cfg.get('model_name') != MODEL:
        e.append(f'model_name must be {MODEL}')
    if cfg.get('prompt') not in PROMPTS:
        e.append(f'prompt must be one of {sorted(PROMPTS)}')
    est = {}
    for name, spec in cfg['lora_candidates'].items():
        if set(spec['ranks']) != set(spec['target_modules']) or set(spec['alphas']) != set(spec['target_modules']):
            e.append(f'{name}: ranks/alphas must list exactly the target_modules')
            continue
        if any(r < 1 for r in spec['ranks'].values()):
            e.append(f'{name}: ranks must be >= 1')
        n = U.estimate_lora_params_per_module(spec['ranks'])
        est[name] = n
        if n is None or n > U.PARAM_CAP:
            e.append(f'{name}: estimated LoRA parameters {n} exceed the {U.PARAM_CAP:,} cap (no automatic rank change)')
        if n != spec.get('expected_parameters'):
            e.append(f'{name}: formula gives {n}, config expects {spec.get("expected_parameters")}')
    s, sc, g, inf = cfg['sft'], cfg['screening'], cfg['grpo'], cfg['inference']
    if s['target_format'] != 'algorithmic_scratchpad':
        e.append('sft.target_format must be "algorithmic_scratchpad"')
    if s['epochs'] < 1 or s['learning_rate'] <= 0 or s['examples_per_epoch'] < 5:
        e.append('sft: epochs >= 1, learning_rate > 0, examples_per_epoch >= 5')
    for sched in (s['lr_scheduler'], g['lr_scheduler_type']):
        if sched not in SCHEDULERS:
            e.append(f'scheduler {sched} not in {SCHEDULERS}')
    if sc['rollouts'] < 2 or sc['max_new_tokens'] > U.MAX_INFERENCE_TOKENS:
        e.append('screening: rollouts >= 2 and max_new_tokens <= 128')
    if g['num_generations'] < 2:
        e.append('grpo.num_generations must be >= 2')
    for bs, ga in g['microbatch_fallbacks']:
        if bs * ga != g['per_device_train_batch_size'] * g['gradient_accumulation_steps']:
            e.append(f'micro-batch fallback {bs}x{ga} must keep the same completions per step')
        if (bs * ga) % g['num_generations']:
            e.append(f'{bs}x{ga} completions per step must be divisible by num_generations (TRL generation batch)')
    if [g['per_device_train_batch_size'], g['gradient_accumulation_steps']] != g['microbatch_fallbacks'][0]:
        e.append('grpo.microbatch_fallbacks[0] must equal the primary per_device x accumulation setting')
    if sum(st['steps'] for st in g['stages']) != g['steps']:
        e.append('sum of grpo.stages[].steps must equal grpo.steps')
    for st in g['stages']:
        w = st['weights']
        if set(w) - {'MIXED', 'PROCESS_PROGRESS'} or abs(sum(w.values()) - 1) > 1e-6 or min(w.values()) < 0:
            e.append(f'stage {st["name"]}: weights over MIXED/PROCESS_PROGRESS must be >= 0 and sum to 1')
    cks = g['checkpoint_steps']
    if cks != sorted(set(cks)) or cks[-1] != g['steps'] or cks[0] < 1:
        e.append('grpo.checkpoint_steps must be increasing and end with grpo.steps')
    if not 1 <= inf['max_new_tokens'] <= U.MAX_INFERENCE_TOKENS or g['max_completion_length'] > inf['max_new_tokens']:
        e.append('inference.max_new_tokens must be in [1, 128] and >= grpo.max_completion_length')
    if inf.get('repetition_penalty') not in (None, 1.0):
        e.append('inference.repetition_penalty must be 1.0 (plain greedy) or null (model default)')
    if g['beta'] < 0 or g['temperature'] <= 0 or not 0 < g['top_p'] <= 1:
        e.append('grpo: beta >= 0, temperature > 0, 0 < top_p <= 1')
    if training:
        from variants import REWARDS
        if g['reward'] not in REWARDS:
            e.append(f'grpo.reward must be one of {sorted(REWARDS)}')
    if e:
        raise SystemExit('ERROR: invalid Final01 configuration:\n  - ' + '\n  - '.join(e))
    return est


def exp_dir(cfg):
    return U.EXPERIMENTS_DIR / cfg['name']


def update_meta(cfg, phase, **kw):
    path = exp_dir(cfg) / 'config.json'
    data = U.read_json(path, {}) or dict(cfg)
    data.setdefault('_meta', {}).setdefault('phases', {}).setdefault(phase, {}).update(kw)
    U.write_json(path, data)


def phase_header(cfg, title):
    out = exp_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'config.json').exists():
        U.write_json(out / 'config.json', {**cfg, '_meta': {'created': time.strftime('%Y-%m-%d %H:%M:%S')}})
    U.start_log(out / 'train.log')
    U.banner(f'Final01 [{title}]', cfg['name'], cfg['seed'])
    return out


# ===================================================================================== SFT data
def sft_epoch_plan(rows, epochs, per_epoch, seed):
    """Template-balanced epochs over EXISTING train rows (repeats allowed, nothing new).
    Each epoch takes ~per_epoch/5 rows of every template from a seeded per-template stream that cycles through
    all rows of the template before repeating any. Returns (list of epochs [list of rows], report)."""
    from scratchpad import TEMPLATES, check_train_row, template_of
    for r in rows:
        check_train_row(r)
    by_t = {t: sorted((r for r in rows if template_of(r['expression']) == t), key=lambda r: r['id']) for t in TEMPLATES}
    other = [r['id'] for r in rows if template_of(r['expression']) not in TEMPLATES]
    if other:
        raise SystemExit(f'ERROR: train rows with an unknown template: {other[:3]}')
    present = [t for t in TEMPLATES if by_t[t]]
    rng = random.Random(seed)
    queues = {t: [] for t in present}
    base, extra = divmod(per_epoch, len(present))
    plan, report, id_counts = [], [], {}
    for ep in range(1, epochs + 1):
        picks = []
        for i, t in enumerate(present):
            n = base + (1 if i < extra else 0)
            for _ in range(n):
                if not queues[t]:
                    queues[t] = list(by_t[t])
                    rng.shuffle(queues[t])
                picks.append(queues[t].pop())
        rng.shuffle(picks)
        plan.append(picks)
        for r in picks:
            id_counts[r['id']] = id_counts.get(r['id'], 0) + 1
        report.append({'epoch': ep, 'examples': len(picks),
                       'templates': {t: sum(template_of(r['expression']) == t for r in picks) for t in present},
                       'unique_rows': len({r['id'] for r in picks})})
    return plan, {'epochs': report, 'id_counts': id_counts, 'train_rows_used': len(id_counts),
                  'template_rows_available': {t: len(by_t[t]) for t in present}}


def build_sft_examples(rows, tok, prompt_fn, max_length):
    """{id: tokenized example}. Loss only on the scratchpad target + <|im_end|>; prompt tokens -> -100."""
    from scratchpad import check_train_row, scratchpad_target
    end_id = tok.convert_tokens_to_ids('<|im_end|>')
    out = {}
    for r in rows:
        check_train_row(r)
        p_ids = tok.apply_chat_template(prompt_fn(r['expression']), tokenize=True, add_generation_prompt=True)
        c_ids = tok(scratchpad_target(r), add_special_tokens=False)['input_ids'] + [end_id]
        ids = list(p_ids) + c_ids
        if len(ids) > max_length:
            raise SystemExit(f'ERROR: SFT example {r["id"]} has {len(ids)} tokens > sft.max_length={max_length}')
        if len(c_ids) > U.MAX_INFERENCE_TOKENS:
            raise SystemExit(f'ERROR: target of {r["id"]} has {len(c_ids)} tokens > 128 (could not be generated)')
        out[r['id']] = {'id': r['id'], 'input_ids': ids, 'labels': [-100] * len(p_ids) + c_ids,
                        'target_tokens': len(c_ids), 'prompt_tokens': len(p_ids)}
    return out


# ===================================================================================== evaluation helpers
def trace_metrics(traces_path):
    """Extra validation metrics from the saved traces: per-template accuracy, invalid FINAL, scratchpad use."""
    from scratchpad import TEMPLATES, scratchpad_ok, template_of
    recs = [json.loads(l) for l in Path(traces_path).read_text(encoding='utf-8').splitlines() if l.strip()]
    out = {'templates': {}}
    for t in TEMPLATES:
        part = [r for r in recs if template_of(r['expression']) == t]
        if part:
            out['templates'][t] = {'accuracy': sum(r['correct'] for r in part) / len(part),
                                   'correct': sum(r['correct'] for r in part), 'n': len(part)}
    out['invalid_format'] = sum(r['prediction'] == -999999 for r in recs)
    out['scratchpad_fraction'] = sum(scratchpad_ok(r['completion']) for r in recs) / max(1, len(recs))
    out['mean_completion_tokens'] = sum(r['n_tokens'] for r in recs) / max(1, len(recs))
    out['max_completion_tokens'] = max((r['n_tokens'] for r in recs), default=0)
    return out


def evaluate_adapter(cfg, adapter, out_dir, title):
    """Full 300-question validation with the exact competition inference path + template metrics."""
    inf = cfg['inference']
    m = inference.run_validation(adapter, U.read_rows(U.ROOT / 'validation.csv'), out_dir, cfg['prompt'],
                                 inf['max_new_tokens'], inf['batch_size'], title=title)
    m.update(trace_metrics(Path(out_dir) / 'validation_traces.jsonl'))
    U.write_json(Path(out_dir) / 'validation_metrics.json', m)
    U.say('      by template: ' + ' | '.join(f'{t} {100 * v["accuracy"]:.0f}%' for t, v in m['templates'].items()) +
          f' | invalid FINAL {m["invalid_format"]} | scratchpad {100 * m["scratchpad_fraction"]:.0f}%')
    return m


def metric_row(name, m, **extra):
    a = m['accuracy']
    row = {'candidate': name, **extra, **{k: round(100 * a[k], 2) for k in ('overall', 'easy', 'medium', 'hard')}}
    for t, v in m.get('templates', {}).items():
        row[t] = round(100 * v['accuracy'], 2)
    row.update(invalid_format=m.get('invalid_format'), mean_completion_tokens=round(m.get('mean_completion_tokens', 0), 1))
    return row


TABLE_COLS = ['overall', 'easy', 'medium', 'hard', 'a+-b', 'a*b', 'a+-b*c', '(a-b)*c', 'a*b+-c',
              'invalid_format', 'mean_completion_tokens']


def print_table(rows, key='candidate', mark=None):
    U.say(f'\n{key:22s}' + ''.join(f'{c[:8]:>9s}' for c in TABLE_COLS))
    for r in rows:
        U.say(f'{str(r[key]):22s}' + ''.join(f'{r.get(c, ""):>9}' for c in TABLE_COLS) +
              ('   <- selected' if mark and r[key] == mark else ''))


def select_best(results, params=None):
    """results: {name: accuracy dict} in candidate order. Highest overall; ties -> hard, medium, earlier
    candidate, fewer parameters. Returns ONE name."""
    names = list(results)
    params = params or {}
    return max(names, key=lambda n: (results[n]['overall'], results[n]['hard'], results[n]['medium'],
                                     -names.index(n), -params.get(n, 0)))


# ===================================================================================== model helpers
def _max01():
    import max01  # shared, already-tested helpers (tokenizer, model load, real trainable count, collate)
    return max01


def cmd_check(cfg, args):
    est = validate_config(cfg, training=True)
    from scratchpad import scratchpad_target, template_of
    from screening import grpo_plan
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    s, g, sc, inf = cfg['sft'], cfg['grpo'], cfg['screening'], cfg['inference']
    targets = {}
    for r in rows:  # builds every train scratchpad and checks it against the official answer
        targets.setdefault(template_of(r['expression']), (r, scratchpad_target(r)))
    plan, rep = sft_epoch_plan(rows, s['epochs'], s['examples_per_epoch'], cfg['seed'])
    steps_ep = math.ceil(math.ceil(s['examples_per_epoch'] / s['per_device_batch_size']) / s['gradient_accumulation_steps'])
    U.rule()
    U.say(f'Final01 config check: {cfg["name"]}  (CPU only, no model is loaded)')
    U.rule()
    for name, spec in cfg['lora_candidates'].items():
        U.say(f'LoRA {name:10s}: ranks {spec["ranks"]} alphas {spec["alphas"]} dropout {spec["dropout"]}')
        U.say(f'                 -> {est[name]:,} trainable parameters (cap {U.PARAM_CAP:,}); PEFT kwargs {lora_kwargs(spec)}')
    U.say(f'Prompt: {cfg["prompt"]} (identical for SFT, screening, GRPO, validation and test)')
    U.say(f'Scratchpad targets: all {len(rows)} train rows rebuilt and checked against the official answers')
    for t, (r, txt) in targets.items():
        U.say(f'  [{t}] {r["expression"]} -> ' + txt.replace('\n', ' | '))
    U.say(f'SFT: {s["epochs"]} epochs x {s["examples_per_epoch"]} template-balanced examples, batch '
          f'{s["per_device_batch_size"]} x accum {s["gradient_accumulation_steps"]} -> {steps_ep} steps/epoch, '
          f'lr {s["learning_rate"]} {s["lr_scheduler"]} warmup {s["warmup_ratio"]}, max_length {s["max_length"]}')
    for ep in rep['epochs']:
        U.say(f'  epoch {ep["epoch"]}: {ep["templates"]} ({ep["unique_rows"]} unique rows)')
    U.say(f'Screening: {sc["rollouts"]} samples / train prompt, T={sc["temperature"]}, top_p={sc["top_p"]}, '
          f'max_new_tokens={sc["max_new_tokens"]}')
    U.say(f'GRPO: {g["steps"]} steps, G={g["num_generations"]}, {prompts_per_step(g)} prompts/step, batch '
          f'{g["per_device_train_batch_size"]} x accum {g["gradient_accumulation_steps"]} (OOM fallbacks '
          f'{g["microbatch_fallbacks"][1:]}), T={g["temperature"]}, top_p={g["top_p"]}, beta={g["beta"]}, '
          f'lr={g["learning_rate"]} {g["lr_scheduler_type"]} warmup={g["warmup_ratio"]}, loss={g["loss_type"]}, '
          f'max_completion_length={g["max_completion_length"]}, reward={g["reward"]}')
    fake = [{**r, 'category': 'MIXED' if i % 3 else 'PROCESS_PROGRESS'} for i, r in enumerate(rows[:300])]
    _, prep = grpo_plan(fake, g['stages'], prompts_per_step(g), cfg['seed'], g['max_repeats_per_stage'])
    for st in prep:
        U.say(f'  {st["name"]}: steps {st["first_step"]}-{st["last_step"]}, weights {st["weights"]} '
              f'(dry run on a fake pool: {st["counts"]})')
    U.say(f'  checkpoints: {g["checkpoint_steps"]}')
    U.say(f'Inference: greedy, 1 completion, max_new_tokens={inf["max_new_tokens"]}, '
          f'repetition_penalty={inf["repetition_penalty"]}, batch {inf["batch_size"]}')
    U.say('Config OK.')


def cmd_prepare(cfg, args):
    """Build every train scratchpad, check each against the official answer, measure token lengths, write
    scratchpad/target_examples.json and scratchpad/validation_report.json (train rows only)."""
    from scratchpad import TEMPLATES, canonical_steps, expected_items, scratchpad_target, template_of
    validate_config(cfg, training=True)
    out = phase_header(cfg, 'prepare deterministic scratchpad targets')
    U.write_json(out / 'config.json', {**cfg, '_meta': {'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                                                        'command': ' '.join(sys.argv)}})  # fresh run record
    sdir = out / 'scratchpad'
    sdir.mkdir(exist_ok=True)
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    tok = _max01().load_tokenizer()
    prompt_fn = PROMPTS[cfg['prompt']]
    ex = build_sft_examples(rows, tok, prompt_fn, cfg['sft']['max_length'])
    per_t = {}
    for r in rows:
        t = template_of(r['expression'])
        d = per_t.setdefault(t, {'rows': 0, 'steps': len(canonical_steps(r)), 'checked_items': 0,
                                 'max_target_tokens': 0, 'max_prompt_plus_target_tokens': 0, 'examples': []})
        d['rows'] += 1
        d['checked_items'] = sum(len(v) for v in expected_items(r))
        d['max_target_tokens'] = max(d['max_target_tokens'], ex[r['id']]['target_tokens'])
        d['max_prompt_plus_target_tokens'] = max(d['max_prompt_plus_target_tokens'], len(ex[r['id']]['input_ids']))
        if len(d['examples']) < 3:
            d['examples'].append({'id': r['id'], 'expression': r['expression'], 'answer': int(r['answer']),
                                  'target': scratchpad_target(r)})
    U.write_json(sdir / 'target_examples.json', {t: per_t[t]['examples'] for t in TEMPLATES if t in per_t})
    report = {'train_rows': len(rows), 'all_final_values_equal_official_answers': True,
              'non_train_rows_used': 0, 'templates': {t: {k: v for k, v in d.items() if k != 'examples'}
                                                      for t, d in per_t.items()},
              'max_target_tokens': max(x['target_tokens'] for x in ex.values()),
              'max_prompt_tokens': max(x['prompt_tokens'] for x in ex.values()),
              'limits': {'inference_max_new_tokens': cfg['inference']['max_new_tokens'],
                         'sft_max_length': cfg['sft']['max_length'],
                         'grpo_max_prompt_length': cfg['grpo']['max_prompt_length']}}
    if report['max_prompt_tokens'] > cfg['grpo']['max_prompt_length']:
        raise SystemExit('ERROR: Final01 prompt longer than grpo.max_prompt_length')
    U.write_json(sdir / 'validation_report.json', report)
    for t, d in per_t.items():
        U.say(f'  {t:9s} {d["rows"]:4d} rows | {d["steps"]} steps | target <= {d["max_target_tokens"]} tokens | '
              f'e.g. {d["examples"][0]["expression"]} -> ' + d['examples'][0]['target'].replace('\n', ' | '))
    U.say(f'All {len(rows)} train scratchpads end in the official answer. Longest target '
          f'{report["max_target_tokens"]} tokens (limit 128); longest prompt {report["max_prompt_tokens"]} tokens.')


def cmd_sft(cfg, args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_scheduler, set_seed
    from tqdm import tqdm
    est = validate_config(cfg, training=True)
    name = args.candidate
    if name not in cfg['lora_candidates']:
        raise SystemExit(f'ERROR: unknown candidate {name}; choose from {list(cfg["lora_candidates"])}')
    spec, s = cfg['lora_candidates'][name], cfg['sft']
    out = phase_header(cfg, f'SFT candidate {name}')
    cdir = out / 'sft_candidates' / name
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    update_meta(cfg, f'sft_{name}', status='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
    M = _max01()
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    stage = U.Stage(4)
    set_seed(cfg['seed'])
    bf16, dtype = U.pick_dtype()
    with stage('Loading tokenizer + model...'):
        tok = M.load_tokenizer()
        model = M.load_base_model(dtype)
    with stage(f'Creating LoRA candidate {name}...'):
        kw = lora_kwargs(spec)
        U.say(f'      {kw}')
        model = get_peft_model(model, LoraConfig(**kw))
        M.fp32_trainable(model)
        n_train, n_total = M.check_trainable(model, est[name])
        if n_train != spec['expected_parameters']:
            raise SystemExit(f'ERROR: real trainable count {n_train:,} != expected {spec["expected_parameters"]:,}')
    with stage('Building scratchpad SFT examples (train.csv only, template-balanced epochs)...'):
        examples = build_sft_examples(rows, tok, PROMPTS[cfg['prompt']], s['max_length'])
        plan, plan_rep = sft_epoch_plan(rows, s['epochs'], s['examples_per_epoch'], cfg['seed'])
        U.write_json(cdir / 'sft_plan.json', plan_rep)
        tl = [x['target_tokens'] for x in examples.values()]
        al = [len(x['input_ids']) for x in examples.values()]
        U.say(f'      {len(examples)} train rows; target tokens max {max(tl)} (limit 128); prompt+target max {max(al)}'
              f' (max_length {s["max_length"]}); {plan_rep["train_rows_used"]} distinct rows used over '
              f'{s["epochs"]} epochs')
        for ep in plan_rep['epochs']:
            U.say(f'      epoch {ep["epoch"]}: {ep["templates"]}')
    stage('SFT training (validation after every epoch)...')
    bs, ga, epochs = s['per_device_batch_size'], s['gradient_accumulation_steps'], s['epochs']
    steps_ep = math.ceil(math.ceil(s['examples_per_epoch'] / bs) / ga)
    total = epochs * steps_ep
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s['learning_rate'], weight_decay=s['weight_decay'])
    sched = get_scheduler(s['lr_scheduler'], opt, num_warmup_steps=round(s['warmup_ratio'] * total),
                          num_training_steps=total)
    use_scaler = dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    U.say(f'      {epochs} epochs x {steps_ep} steps = {total} optimizer steps | batch {bs} x accum {ga} | '
          f'{"fp16 autocast + GradScaler" if use_scaler else "bf16 autocast"} | clip {s["max_grad_norm"]}')
    history, results, step, t0 = [], {}, 0, time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    bar = tqdm(total=total, desc=f'SFT {name}', unit='step', mininterval=2.0)
    for epoch in range(1, epochs + 1):
        model.train()
        model.config.use_cache = False
        ex = [examples[r['id']] for r in plan[epoch - 1]]
        micro = [ex[i:i + bs] for i in range(0, len(ex), bs)]
        losses = []
        for mi, batch in enumerate(micro):
            group = min(ga, len(micro) - (mi // ga) * ga)
            ids, mask, labels = (t.to(DEVICE) for t in M.collate(batch, tok.pad_token_id))
            with torch.autocast(DEVICE, dtype=dtype):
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
                    tqdm.write(f'[SFT {name}] epoch {epoch}/{epochs} | step {step}/{total} | loss {rec["loss"]:.4f} | '
                               f'lr {rec["learning_rate"]:.2e} | grad_norm {gnorm:.3f} | elapsed {U.fmt_time(el)} | '
                               f'ETA (training only) {U.fmt_time(el / step * (total - step))} | {U.gpu_line()}')
        adir = cdir / f'epoch_{epoch}' / 'adapter'
        model.save_pretrained(str(adir))
        inference.write_inference_config(adir, cfg['prompt'], cfg['inference']['max_new_tokens'],
                                         cfg['inference']['repetition_penalty'])
        tqdm.write(f'\n>>> Epoch {epoch}/{epochs} done: adapter saved to {adir}; full validation (300 questions)...')
        model.eval()
        m = evaluate_adapter(cfg, adir, adir.parent, f'Validation: {name} epoch {epoch}')
        results[f'{name}_epoch{epoch}'] = metric_row(f'{name}_epoch{epoch}', m, architecture=name, epoch=epoch,
                                                     parameters=n_train)
    bar.close()
    seconds = time.monotonic() - t0
    rows_out = list(results.values())
    U.write_csv(cdir / 'epoch_validation.csv', rows_out, list(rows_out[0]))
    stats = {'candidate': name, 'lora': lora_kwargs(spec), 'trainable_parameters': n_train, 'total_parameters': n_total,
             'steps': total, 'seconds': seconds, 'first_loss': history[0]['loss'], 'final_loss': history[-1]['loss'],
             'peak_allocated_gib': U.gpu_stats().get('peak_allocated_gib'), 'gpu': U.gpu_stats().get('gpu'),
             'dtype': 'bfloat16' if bf16 else 'float16', 'library_versions': U.library_versions()}
    U.write_json(cdir / 'stats.json', stats)
    U.write_json(cdir / 'history.json', history)
    M.plot_sft_loss(history, cdir / 'sft_loss.png')
    update_meta(cfg, f'sft_{name}', status='completed', seconds=seconds, trainable_parameters=n_train)
    print_table(rows_out)
    U.say(f'\nSFT {name} done in {U.fmt_time(seconds)} (including validation).')


def cmd_sft_select(cfg, args):
    validate_config(cfg)
    out = phase_header(cfg, 'SFT selection')
    rows, params = [], {}
    for name in cfg['lora_candidates']:
        f = out / 'sft_candidates' / name / 'epoch_validation.csv'
        if not f.exists():
            raise SystemExit(f'ERROR: {f} missing; run "final01.py sft --candidate {name}" first.')
        for r in U.read_rows(f):
            r = {k: (int(v) if k in ('parameters', 'epoch') else float(v) if k in TABLE_COLS else v)
                 for k, v in r.items()}
            rows.append(r)
            params[r['candidate']] = r['parameters']
    # candidate order: epoch-major so that "earlier epoch" wins ties before "fewer parameters"
    rows.sort(key=lambda r: (r['epoch'], r['parameters']))
    results = {r['candidate']: {k: r[k] for k in ('overall', 'easy', 'medium', 'hard')} for r in rows}
    best = select_best(results, params)
    for r in rows:
        r['selected'] = r['candidate'] == best
    U.write_csv(out / 'sft_selection.csv', rows, ['candidate', 'architecture', 'epoch', 'parameters'] + TABLE_COLS + ['selected'])
    b = next(r for r in rows if r['candidate'] == best)
    src = out / 'sft_candidates' / b['architecture'] / f'epoch_{int(b["epoch"])}'
    dst = out / 'sft_best'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / 'adapter', dst / 'adapter')
    for f in ('validation_metrics.json', 'validation_predictions.csv', 'validation_traces.jsonl'):
        shutil.copy2(src / f, dst / f)
    U.write_json(dst / 'selection.json', {'selected': best, 'architecture': b['architecture'], 'epoch': int(b['epoch']),
                                          'trainable_parameters': int(b['parameters']), 'source': str(src),
                                          'rule': 'overall, then hard, then medium, then earlier epoch, then fewer parameters'})
    print_table(rows, mark=best)
    U.say(f'\nBest SFT: {best} ({int(b["parameters"]):,} parameters) -> {dst / "adapter"}')
    update_meta(cfg, 'sft_select', status='completed', selected=best)


def cmd_screen(cfg, args):
    import torch
    from screening import print_summary, run_screening, summarize
    validate_config(cfg, training=True)
    out = phase_header(cfg, 'offline screening of train prompts')
    adapter = out / 'sft_best' / 'adapter'
    if not (adapter / 'adapter_config.json').exists():
        raise SystemExit('ERROR: sft_best/adapter missing; run sft-select first.')
    sdir = out / 'screening'
    sdir.mkdir(exist_ok=True)
    sc = cfg['screening']
    rows = U.load_train_rows(U.ROOT / 'train.csv')
    model, tok, _ = inference.load_model(adapter)
    t0 = time.monotonic()
    recs, samples = run_screening(model, tok, rows, PROMPTS[cfg['prompt']], k=sc['rollouts'],
                                  temperature=sc['temperature'], top_p=sc['top_p'], max_new_tokens=sc['max_new_tokens'],
                                  prompts_per_batch=sc['prompts_per_batch'], seed=cfg['seed'], device=DEVICE)
    seconds = time.monotonic() - t0
    del model
    torch.cuda.empty_cache()
    cols = ['id', 'expression', 'template', 'difficulty', 'answer', 'k', 'n_correct', 'success_rate', 'category',
            'reward_mean', 'reward_std', 'reward_values', 'step_fraction_mean', 'step_fraction_max', 'invalid_format',
            'mean_completion_tokens']
    U.write_csv(sdir / 'screening.csv', recs, cols)
    U.write_jsonl(sdir / 'screening_samples.jsonl', samples)
    summary = {**summarize(recs), 'seconds': seconds, 'adapter': str(adapter), 'settings': sc}
    U.write_json(sdir / 'summary.json', summary)
    plot_histogram(summary, sdir / 'success_rate_histogram.png')
    print_summary(summary)
    U.say(f'Screening done in {U.fmt_time(seconds)} -> {sdir / "screening.csv"}')
    update_meta(cfg, 'screen', status='completed', classes=summary['classes'], seconds=seconds)


def plot_histogram(summary, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    h = summary['success_rate_histogram']
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(list(h), list(h.values()))
    ax.set_xlabel('Exact-correct samples out of K (best SFT, T=1.0)')
    ax.set_ylabel('Train questions')
    ax.set_title('Screening success-rate histogram')
    ax.grid(alpha=.3, axis='y')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_screening(cfg):
    f = exp_dir(cfg) / 'screening' / 'screening.csv'
    if not f.exists():
        raise SystemExit('ERROR: screening/screening.csv missing; run the screen phase first.')
    recs = U.read_rows(f)
    for r in recs:
        if not r['id'].startswith('train_'):
            raise SystemExit('ERROR: screening.csv contains a non-train row.')
    return recs


def cmd_grpo(cfg, args):
    """Driver: run grpo-run in a fresh process; on CUDA OOM retry with a smaller micro-batch (same G=16 and
    the same completions per optimizer step: only per_device x accumulation changes)."""
    validate_config(cfg, training=True)
    fb = cfg['grpo']['microbatch_fallbacks']
    for i, (bs, ga) in enumerate(fb):
        U.say(f'\n=== GRPO attempt {i + 1}/{len(fb)}: per_device_train_batch_size={bs}, gradient_accumulation_steps={ga}'
              f' (G={cfg["grpo"]["num_generations"]}, {bs * ga} completions per step) ===')
        r = subprocess.run([sys.executable, '-u', __file__, 'grpo-run', '--micro', str(i), '--config', str(args.config)])
        if r.returncode == 0:
            return
        if r.returncode != OOM_EXIT:
            raise SystemExit(f'ERROR: GRPO failed (exit code {r.returncode}).')
        U.say(f'CUDA out of memory with micro-batch {bs}; retrying from the SFT adapter with a smaller micro-batch.')
    raise SystemExit('ERROR: GRPO ran out of memory with every micro-batch fallback.')


def eval_mode_generate(gen_model):
    """Make gen_model.generate() run in eval mode (KV cache allowed), restoring the previous mode afterwards."""
    original = gen_model.generate

    def generate_with_kv_cache(*args, **kwargs):
        was = gen_model.training
        gen_model.eval()
        try:
            return original(*args, **kwargs)
        finally:
            gen_model.train(was)
    gen_model.generate = generate_with_kv_cache
    return gen_model


def cmd_grpo_run(cfg, args):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainerCallback, set_seed
    from transformers.trainer_callback import ProgressCallback
    from trl import GRPOConfig, GRPOTrainer
    import experiment
    from screening import grpo_plan
    from variants import REWARDS
    validate_config(cfg, training=True)
    out = phase_header(cfg, 'GRPO from the best SFT adapter')
    g, M = cfg['grpo'], _max01()
    bs, ga = g['microbatch_fallbacks'][args.micro]
    sft_adapter = out / 'sft_best' / 'adapter'
    if not (sft_adapter / 'adapter_config.json').exists():
        raise SystemExit('ERROR: sft_best/adapter missing.')
    gdir = out / 'grpo'
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True)
    update_meta(cfg, 'grpo', status='running', micro_batch=[bs, ga], started=time.strftime('%Y-%m-%d %H:%M:%S'))
    recs = load_screening(cfg)
    pps = prompts_per_step(g, (bs, ga))
    try:
        ordered, report = grpo_plan(recs, g['stages'], pps, cfg['seed'], g['max_repeats_per_stage'])
    except ValueError as err:  # SFT already solves every train prompt 8/8: no GRPO signal at all
        U.write_json(gdir / 'skipped.json', {'reason': str(err)})
        U.say(f'GRPO skipped: {err}. Selection will use the SFT adapter.')
        update_meta(cfg, 'grpo', status='skipped', reason=str(err))
        return
    U.write_json(gdir / 'sampling_plan.json', {'stages': report, 'prompt_ids': [r['id'] for r in ordered]})
    stage_of = M.stage_of_fn(report)
    stage = U.Stage(4)
    set_seed(cfg['seed'])
    bf16, dtype = U.pick_dtype()
    with stage('Loading model + best SFT adapter (trainable; GRPO continues the same adapter)...'):
        tok = M.load_tokenizer()
        model = M.load_base_model(dtype)
        model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=True)
        M.fp32_trainable(model)
        n_train, n_total = M.check_trainable(model)
        # Sampling distribution = exactly the configured one (no Qwen generation_config defaults leaking in).
        model.generation_config.update(temperature=g['temperature'], top_p=g['top_p'], top_k=None,
                                       repetition_penalty=1.0)
    with stage('Building the GRPO prompt sequence (MIXED / PROCESS_PROGRESS train rows only)...'):
        prompt_fn = PROMPTS[cfg['prompt']]
        ds = Dataset.from_list([{'prompt': prompt_fn(r['expression']), 'answer': int(r['answer']),
                                 'expression': r['expression'], 'row_id': r['id']} for r in ordered])
        p_max = max(len(tok.apply_chat_template(prompt_fn(r['expression']), tokenize=True, add_generation_prompt=True))
                    for r in ordered)
        if p_max > g['max_prompt_length']:
            raise SystemExit(f'ERROR: prompt of {p_max} tokens > max_prompt_length {g["max_prompt_length"]}')
        for st in report:
            U.say(f'      {st["name"]}: steps {st["first_step"]}-{st["last_step"]} | requested {st["requested"]} | '
                  f'used {st["counts"]} | {st["unique_rows"]} unique rows | templates {st["templates"]}')
            for f in st['fills']:
                U.say(f'      NOTE: {f}')
        U.say(f'      {pps} prompts x G={g["num_generations"]} = {bs * ga} completions / step (micro {bs} x accum {ga}); '
              f'longest prompt {p_max} tokens')

    save_at = {s: gdir / 'checkpoints' / f'step_{s}' / 'adapter' for s in g['checkpoint_steps']}

    class SaveAdapters(TrainerCallback):
        def on_step_end(self, args_, state, control, model=None, **kw):
            path = save_at.get(state.global_step)
            if path:
                getattr(model, 'module', model).save_pretrained(str(path))
                inference.write_inference_config(path, cfg['prompt'], cfg['inference']['max_new_tokens'],
                                                 cfg['inference']['repetition_penalty'])
                print(f'\n>>> Saved GRPO checkpoint at step {state.global_step}: {path}', flush=True)

    class Final01GRPOTrainer(GRPOTrainer):
        """Standard TRL GRPOTrainer (loss, advantages, logging untouched). Only change: model.generate() runs with
        the modules in eval mode. In train mode + gradient checkpointing, Qwen2 silently sets use_cache=False, so
        every sampled token would recompute the whole sequence. Dropout is 0, so the sampled distribution is
        identical; TRL's train/eval metric bucket (decided from self.model.training) is not affected because only
        the generate call itself is wrapped."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            eval_mode_generate(self.accelerator.unwrap_model(self.model))

    with stage('Initializing GRPOTrainer...'):
        gkw = dict(output_dir=str(gdir / 'trainer'), max_steps=g['steps'], per_device_train_batch_size=bs,
                   gradient_accumulation_steps=ga, num_generations=g['num_generations'],
                   max_prompt_length=g['max_prompt_length'], max_completion_length=g['max_completion_length'],
                   learning_rate=g['learning_rate'], lr_scheduler_type=g['lr_scheduler_type'],
                   warmup_ratio=g['warmup_ratio'], temperature=g['temperature'], top_p=g['top_p'], top_k=None,
                   repetition_penalty=1.0, beta=g['beta'], loss_type=g['loss_type'],
                   num_iterations=g['num_iterations'], **M.precision_flags(bf16),
                   gradient_checkpointing=g['gradient_checkpointing'],
                   gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False,
                   logging_steps=g['logging_steps'], save_strategy='no', report_to='none',
                   remove_unused_columns=False, seed=cfg['seed'], shuffle_dataset=False, max_grad_norm=1.0)
        update_meta(cfg, 'grpo', grpo_config_kwargs=gkw)
        trainer_cls = Final01GRPOTrainer if g['kv_cache_sampling'] else GRPOTrainer
        trainer = trainer_cls(model=model, args=GRPOConfig(**gkw), processing_class=tok,
                              reward_funcs=REWARDS[g['reward']], train_dataset=ds,
                              callbacks=[experiment.make_progress_callback(g['steps'], out / 'grpo' / 'history_live.jsonl',
                                                                           stage_of), SaveAdapters()])
        if any(isinstance(cb, ProgressCallback) for cb in trainer.callback_handler.callbacks):
            class QuietProgressCallback(ProgressCallback):
                def on_log(self, *a, **k):
                    pass
            trainer.remove_callback(ProgressCallback)
            trainer.add_callback(QuietProgressCallback)
        if trainer.args.generation_batch_size != bs * ga or trainer.args.generation_batch_size % g['num_generations']:
            raise SystemExit(f'ERROR: unexpected TRL generation batch {trainer.args.generation_batch_size}')
        if sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) != n_train:
            raise SystemExit('ERROR: trainable parameter count changed after trainer setup.')
        gc_ = trainer.generation_config
        U.say(f'      TRL sampling: do_sample={gc_.do_sample} T={gc_.temperature} top_p={gc_.top_p} top_k={gc_.top_k} '
              f'repetition_penalty={gc_.repetition_penalty} max_new_tokens={gc_.max_new_tokens} | KL reference: '
              f'{"none (beta = 0)" if g["beta"] == 0 else "base model (adapter disabled)"} | KV-cache sampling: '
              f'{g["kv_cache_sampling"]}')

    stage(f'GRPO training ({g["steps"]} optimizer steps)...')
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError:
        U.say('CUDA out of memory during GRPO.')
        raise SystemExit(OOM_EXIT)
    seconds = time.monotonic() - t0
    shutil.rmtree(gdir / 'trainer', ignore_errors=True)
    history = [dict(h, stage=stage_of(h['step'])) if 'step' in h else h for h in trainer.state.log_history]
    U.write_json(gdir / 'history.json', history)
    per_stage = {st['name']: {**U.history_summary([h for h in history if h.get('stage') == st['name']]),
                              'counts': st['counts']} for st in report}
    stats = {'phase': 'grpo', 'trainable_parameters': n_train, 'total_parameters': n_total, 'seconds': seconds,
             'steps': g['steps'], 'steps_completed': trainer.state.global_step, 'micro_batch': [bs, ga],
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30,
             'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2 ** 30, 'gpu': torch.cuda.get_device_name(),
             'dtype': 'bfloat16' if bf16 else 'float16', **U.history_summary(history), 'per_stage': per_stage,
             'library_versions': U.library_versions()}
    U.write_json(gdir / 'stats.json', stats)
    plots = U.plot_history(history, gdir, f'{cfg["name"]} GRPO', markers=[(st['last_step'], st['name']) for st in report[:-1]])
    update_meta(cfg, 'grpo', status='completed', seconds=seconds)
    U.rule()
    U.say(f'GRPO done: {trainer.state.global_step}/{g["steps"]} steps in {U.fmt_time(seconds)} | peak GPU '
          f'{stats["peak_allocated_gib"]:.2f} GiB')
    U.say(f'  mean reward {stats.get("mean_reward", float("nan")):.4f} | mean frac_reward_zero_std '
          f'{stats.get("mean_frac_reward_zero_std", float("nan")):.3f} (Exp01 0.623, Max01 0.382) | mean final-correct '
          f'{stats.get("mean_rewards_alg_final_correct_mean", float("nan")):.3f}')
    for p in plots:
        U.say(f'  Plot: {p}')


def candidates(cfg):
    out = exp_dir(cfg)
    names = {'sft_best': out / 'sft_best'}
    for s in cfg['grpo']['checkpoint_steps']:
        names[f'grpo_step_{s}'] = out / 'grpo' / 'checkpoints' / f'step_{s}'
    return names


def cmd_select(cfg, args):
    validate_config(cfg)
    out = phase_header(cfg, 'checkpoint selection on validation')
    rows, results = [], {}
    cands = candidates(cfg)
    for i, (name, d) in enumerate(cands.items(), 1):
        if not (d / 'adapter' / 'adapter_config.json').exists():
            U.say(f'Candidate {name}: not found ({d}); skipped.')
            continue
        U.say(f'\nCandidate {i}/{len(cands)}: {name}')
        m = U.read_json(d / 'validation_metrics.json') if name == 'sft_best' else None
        if not m or 'templates' not in m:
            m = evaluate_adapter(cfg, d / 'adapter', d, f'Validation: {name}')
        else:
            U.say('      (validation already computed during SFT selection; reused)')
        results[name] = {k: m['accuracy'][k] for k in ('overall', 'easy', 'medium', 'hard')}
        rows.append(metric_row(name, m))
    best = select_best(results)
    for r in rows:
        r['selected'] = r['candidate'] == best
    U.write_csv(out / 'checkpoint_validation.csv', rows, ['candidate'] + TABLE_COLS + ['selected'])
    fin = out / 'final' / 'adapter'
    if fin.exists():
        shutil.rmtree(fin)
    shutil.copytree(cands[best] / 'adapter', fin)
    U.write_json(out / 'best_checkpoint.json', {
        'selected': best, 'source_adapter': str(cands[best] / 'adapter'), 'final_adapter': str(fin),
        'validation_accuracy': results[best], 'candidates': results,
        'rule': 'highest overall; ties -> hard, then medium, then the earlier candidate', 'single_adapter': True})
    print_table(rows, mark=best)
    U.say(f'\nSelected ONE adapter: {best} -> {fin}')
    update_meta(cfg, 'select', status='completed', selected=best)


def cmd_final(cfg, args):
    validate_config(cfg)
    out = phase_header(cfg, 'final validation + test inference')
    fdir, adapter = out / 'final', out / 'final' / 'adapter'
    if not (adapter / 'adapter_config.json').exists():
        raise SystemExit('ERROR: final/adapter missing; run select first.')
    inf = cfg['inference']
    stage = U.Stage(2)
    stage('Final validation (300 questions, one greedy completion each)...')
    m = evaluate_adapter(cfg, adapter, fdir, 'Final Validation Results')
    stage('Test inference (600 questions, one greedy completion each; no labels exist or are read)...')
    rep = inference.run_test(adapter, U.read_rows(U.ROOT / 'test.csv'), fdir, cfg['prompt'], inf['max_new_tokens'],
                             inf['batch_size'])
    shutil.copy2(fdir / 'submission.csv', out / 'submission.csv')
    best = U.read_json(out / 'best_checkpoint.json', {})
    sel = U.read_json(out / 'sft_best' / 'selection.json', {})
    grpo = U.read_json(out / 'grpo' / 'stats.json', {})
    sft_secs = sum((U.read_json(out / 'sft_candidates' / n / 'stats.json', {}) or {}).get('seconds') or 0
                   for n in cfg['lora_candidates'])
    U.write_json(out / 'stats.json', {
        'selected_checkpoint': best.get('selected'), 'sft_best': sel.get('selected'),
        'architecture': sel.get('architecture'), 'trainable_parameters': sel.get('trainable_parameters'),
        'final_validation_accuracy': m['accuracy'], 'final_validation_templates': m['templates'],
        'sft_best_validation_accuracy': (U.read_json(out / 'sft_best' / 'validation_metrics.json', {}) or {}).get('accuracy'),
        'submission_rows': rep['rows'], 'invalid_format_test_predictions': rep['invalid_format_predictions'],
        'sft_seconds_incl_validation': sft_secs, 'grpo_seconds': grpo.get('seconds'), 'gpu': grpo.get('gpu'),
        'peak_allocated_gib': grpo.get('peak_allocated_gib'),
        **{k: v for k, v in grpo.items() if k.startswith(('mean_', 'last_'))}})
    update_meta(cfg, 'final', status='completed')
    U.say(f'\nSubmission: {fdir / "submission.csv"}')


def cmd_report(cfg, args):
    out = exp_dir(cfg)
    U.rule('=', 72)
    U.say(f'Final01 report: {out}')
    U.rule('=', 72)
    summ = {'reference_validation_accuracy': REFERENCE_ACCURACY}
    tables = []
    U.say('\nLoRA candidates:')
    summ['lora_candidates'] = {}
    for name, spec in cfg['lora_candidates'].items():
        st = U.read_json(out / 'sft_candidates' / name / 'stats.json', {}) or {}
        summ['lora_candidates'][name] = {'ranks': spec['ranks'], 'alphas': spec['alphas'],
                                         'trainable_parameters': st.get('trainable_parameters', spec['expected_parameters']),
                                         'sft_seconds_incl_validation': st.get('seconds')}
        U.say(f'  {name:10s} {summ["lora_candidates"][name]["trainable_parameters"]:,} params | ranks {spec["ranks"]}')
    for f, section in (('sft_selection.csv', 'sft_epochs'), ('checkpoint_validation.csv', 'checkpoints')):
        if (out / f).exists():
            rows = U.read_rows(out / f)
            summ[section] = rows
            tables += [{'table': section, **r} for r in rows]
            U.say(f'\n{section}:')
            print_table([{**r, 'candidate': r['candidate']} for r in rows],
                        mark=next((r['candidate'] for r in rows if r.get('selected') == 'True'), None))
    sc = U.read_json(out / 'screening' / 'summary.json')
    if sc:
        summ['screening'] = sc
        U.say(f'\nScreening classes: {sc["classes"]}\nSuccess-rate histogram: {sc["success_rate_histogram"]}')
    grpo = U.read_json(out / 'grpo' / 'stats.json')
    if grpo:
        keep = ('seconds', 'micro_batch', 'peak_allocated_gib', 'gpu', 'mean_reward', 'mean_reward_std',
                'mean_frac_reward_zero_std', 'mean_completions_mean_length', 'mean_loss', 'mean_kl',
                'mean_rewards_alg_final_correct_mean', 'mean_rewards_alg_process_mean', 'per_stage')
        summ['grpo'] = {k: grpo.get(k) for k in keep}
        U.say(f'\nGRPO: {U.fmt_time(grpo["seconds"])} on {grpo.get("gpu")} | mean reward {grpo.get("mean_reward", 0):.3f} | '
              f'frac_reward_zero_std {grpo.get("mean_frac_reward_zero_std", 0):.3f} | final-correct '
              f'{grpo.get("mean_rewards_alg_final_correct_mean", 0):.3f} | process {grpo.get("mean_rewards_alg_process_mean", 0):.3f}')
    fin = U.read_json(out / 'final' / 'validation_metrics.json')
    if fin:
        summ['final_validation'] = {'accuracy': fin['accuracy'], 'templates': fin.get('templates'),
                                    'invalid_format': fin.get('invalid_format'),
                                    'mean_completion_tokens': fin.get('mean_completion_tokens')}
        tr = [json.loads(l) for l in (out / 'final' / 'validation_traces.jsonl').read_text(encoding='utf-8').splitlines() if l]
        from scratchpad import TEMPLATES, template_of
        ex = {}
        for t in TEMPLATES:
            ok = [r for r in tr if template_of(r['expression']) == t and r['correct']][:2]
            bad = [r for r in tr if template_of(r['expression']) == t and not r['correct']][:2]
            ex[t] = {'successes': [{k: r[k] for k in ('expression', 'label', 'completion')} for r in ok],
                     'failures': [{k: r[k] for k in ('expression', 'label', 'completion')} for r in bad]}
        summ['representative_examples'] = ex
        U.say('\nValidation accuracy (%)              Overall    Easy  Medium    Hard')
        for name, (o, e, md, h) in REFERENCE_ACCURACY.items():
            U.say(f'{name + " (reported)":36s} {o:8.2f} {e:7.2f} {md:7.2f} {h:7.2f}')
        a = fin['accuracy']
        U.say(f'{"Final01 (selected adapter)":36s} {100 * a["overall"]:8.2f} {100 * a["easy"]:7.2f} '
              f'{100 * a["medium"]:7.2f} {100 * a["hard"]:7.2f}')
    summ['stats'] = U.read_json(out / 'stats.json')
    U.write_json(out / 'report_summary.json', summ)
    if tables:
        cols = ['table', 'candidate', 'architecture', 'epoch', 'parameters'] + TABLE_COLS + ['selected']
        U.write_csv(out / 'report_tables.csv', tables, cols)
    U.say(f'\nWrote {out / "report_summary.json"} and {out / "report_tables.csv"}')


def cmd_all(cfg, args):
    phases = [['prepare']] + [['sft', '--candidate', c] for c in cfg['lora_candidates']] + \
             [['sft-select'], ['screen'], ['grpo'], ['select'], ['final'], ['report']]
    for ph in phases:
        r = subprocess.run([sys.executable, '-u', __file__, ph[0], '--config', str(args.config), *ph[1:]])
        if r.returncode:
            raise SystemExit(f'ERROR: phase {" ".join(ph)} failed (exit code {r.returncode}).')


COMMANDS = {'check': cmd_check, 'prepare': cmd_prepare, 'sft': cmd_sft, 'sft-select': cmd_sft_select, 'screen': cmd_screen,
            'grpo': cmd_grpo, 'grpo-run': cmd_grpo_run, 'select': cmd_select, 'final': cmd_final,
            'report': cmd_report, 'all': cmd_all}


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=list(COMMANDS))
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--candidate', help='sft: LoRA candidate name (qvo or all_linear)')
    p.add_argument('--micro', type=int, default=0, help='grpo-run: index into grpo.microbatch_fallbacks')
    a = p.parse_args(argv)
    COMMANDS[a.command](load_config(a.config), a)


if __name__ == '__main__':
    main()

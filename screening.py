"""Final01 offline dynamic screening + GRPO prompt plan (TRAINING ONLY, train.csv rows only).

After the best SFT adapter is chosen, every train prompt is sampled K=8 times (temperature 1.0, top_p 1.0,
no top-k, no repetition penalty, fixed Final01 prompt) and scored with the algorithmic_v1 training reward
against the official train answer. Each question is then put into one class:

  MASTERED          8/8 exact            -> excluded (GRPO advantage would be ~0: no learning signal)
  MIXED             1..7/8 exact         -> highest GRPO priority
  PROCESS_PROGRESS  0/8 exact, but some completion reproduces >= 1 canonical intermediate integer
                    and the composite reward varies inside the group -> second priority
  DEAD              0/8 exact and (no correct intermediate integer or zero reward variance) -> excluded

Idea adapted from DrEternity/gsm8k-post-training (drop prompts the SFT model already solves 8/8) and from the
GRPO zero-variance argument in project2.pdf; implementation is our own (see REFERENCES.md).
Never imported by inference.py; refuses any row whose id is not train_*.
"""
import math
import random
import statistics
import sys
import time

import exp_utils as U
from scratchpad import (TEMPLATES, algorithmic_components, check_train_row, process_fraction, template_of)

CLASSES = ('MASTERED', 'MIXED', 'PROCESS_PROGRESS', 'DEAD')
GRPO_POOLS = ('MIXED', 'PROCESS_PROGRESS')


def classify(n_correct, n, any_step_correct, reward_std):
    if n_correct == n:
        return 'MASTERED'
    if n_correct > 0:
        return 'MIXED'
    if any_step_correct and reward_std > 0:
        return 'PROCESS_PROGRESS'
    return 'DEAD'


def score_group(row, texts, n_tokens):
    """Per-question screening record from K sampled completions (train labels only)."""
    check_train_row(row)
    comps = [algorithmic_components(t, row) for t in texts]
    totals = [sum(c) for c in comps]
    proc = [process_fraction(t, row) for t in texts]
    n_correct = sum(c[0] > 0 for c in comps)
    std = statistics.pstdev(totals) if len(totals) > 1 else 0.0
    rec = {'id': row['id'], 'expression': row['expression'], 'template': template_of(row['expression']),
           'difficulty': row['difficulty'], 'answer': int(row['answer']), 'k': len(texts),
           'n_correct': n_correct, 'success_rate': n_correct / len(texts),
           'reward_mean': sum(totals) / len(totals), 'reward_std': std,
           'reward_values': ' '.join(f'{v:.3f}' for v in totals),
           'step_fraction_mean': sum(proc) / len(proc), 'step_fraction_max': max(proc),
           'invalid_format': sum(c[1] == 0 for c in comps),
           'mean_completion_tokens': sum(n_tokens) / len(n_tokens)}
    rec['category'] = classify(n_correct, len(texts), max(proc) > 0, std)
    return rec


def run_screening(model, tok, rows, prompt_fn, k=8, temperature=1.0, top_p=1.0, max_new_tokens=128,
                  prompts_per_batch=16, seed=42, device='cuda'):
    """Sample K completions per TRAIN prompt and score them. Returns (records, samples)."""
    import torch
    from tqdm import tqdm
    for r in rows:
        check_train_row(r)
    order = sorted(rows, key=lambda r: (TEMPLATES.index(template_of(r['expression']))
                                        if template_of(r['expression']) in TEMPLATES else 99, r['id']))
    torch.manual_seed(seed)
    gen_kwargs = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, repetition_penalty=1.0,
                      num_return_sequences=k, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                      use_cache=True)
    records, samples, t0, next_mark = [], [], time.monotonic(), 0.1
    plain = not sys.stderr.isatty()
    U.say(f'Screening: {len(order)} train prompts x {k} samples (T={temperature}, top_p={top_p}, no top-k, '
          f'repetition_penalty=1.0, max_new_tokens={max_new_tokens}, {prompts_per_batch} prompts per batch)')
    model.eval()
    with tqdm(total=len(order), desc='Screening', unit='q', mininterval=2.0) as bar:
        for i in range(0, len(order), prompts_per_batch):
            batch = order[i:i + prompts_per_batch]
            texts_in = [tok.apply_chat_template(prompt_fn(r['expression']), tokenize=False,
                                                add_generation_prompt=True) for r in batch]
            inputs = tok(texts_in, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
            with torch.inference_mode():
                ids = model.generate(**inputs, **gen_kwargs)
            gen = ids[:, inputs['input_ids'].shape[1]:]
            outs = tok.batch_decode(gen, skip_special_tokens=True)
            lens = [int((g != tok.pad_token_id).sum()) for g in gen]
            for j, r in enumerate(batch):
                texts, n_tok = outs[j * k:(j + 1) * k], lens[j * k:(j + 1) * k]
                rec = score_group(r, texts, n_tok)
                records.append(rec)
                samples.append({'id': r['id'], 'category': rec['category'], 'completions': texts})
            bar.update(len(batch))
            done = len(records)
            if plain and done >= next_mark * len(order) - 1e-9:
                el = time.monotonic() - t0
                U.say(f'Screening: {done} / {len(order)} | elapsed {U.fmt_time(el)} | '
                      f'ETA {U.fmt_time(el / done * (len(order) - done))} | {U.gpu_line()}')
                next_mark += 0.1
    by_id = {r['id']: r for r in records}
    return [by_id[r['id']] for r in rows], samples


def summarize(records):
    out = {'questions': len(records), 'classes': {c: 0 for c in CLASSES}, 'by_template': {},
           'success_rate_histogram': {str(i): 0 for i in range(records[0]['k'] + 1)} if records else {}}
    for r in records:
        out['classes'][r['category']] += 1
        t = out['by_template'].setdefault(r['template'], {c: 0 for c in CLASSES})
        t[r['category']] += 1
        out['success_rate_histogram'][str(r['n_correct'])] += 1
    if records:
        out['mean_success_rate'] = sum(r['success_rate'] for r in records) / len(records)
        out['mean_step_fraction'] = sum(r['step_fraction_mean'] for r in records) / len(records)
        out['invalid_format_rate'] = sum(r['invalid_format'] for r in records) / sum(r['k'] for r in records)
        out['mean_completion_tokens'] = sum(r['mean_completion_tokens'] for r in records) / len(records)
    return out


def print_summary(summary):
    U.say('\nScreening classes:  ' + ' | '.join(f'{c} {n}' for c, n in summary['classes'].items()))
    U.say(f'{"template":10s}' + ''.join(f'{c:>18s}' for c in CLASSES))
    for t, cnt in sorted(summary['by_template'].items()):
        U.say(f'{t:10s}' + ''.join(f'{cnt[c]:18d}' for c in CLASSES))
    U.say('Success-rate histogram (exact correct out of K): ' +
          ', '.join(f'{k}/{len(summary["success_rate_histogram"]) - 1}: {v}'
                    for k, v in summary['success_rate_histogram'].items()))


# --------------------------------------------------------------------------------------- GRPO prompt plan
def _quotas(weights, n):
    raw = {k: weights[k] * n for k in weights}
    q = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), k))[:n - sum(q.values())]:
        q[k] += 1
    return q


def grpo_plan(screen_records, stages, prompts_per_step, seed, max_repeats=3):
    """Ordered GRPO prompts (existing train rows only) from the MIXED / PROCESS_PROGRESS pools.

    Each stage asks for weights {pool: fraction}. A pool supplies at most `max_repeats` uses of each of its
    rows per stage; any shortfall is filled from the other valid pool and recorded in the report. MASTERED and
    DEAD rows are never used. Deterministic for a given seed."""
    for r in screen_records:
        check_train_row(r)
    pools = {p: sorted((r for r in screen_records if r['category'] == p), key=lambda r: r['id']) for p in GRPO_POOLS}
    if not any(pools.values()):
        raise ValueError('no MIXED or PROCESS_PROGRESS questions: nothing for GRPO to learn from')
    rng = random.Random(seed)
    queues = {p: [] for p in GRPO_POOLS}

    def draw(p, n):
        got = []
        while len(got) < n:
            if not queues[p]:
                queues[p] = list(pools[p])
                rng.shuffle(queues[p])
            got.append(queues[p].pop())
        return got

    ordered, report, step = [], [], 0
    for st in stages:
        n = st['steps'] * prompts_per_step
        want = _quotas({p: st['weights'].get(p, 0.0) for p in GRPO_POOLS}, n)
        take = {p: min(want[p], max_repeats * len(pools[p])) for p in GRPO_POOLS}
        fills = []
        short = n - sum(take.values())
        for p in GRPO_POOLS:  # fill the shortfall from a pool that still has capacity
            room = max_repeats * len(pools[p]) - take[p]
            add = min(short, max(room, 0))
            if add:
                take[p] += add
                short -= add
                fills.append(f'{add} prompts of the {st["name"]} quota taken from {p} (other pool too small)')
        if short:  # both pools exhausted at max_repeats: cycle further, still only these rows
            p = max(GRPO_POOLS, key=lambda q: len(pools[q]))
            take[p] += short
            fills.append(f'{short} extra repeats from {p} (both pools below max_repeats capacity)')
        picks = [r for p in GRPO_POOLS for r in draw(p, take[p])]
        rng.shuffle(picks)
        ordered += picks
        report.append({'name': st['name'], 'steps': st['steps'], 'first_step': step + 1,
                       'last_step': step + st['steps'], 'prompts': n, 'weights': st['weights'],
                       'requested': want, 'counts': take, 'fills': fills,
                       'unique_rows': len({r['id'] for r in picks}),
                       'templates': {t: sum(template_of(r['expression']) == t for r in picks) for t in TEMPLATES}})
        step += st['steps']
    return ordered, report

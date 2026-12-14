"""Build notebooks/results.ipynb with nbformat and execute it on the CPU, saving the outputs.

    python scripts/build_results_notebook.py            # build + execute (needs jupyter: nbformat, nbclient, ipykernel)
    python scripts/build_results_notebook.py --no-run   # build only (empty outputs)

The notebook only reads the saved JSON/CSV/PNG files in this repository. It loads no model, does no training or
inference, and never reads or computes test answers.
"""
import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / 'results.ipynb'

CELLS = [
    ('md', r"""
# Project 2 results: Qwen2.5-0.5B arithmetic with canonical scratchpads and GRPO

This notebook only **reads saved run outputs** (`results/`, `adapter/` configs, `submission/`). It runs on a CPU in a
few seconds:

- no Qwen model is loaded, and nothing is trained or generated;
- no test answers are read or computed. The submission is checked for **format only**.

All numbers for the final method come from the files written by the final Kaggle run. Section 3 states where each
earlier-run number comes from. The final Kaggle Public and Private leaderboard accuracies and the final rank were
confirmed by the author on Kaggle and are stored in `results/kaggle_leaderboard.json`. Per-question validation
files are not part of this repository; the examples come from the small `representative_examples` set saved in
`report_summary.json`.
"""),
    ('code', r"""
import csv, hashlib, json, math, re, struct, warnings
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

warnings.filterwarnings('ignore')
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', 200)

ROOT = Path('..') if Path('../results').is_dir() else Path('.')   # run from notebooks/ or from the repo root
RES = ROOT / 'results'


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


config, stats, best = J(RES / 'config.json'), J(RES / 'stats.json'), J(RES / 'best_checkpoint.json')
report, screen, vmetrics = J(RES / 'report_summary.json'), J(RES / 'screening_summary.json'), J(RES / 'validation_metrics.json')
grpo_stats, leaderboard = J(RES / 'grpo_stats.json'), J(RES / 'kaggle_leaderboard.json')
adapter_cfg, inference_cfg = J(ROOT / 'adapter' / 'adapter_config.json'), J(ROOT / 'adapter' / 'inference_config.json')
print('Loaded saved results only (no model, no training, no inference).')
"""),
    ('md', '## 1. Final configuration'),
    ('code', r"""
lora = config['lora_candidates'][stats['architecture']]
s, sc, g = config['sft'], config['screening'], config['grpo']
rows = [
    ('Base model', config['model_name']),
    ('Seed', config['seed']),
    ('Prompt (fixed; expression only)', config['prompt']),
    ('LoRA (selected architecture)', f"{stats['architecture']}: {', '.join(lora['target_modules'])}; "
                                     f"rank {adapter_cfg['r']}, alpha {adapter_cfg['lora_alpha']}, dropout {lora['dropout']}"),
    ('SFT', f"{s['epochs']} epochs x {s['examples_per_epoch']} template-balanced train rows, lr {s['learning_rate']} "
            f"{s['lr_scheduler']} (warmup {s['warmup_ratio']}), batch {s['per_device_batch_size']} x accumulation "
            f"{s['gradient_accumulation_steps']}"),
    ('SFT adapter selected (validation)', stats['sft_best']),
    ('Screening', f"{sc['rollouts']} samples per train question, T={sc['temperature']}, top_p={sc['top_p']}, "
                  f"max {sc['max_new_tokens']} tokens"),
    ('GRPO', f"G={g['num_generations']}, T={g['temperature']}, top_p={g['top_p']}, beta={g['beta']}, "
             f"lr {g['learning_rate']} {g['lr_scheduler_type']} (warmup {g['warmup_ratio']}), loss {g['loss_type']}, "
             f"{g['steps']} steps, micro-batch {grpo_stats['micro_batch'][0]} x accumulation {grpo_stats['micro_batch'][1]}"),
    ('GRPO stages', '; '.join(f"{st['name']}: {st['steps']} steps, {st['weights']}" for st in g['stages'])),
    ('GRPO checkpoints', ', '.join(map(str, g['checkpoint_steps']))),
    ('Training reward', g['reward']),
    ('Selected adapter (validation)', best['selected']),
    ('Selection rule', best['rule']),
    ('Inference', f"{inference_cfg['decoding']}; max_new_tokens {inference_cfg['max_new_tokens']}; "
                  f"repetition_penalty {inference_cfg['repetition_penalty']}; parser {inference_cfg['parser']}"),
    ('GPU', stats['gpu']),
]
pd.DataFrame(rows, columns=['setting', 'value']).set_index('setting')
"""),
    ('md', '## 2. Trainable parameters\n\nCounted directly from the tensor shapes in the saved `adapter_model.safetensors` header.'),
    ('code', r"""
raw = (ROOT / 'adapter' / 'adapter_model.safetensors').read_bytes()
n = struct.unpack('<Q', raw[:8])[0]
header = json.loads(raw[8:8 + n])
header.pop('__metadata__', None)
count = sum(math.prod(v['shape']) for v in header.values())
print(f"saved adapter: {len(header)} tensors, dtypes {sorted({v['dtype'] for v in header.values()})}, "
      f"{count:,d} parameters")
print(f"stats.json trainable_parameters: {stats['trainable_parameters']:,d}   (cap 1,000,000)")
assert count == stats['trainable_parameters'] < 1_000_000
pd.DataFrame([{'architecture': k, 'trainable_parameters': f"{v['trainable_parameters']:,d}",
               'ranks': v['ranks'], 'alphas': v['alphas'],
               'SFT seconds (incl. validation)': round(v['sft_seconds_incl_validation'], 2)}
              for k, v in report['lora_candidates'].items()]).set_index('architecture')
"""),
    ('md', r"""
## 3. Validation accuracy across approaches (300 questions)

| Rows | Source |
|---|---|
| Frozen base 46.67%, Official GRPO 47.00% | Saved records from early in the project, kept as the reference results in `report_summary.json`. The final run artifact does not contain their per-question outputs. The official configuration is still in `configs/official_baseline.json`. |
| Group-8 48.33%, answer-only SFT + GRPO | `report_summary.json`; checked against the saved artifacts of those earlier runs (not included here). |
| Scratchpad SFT 99.00%, final 99.33% | The final run artifact (`best_checkpoint.json`); fully checkable in this repository. |
"""),
    ('code', r"""
ref = report['reference_validation_accuracy']
pct = lambda d: [round(100 * d[k], 2) for k in ('overall', 'easy', 'medium', 'hard')]
EARLY = 'early-project record (report_summary reference)'
CHECKED = 'report_summary; checked against earlier artifact'
FINAL = 'final run artifact'
table = [('Frozen base model', *ref['Frozen base model'], EARLY),
         ('Official GRPO baseline', *ref['Official GRPO baseline'], EARLY),
         ('Group-8 variation', *ref['Exp01 group-8'], CHECKED),
         ('Answer-only SFT only', *ref['Max01 SFT-only'], CHECKED),
         ('Answer-only SFT + GRPO (best, step 250)', *ref['Max01 GRPO best (step 250)'], CHECKED),
         ('Scratchpad SFT only (qvo_epoch2)', *pct(best['candidates']['sft_best']), FINAL),
         (f"Final: scratchpad SFT + GRPO ({best['selected']})", *pct(best['validation_accuracy']), FINAL)]
display(pd.DataFrame(table, columns=['approach', 'overall %', 'easy %', 'medium %', 'hard %', 'source']).set_index('approach'))
display(Image(filename=str(RES / 'validation_comparison.png'), width=760))
"""),
    ('md', '## 4. Final validation result by difficulty and template'),
    ('code', r"""
lv = vmetrics['by_level']
display(pd.DataFrame([{'level': k, 'correct': lv[k]['correct'], 'n': lv[k]['n'],
                       'accuracy %': round(100 * lv[k]['accuracy'], 2), 'invalid format': lv[k]['invalid_format']}
                      for k in ('overall', 'easy', 'medium', 'hard')]).set_index('level'))
tp = stats['final_validation_templates']
display(pd.DataFrame([{'template': k, 'correct': v['correct'], 'n': v['n'], 'accuracy %': round(100 * v['accuracy'], 2)}
                      for k, v in tp.items()]).set_index('template'))
print(f"Validation: {lv['overall']['correct']}/{lv['overall']['n']} = {100 * lv['overall']['accuracy']:.2f}%")
"""),
    ('md', '## 5. Two LoRA architectures × four SFT epochs\n\nEach epoch was validated on all 300 questions; the best SFT adapter (overall, then hard, then medium, then earlier) continued to GRPO.'),
    ('code', r"""
sft = pd.read_csv(RES / 'sft_selection.csv')
display(sft[['candidate', 'architecture', 'epoch', 'parameters', 'overall', 'easy', 'medium', 'hard', 'a*b+-c',
             'invalid_format', 'selected']].set_index('candidate'))
display(sft.pivot(index='epoch', columns='architecture', values='overall').rename_axis(columns='overall % by architecture'))
"""),
    ('md', '## 6. SFT-only adapter and all GRPO checkpoints'),
    ('code', r"""
ck = pd.read_csv(RES / 'checkpoint_validation.csv')
display(ck[['candidate', 'overall', 'easy', 'medium', 'hard', 'a*b+-c', 'invalid_format', 'selected']].set_index('candidate'))
display(Image(filename=str(RES / 'checkpoint_accuracy.png'), width=760))
print('Selection rule:', best['rule'])
"""),
    ('md', '## 7. GRPO training curves (saved by the run)'),
    ('code', r"""
print(f"GRPO: {grpo_stats['steps_completed']}/{grpo_stats['steps']} steps in {grpo_stats['seconds']:.2f} s on "
      f"{grpo_stats['gpu']}; peak allocated {grpo_stats['peak_allocated_gib']:.2f} GiB")
display(pd.DataFrame({k: {'prompts drawn': v['counts'], 'mean reward': round(v['mean_reward'], 4),
                          'mean reward std': round(v['mean_reward_std'], 4),
                          'mean frac_reward_zero_std': round(v['mean_frac_reward_zero_std'], 4),
                          'mean exact-final reward': round(v['mean_rewards_alg_final_correct_mean'], 4)}
                      for k, v in grpo_stats['per_stage'].items()}).T)
display(Image(filename=str(RES / 'reward_curve.png'), width=760))
display(Image(filename=str(RES / 'diagnostics.png'), width=900))
"""),
    ('md', '## 8. Screening of the 1,800 train questions (8 samples each, SFT adapter)'),
    ('code', r"""
cls = screen['classes']
print(f"{screen['questions']} questions: " + ', '.join(f'{k} {v}' for k, v in cls.items()) + f"  ({screen['seconds']:.2f} s)")
assert cls == {'MASTERED': 1717, 'MIXED': 82, 'PROCESS_PROGRESS': 1, 'DEAD': 0}
display(pd.DataFrame(screen['by_template']).T)
display(pd.DataFrame([screen['success_rate_histogram']], index=['questions']).rename_axis(columns='correct out of 8'))
display(Image(filename=str(RES / 'success_rate_histogram.png'), width=640))
"""),
    ('md', r"""
## 9. Representative validation examples

These are the few completions saved by the run in `report_summary.json` → `representative_examples`, with up to
two successes per template and every final validation failure. The full per-question validation files are not
in this repository. The prediction shown is what the official parser (`reward.parse_answer`) reads from the
saved text.
"""),
    ('code', r"""
import sys
sys.path.insert(0, str(ROOT))
from reward import parse_answer   # the official answer parser (pure regex)

examples = report['representative_examples']
for tmpl, ex in examples.items():
    for e in ex['successes']:
        pred = parse_answer(e['completion'])
        assert pred == e['label']
        print(f"[{tmpl}] {e['expression']}   label {e['label']}  prediction {pred}")
        print('    ' + e['completion'].replace('\n', '\n    ') + '\n')
"""),
    ('md', '### The two final validation failures'),
    ('code', r"""
fails = [(tmpl, e) for tmpl, ex in examples.items() for e in ex['failures']]
wrong = lv['overall']['n'] - lv['overall']['correct']
print(f'{len(fails)} saved failures; validation_metrics.json reports {wrong} wrong out of {lv["overall"]["n"]}')
assert len(fails) == wrong == 2
for tmpl, e in fails:
    pred = parse_answer(e['completion'])
    assert pred != e['label']
    print(f"[{tmpl}] {e['expression']}   label {e['label']}  prediction {pred}")
    print('    ' + e['completion'].replace('\n', '\n    ') + '\n')
"""),
    ('md', r"""
Both failures are `a*b-c` (hard):

- `78 * 97 - 68`: every partial product and the addition are right (7020 + 546 = 7566). The last subtraction is
  wrong: it writes 7566 - 68 = 7508 instead of 7498 (a borrow error).
- `15 * 15 - 63`: the first decomposition step is wrong: it writes `15 * 15 = 225 + 75 = 300` instead of
  splitting 15 into 10 + 5. Every later step follows correctly from that wrong value.
"""),
    ('md', '## 10. Submission format check (format only, no accuracy)'),
    ('code', r"""
sub_path = ROOT / 'submission' / 'submission.csv'
with open(sub_path, encoding='utf-8', newline='') as f:
    sub = list(csv.reader(f))
header, body = sub[0], sub[1:]
ids = [r[0] for r in body]
checks = {
    'header is id,answer': header == ['id', 'answer'],
    'exactly 600 rows': len(body) == 600,
    'ids unique': len(set(ids)) == len(ids),
    'ids are test_0000..test_0599 in order': ids == [f'test_{i:04d}' for i in range(600)],
    'answers are integers': all(re.fullmatch(r'[+-]?\d+', r[1]) for r in body),
    'no invalid-format sentinel (-999999)': all(r[1] != '-999999' for r in body),
}
for k, v in checks.items():
    print(f"{'OK  ' if v else 'FAIL'} {k}")
assert all(checks.values())
sc_saved = J(RES / 'submission_check.json')
print('run-time check:', {k: sc_saved[k] for k in ('rows', 'ids_ok', 'in_test_order', 'invalid_format_predictions', 'errors')})
print('sha256', hashlib.sha256(sub_path.read_bytes()).hexdigest())
"""),
    ('md', '## 11. Test performance on the Kaggle leaderboard'),
    ('code', r"""
pub, prv = leaderboard['public'], leaderboard['private']
assert pub['correct'] + prv['correct'] == leaderboard['full_test_correct']
assert pub['questions'] + prv['questions'] == leaderboard['full_test_questions'] == 600
known = pd.DataFrame([
    ('Validation (300 questions, measured by the run)', f"{lv['overall']['correct']}/{lv['overall']['n']} = {100 * lv['overall']['accuracy']:.2f}%"),
    ('Kaggle Public leaderboard accuracy (180 test questions; confirmed on Kaggle)',
     f"{pub['score']} ({pub['correct']}/{pub['questions']})"),
    ('Kaggle Private leaderboard accuracy (420 test questions; confirmed on Kaggle)',
     f"{prv['score']} ({prv['correct']}/{prv['questions']})"),
    ('All 600 test questions (public + private)',
     f"{leaderboard['full_test_correct']}/{leaderboard['full_test_questions']} = {100 * leaderboard['full_test_correct'] / leaderboard['full_test_questions']:.2f}%"),
    ('Final leaderboard rank', str(leaderboard['final_rank'])),
], columns=['measure', 'value']).set_index('measure')
known
"""),
    ('md', '## 12. Run time on one Tesla T4\n\nApproximately 102 minutes end-to-end on one Tesla T4, excluding Kaggle version finalization. The phase times below are read from the saved files and can be checked.'),
    ('code', r"""
phases = config['_meta']['phases']
inf_val, inf_test = vmetrics['inference']['seconds'], sc_saved['inference']['seconds']
times = [('SFT qvo (incl. validation after each epoch)', phases['sft_qvo']['seconds']),
         ('SFT all_linear (incl. validation after each epoch)', phases['sft_all_linear']['seconds']),
         ('SFT both candidates', stats['sft_seconds_incl_validation']),
         ('Screening', screen['seconds']),
         ('GRPO (600 steps)', stats['grpo_seconds']),
         ('Final validation inference (300)', inf_val),
         ('Test inference (600)', inf_test)]
pd.DataFrame([(k, round(v, 2), f'{v / 60:.1f}') for k, v in times], columns=['phase', 'seconds', 'minutes']).set_index('phase')
"""),
]


def build():
    nb = new_notebook()
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nb.metadata['language_info'] = {'name': 'python'}
    for kind, src in CELLS:
        src = src.strip('\n')
        nb.cells.append(new_markdown_cell(src) if kind == 'md' else new_code_cell(src))
    return nb


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--no-run', action='store_true')
    a = p.parse_args(argv)
    nb = build()
    if not a.no_run:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=300, kernel_name='python3',
                       resources={'metadata': {'path': str(OUT.parent)}}).execute()
    for i, c in enumerate(nb.cells):  # stable cell ids (no random ids in the saved file)
        c['id'] = f'cell-{i:02d}'
        c.get('metadata', {}).pop('execution', None)
    nbformat.validate(nb)
    OUT.write_text(nbformat.writes(nb) + '\n', encoding='utf-8', newline='\n')
    code = [c for c in nb.cells if c.cell_type == 'code']
    print(f'wrote notebooks/results.ipynb: {len(nb.cells)} cells ({len(code)} code), executed: {not a.no_run}')


if __name__ == '__main__':
    main()

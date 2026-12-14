"""Re-draw the two summary figures from the saved run results (CPU only, no model).

    python scripts/make_figures.py

Reads   results/report_summary.json, results/best_checkpoint.json, results/checkpoint_validation.csv
Writes  results/validation_comparison.png, results/checkpoint_accuracy.png

Every plotted number is read from those files; nothing is typed in by hand.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
SAVE = dict(dpi=150, bbox_inches='tight', metadata={'Software': None})  # no tool/version stamp: stable bytes


def load_json(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


def comparison_rows():
    """(label, overall, easy, medium, hard) in %, from the saved run files."""
    ref = load_json('report_summary.json')['reference_validation_accuracy']
    best = load_json('best_checkpoint.json')
    pct = lambda d: [round(100 * d[k], 2) for k in ('overall', 'easy', 'medium', 'hard')]  # noqa: E731
    rows = [('Frozen base', *ref['Frozen base model']),
            ('Official GRPO', *ref['Official GRPO baseline']),
            ('G=8 variation', *ref['Exp01 group-8']),
            ('Answer-only\nSFT + GRPO', *ref['Max01 GRPO best (step 250)']),
            ('Scratchpad\nSFT only', *pct(best['candidates']['sft_best'])),
            ('Scratchpad SFT\n+ GRPO (' + best['selected'].replace('grpo_', '').replace('_', ' ') + ')',
             *pct(best['validation_accuracy']))]
    return rows


def checkpoint_rows():
    with open(RES / 'checkpoint_validation.csv', encoding='utf-8', newline='') as f:
        return [(r['candidate'], float(r['overall']), float(r['hard']), r['selected'] == 'True')
                for r in csv.DictReader(f)]


def plot_comparison(path):
    rows = comparison_rows()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = range(len(rows))
    colors = ['#9aa5b1'] * 4 + ['#5b8def', '#1f4fbf']
    bars = ax.bar(x, [r[1] for r in rows], color=colors, width=0.62)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, r[1] + 1.2, f'{r[1]:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels([r[0] for r in rows], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Validation accuracy (%), 300 questions')
    ax.set_title('Overall validation accuracy by approach')
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, **SAVE)
    plt.close(fig)


def plot_checkpoints(path):
    rows = checkpoint_rows()
    labels = ['SFT best' if c == 'sft_best' else c.replace('grpo_step_', 'step ') for c, *_ in rows]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(labels, [r[1] for r in rows], marker='o', color='#1f4fbf', label='overall')
    ax.plot(labels, [r[2] for r in rows], marker='s', color='#e07b39', label='hard', alpha=0.85)
    for i, (c, overall, hard, sel) in enumerate(rows):
        ax.annotate(f'{overall:.2f}', (i, overall), textcoords='offset points', xytext=(0, 12 if sel else 7), ha='center',
                    fontsize=8, fontweight='bold' if sel else 'normal')
        if sel:
            ax.scatter([i], [overall], s=160, facecolors='none', edgecolors='#c0392b', linewidths=1.6,
                       label='selected (validation only)', zorder=5)
    ax.set_ylim(94, 100.6)
    ax.set_ylabel('Validation accuracy (%)')
    ax.set_title('Scratchpad SFT adapter and GRPO checkpoints')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower left', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, **SAVE)
    plt.close(fig)


def main():
    plot_comparison(RES / 'validation_comparison.png')
    plot_checkpoints(RES / 'checkpoint_accuracy.png')
    for r in comparison_rows():
        print(f'{r[0]!r:28} overall {r[1]:6.2f} | easy {r[2]:6.2f} | medium {r[3]:6.2f} | hard {r[4]:6.2f}')
    for c, overall, hard, sel in checkpoint_rows():
        print(f'{c:16} overall {overall:6.2f} | hard {hard:6.2f}' + ('  <- selected' if sel else ''))
    print('wrote results/validation_comparison.png and results/checkpoint_accuracy.png')


if __name__ == '__main__':
    main()

"""Helpers for experiment.py that need no GPU: data guards, parameter estimates, GPU diagnostics,
logging, plots, metrics and submission checks. Heavy libraries are imported lazily."""
import csv
import json
import sys
import time
from pathlib import Path

from reward import INVALID

ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = ROOT / 'experiments'
LEVELS = ('easy', 'medium', 'hard')
PARAM_CAP = 1_000_000
MAX_INFERENCE_TOKENS = 128  # hard competition limit on new tokens at inference

# Qwen2.5-0.5B-Instruct linear layer shapes (d_in, d_out); 24 decoder layers.
# Used only for a pre-flight ESTIMATE; the real count is always taken from the built PEFT model.
QWEN_LAYERS = 24
QWEN_LINEAR_SHAPES = {
    'q_proj': (896, 896), 'k_proj': (896, 128), 'v_proj': (896, 128), 'o_proj': (896, 896),
    'gate_proj': (896, 4864), 'up_proj': (896, 4864), 'down_proj': (4864, 896),
}


# ------------------------------------------------------------------------------------- printing
def say(msg=''):
    print(msg, flush=True)


def rule(char='=', width=60):
    say(char * width)


def fmt_time(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


class Stage:
    """Prints '[i/n] message...' then 'done (x.xs)' so slow steps never look frozen."""

    def __init__(self, total):
        self.total, self.i = total, 0

    def __call__(self, msg):
        self.i += 1
        say(f'\n[{self.i}/{self.total}] {msg}')
        return _Timer()


class _Timer:
    def __enter__(self):
        self.t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            say(f'      done ({time.monotonic() - self.t0:.1f}s)')


class Tee:
    """Duplicate a stream (stdout/stderr) into a log file while keeping terminal behaviour."""

    def __init__(self, stream, log_file):
        self.stream, self.log_file = stream, log_file

    def write(self, data):
        self.stream.write(data)
        try:
            self.log_file.write(data)
            self.log_file.flush()
        except ValueError:  # log file already closed
            pass
        return len(data)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):  # isatty, fileno, encoding, ...
        return getattr(self.stream, name)


def start_log(path):
    """Mirror stdout and stderr into `path` (appending)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, 'a', encoding='utf-8')
    f.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} | {" ".join(sys.argv)} =====\n')
    sys.stdout = Tee(sys.stdout, f)
    sys.stderr = Tee(sys.stderr, f)
    return f


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def write_csv(path, rows, columns, rename=None):
    """Write dict rows; `rename` maps source key -> column name."""
    rename = rename or {}
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({rename.get(k, k): v for k, v in r.items()})


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


# --------------------------------------------------------------------------------- environment
def require_cuda():
    """Stop immediately if there is no CUDA GPU. There is deliberately no CPU fallback."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('ERROR: CUDA is not available. Please select a GPU runtime in Colab '
                         '(Runtime > Change runtime type > GPU). No CPU fallback is provided.')


def pick_dtype():
    """Same rule as baseline.py: BF16 on compute capability >= 8 (A100...), otherwise FP16 (T4/V100)."""
    import torch
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    return bf16, (torch.bfloat16 if bf16 else torch.float16)


def banner(title, name, seed=None):
    """Print the run header (environment + device). Requires CUDA."""
    import torch
    require_cuda()
    bf16, dtype = pick_dtype()
    cap = torch.cuda.get_device_capability()
    rule()
    say(f'{title}: {name}')
    say(f'Time:            {time.strftime("%Y-%m-%d %H:%M:%S")}')
    say('Model:           Qwen/Qwen2.5-0.5B-Instruct')
    if seed is not None:
        say(f'Seed:            {seed}')
    say(f'Python:          {sys.version.split()[0]}')
    say(f'torch:           {torch.__version__}')
    say(f'CUDA available:  {torch.cuda.is_available()}')
    say(f'CUDA version:    {torch.version.cuda}')
    say(f'Device:          cuda:{torch.cuda.current_device()}')
    say(f'GPU:             {torch.cuda.get_device_name()} (compute capability {cap[0]}.{cap[1]})')
    say(f'dtype:           {"bfloat16" if bf16 else "float16"}')
    rule()
    return dtype


def library_versions():
    out = {'python': sys.version.split()[0]}
    for mod in ('torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def gpu_stats():
    """GPU diagnostics as a dict (GiB). Safe to call at any time."""
    import torch
    if not torch.cuda.is_available():
        return {'cuda_available': False}
    gib = 2 ** 30
    free, total = torch.cuda.mem_get_info()
    return {
        'cuda_available': True,
        'gpu': torch.cuda.get_device_name(),
        'allocated_gib': torch.cuda.memory_allocated() / gib,
        'reserved_gib': torch.cuda.memory_reserved() / gib,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / gib,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / gib,
        'device_used_gib': (total - free) / gib,
        'device_total_gib': total / gib,
    }


def gpu_line():
    s = gpu_stats()
    if not s['cuda_available']:
        return 'GPU: not available'
    return (f'GPU allocated {s["allocated_gib"]:.2f} GiB | reserved {s["reserved_gib"]:.2f} GiB | '
            f'peak {s["peak_allocated_gib"]:.2f} GiB | device {s["device_used_gib"]:.1f}/'
            f'{s["device_total_gib"]:.1f} GiB')


def print_gpu_report():
    import torch
    s = gpu_stats()
    say(f'torch.cuda.is_available(): {s["cuda_available"]}')
    if not s['cuda_available']:
        return s
    say(f'torch {torch.__version__} | CUDA {torch.version.cuda}')
    say(f'Device name:          {s["gpu"]}')
    say(f'Allocated memory:     {s["allocated_gib"]:.3f} GiB')
    say(f'Reserved memory:      {s["reserved_gib"]:.3f} GiB')
    say(f'Peak allocated:       {s["peak_allocated_gib"]:.3f} GiB')
    say(f'Device memory in use: {s["device_used_gib"]:.2f} / {s["device_total_gib"]:.2f} GiB (all processes)')
    return s


# -------------------------------------------------------------------------------------- data
def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def difficulty_counts(rows):
    return {lvl: sum(r.get('difficulty') == lvl for r in rows) for lvl in LEVELS}


def load_train_rows(path):
    """Load training rows, refusing anything that is not the provided labeled training split."""
    path = Path(path)
    if path.name.lower() in ('validation.csv', 'test.csv', 'sample_submission.csv'):
        raise SystemExit(f'ERROR: refusing to train on {path.name}: only train.csv may be used for training.')
    rows = read_rows(path)
    bad = [r.get('id') for r in rows if not str(r.get('id', '')).startswith('train_')]
    if not rows or bad or 'answer' not in rows[0]:
        raise SystemExit(f'ERROR: {path} does not look like the provided train.csv '
                         f'(non-train ids: {bad[:3]}). Training is only allowed on train.csv.')
    return rows


def check_strategy_rows(original, selected):
    """A sampling strategy may filter/reorder/repeat training rows but never create or alter one."""
    by_id = {r['id']: (r['expression'], r['answer']) for r in original}
    for r in selected:
        if by_id.get(r.get('id')) != (r.get('expression'), r.get('answer')):
            raise SystemExit(f'ERROR: sampling strategy produced a row that is not an unmodified train.csv row: {r}')
    if not selected:
        raise SystemExit('ERROR: sampling strategy returned no rows.')


# ------------------------------------------------------------------------------- parameters
def estimate_lora_params(rank, target_modules):
    """r * (d_in + d_out) per adapted matrix, summed over layers. None if a module is unknown."""
    total = 0
    for m in target_modules:
        if m not in QWEN_LINEAR_SHAPES:
            return None
        d_in, d_out = QWEN_LINEAR_SHAPES[m]
        total += rank * (d_in + d_out) * QWEN_LAYERS
    return total


def estimate_lora_params_per_module(ranks):
    """ranks: {module: rank} (heterogeneous LoRA, e.g. PEFT rank_pattern). None if a module is unknown."""
    if any(m not in QWEN_LINEAR_SHAPES for m in ranks):
        return None
    return sum(r * sum(QWEN_LINEAR_SHAPES[m]) * QWEN_LAYERS for m, r in ranks.items())


def enforce_param_cap(n_trainable, what='trainable parameters'):
    if n_trainable <= 0:
        raise SystemExit(f'ERROR: {what} = {n_trainable}; nothing would be trained.')
    if n_trainable > PARAM_CAP:
        raise SystemExit(f'ERROR: {what} = {n_trainable:,} exceed the competition cap of {PARAM_CAP:,}. '
                         'Training aborted before it started. Reduce lora_rank or target_modules.')


# ---------------------------------------------------------------------------------- metrics
def accuracy_by_level(rows, preds):
    """rows: labeled CSV dicts; preds: list of int predictions aligned with rows."""
    out = {}
    for level in ('overall',) + LEVELS:
        pairs = [(r, p) for r, p in zip(rows, preds) if level == 'overall' or r['difficulty'] == level]
        if pairs:
            correct = sum(int(r['answer']) == p for r, p in pairs)
            out[level] = {'accuracy': correct / len(pairs), 'correct': correct, 'n': len(pairs),
                          'invalid_format': sum(p == INVALID for _, p in pairs)}
    return out


def print_accuracy(metrics, title='Validation Results'):
    say(f'\n{title}')
    say('-' * len(title))
    for level in ('overall',) + LEVELS:
        if level in metrics:
            m = metrics[level]
            say(f'{level.capitalize() + ":":9s}{m["accuracy"] * 100:6.2f}%   ({m["correct"]}/{m["n"]}, '
                f'invalid format: {m["invalid_format"]})')


# ------------------------------------------------------------------------------- submission
def check_submission(pred_rows, test_rows, sample_path=None):
    """Validate a Kaggle submission. Returns a report dict; raises SystemExit on any hard error."""
    errors = []
    ids = [str(r['id']) for r in pred_rows]
    test_ids = [r['id'] for r in test_rows]
    if len(pred_rows) != len(test_rows):
        errors.append(f'prediction count {len(pred_rows)} != test rows {len(test_rows)}')
    if len(set(ids)) != len(ids):
        errors.append('duplicate ids in submission')
    missing = set(test_ids) - set(ids)
    extra = set(ids) - set(test_ids)
    if missing:
        errors.append(f'{len(missing)} test ids missing, e.g. {sorted(missing)[:3]}')
    if extra:
        errors.append(f'{len(extra)} unknown ids, e.g. {sorted(extra)[:3]}')
    if sample_path and Path(sample_path).exists():
        sample_ids = [r['id'] for r in read_rows(sample_path)]
        if set(sample_ids) != set(ids):
            errors.append('ids do not match sample_submission.csv')
    bad = []
    for r in pred_rows:
        try:
            v = int(str(r['answer']))
            if str(r['answer']).strip() != str(v):
                bad.append(r['id'])
        except (TypeError, ValueError):
            bad.append(r['id'])
    if bad:
        errors.append(f'{len(bad)} answers are not plain integers, e.g. {bad[:3]}')
    n_invalid = sum(str(r['answer']).strip() == str(INVALID) for r in pred_rows)
    report = {'rows': len(pred_rows), 'expected_rows': len(test_rows), 'ids_ok': not (missing or extra),
              'in_test_order': ids == test_ids, 'invalid_format_predictions': n_invalid, 'errors': errors}
    if errors:
        raise SystemExit('ERROR: submission check failed:\n  - ' + '\n  - '.join(errors))
    return report


# ----------------------------------------------------------------------------------- plots
PLOT_KEYS = [  # (history key, label)
    ('reward', 'Mean reward'),
    ('reward_std', 'Within-group reward std'),
    ('frac_reward_zero_std', 'frac_reward_zero_std'),
    ('kl', 'KL to reference'),
    ('completions/mean_length', 'Mean completion length (tokens)'),
    ('learning_rate', 'Learning rate'),
    ('rewards/shaped_v1_correct/mean', 'Exact-correct fraction (training samples)'),
    ('rewards/shaped_v1_closeness/mean', 'Closeness reward component'),
    ('rewards/alg_final_correct/mean', 'Final exact-correct fraction (training samples)'),
    ('rewards/alg_process/mean', 'Process-correctness reward (0.35 x fraction)'),
    ('rewards/alg_scratchpad/mean', 'Scratchpad-structure reward'),
]


def train_log_rows(history):
    """Per-logging-step training records (drops the final train-summary record)."""
    return [h for h in history if 'step' in h and ('reward' in h or 'loss' in h) and 'train_runtime' not in h]


def plot_history(history, out_dir, title='', markers=None):
    """Save reward_curve.png and diagnostics.png. Returns list of written paths."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        say('WARNING: matplotlib not installed; skipping plots.')
        return []
    rows = train_log_rows(history)
    out_dir = Path(out_dir)
    written = []
    pts = [(h['step'], h['reward']) for h in rows if 'reward' in h]
    if pts:
        x, y = zip(*pts)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(x, y, marker='o', ms=3)
        _mark(ax, markers)
        ax.set_xlabel('Optimizer step')
        ax.set_ylabel('Mean sampled reward')
        ax.set_title(f'Training reward{" — " + title if title else ""}')
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out_dir / 'reward_curve.png', dpi=150)
        plt.close(fig)
        written.append(out_dir / 'reward_curve.png')
    keys = [(k, lab) for k, lab in PLOT_KEYS if any(k in h for h in rows)]
    if keys:
        ncol = 3
        nrow = (len(keys) + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
        for ax, (k, lab) in zip(axes.flat, keys):
            p = [(h['step'], h[k]) for h in rows if k in h]
            ax.plot(*zip(*p), marker='o', ms=2.5)
            _mark(ax, markers)
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel('Optimizer step', fontsize=9)
            ax.grid(alpha=.3)
        for ax in list(axes.flat)[len(keys):]:
            ax.axis('off')
        if title:
            fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_dir / 'diagnostics.png', dpi=150)
        plt.close(fig)
        written.append(out_dir / 'diagnostics.png')
    return written


def _mark(ax, markers):
    """Dashed vertical lines at (step, label) markers, e.g. curriculum stage boundaries."""
    for step, label in markers or []:
        ax.axvline(step, ls='--', lw=0.8, color='gray')
        ax.text(step, 1.0, f' end of {label}', transform=ax.get_xaxis_transform(), fontsize=7,
                color='gray', va='top')


def history_summary(history):
    """Means of the GRPO diagnostics over the run (for stats.json and the summary table)."""
    rows = train_log_rows(history)
    out = {}
    for k in ('reward', 'reward_std', 'frac_reward_zero_std', 'kl', 'completions/mean_length',
              'completions/clipped_ratio', 'loss', 'grad_norm', 'rewards/alg_final_correct/mean',
              'rewards/alg_process/mean', 'rewards/alg_scratchpad/mean', 'rewards/alg_format/mean'):
        vals = [h[k] for h in rows if k in h]
        if vals:
            out[f'mean_{k.replace("/", "_")}'] = sum(vals) / len(vals)
            out[f'last_{k.replace("/", "_")}'] = vals[-1]
    return out

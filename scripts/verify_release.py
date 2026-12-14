"""Release check for this repository. CPU only, standard library only (nbformat is used when installed).

    python scripts/verify_release.py                    # run every check; exit code 1 if any check fails
    python scripts/verify_release.py --update-manifest  # rewrite the sha256 list in MANIFEST.json, then check

It never loads a model, never runs inference and never computes test answers. It checks:
required/forbidden files, the final adapter (config, safetensors integrity, parameter count < 1,000,000), the
recorded selection (grpo_step_50) and validation result (298/300; 100/100, 100/100, 98/100), the submission
format, the inference settings, the prompt, notebook JSON and saved outputs, absolute local paths, secrets,
nested Git folders, file sizes, and the SHA256 manifest.

Platform paths /kaggle/input, /kaggle/working and /content are allowed: they are where the Kaggle and Colab
notebooks run, not paths on the author's machine.
"""
import argparse
import csv
import hashlib
import inspect
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'MANIFEST.json'
REPO_URL = 'https://github.com/jasonpeng-dev/nyu-dl-project2-arithmetic-reasoning'

REQUIRED = [
    'README.md', 'REPRODUCIBILITY.md', 'ACKNOWLEDGMENTS.md', 'REFERENCES.md', 'EXPERIMENTS.md', MANIFEST,
    'requirements.txt', '.gitignore', '.gitattributes',
    'final01.py', 'scratchpad.py', 'screening.py', 'inference.py', 'experiment.py', 'exp_utils.py', 'variants.py',
    'prompts.py', 'max01.py', 'baseline.py', 'reward.py',
    'configs/official_baseline.json', 'configs/exp01_group8.json', 'configs/max01.json', 'configs/final01.json',
    'configs/smoke.json',
    'tests/test_framework.py', 'tests/test_max01.py', 'tests/test_final01.py', 'tests/test_release.py',
    'notebooks/Project2_Kaggle.ipynb', 'notebooks/Project2_Colab.ipynb', 'notebooks/results.ipynb',
    'adapter/adapter_model.safetensors', 'adapter/adapter_config.json', 'adapter/inference_config.json',
    'adapter/README.md',
    'results/config.json', 'results/stats.json', 'results/report_summary.json', 'results/report_tables.csv',
    'results/best_checkpoint.json', 'results/checkpoint_validation.csv', 'results/sft_selection.csv',
    'results/screening_summary.json', 'results/grpo_stats.json', 'results/grpo_history.json',
    'results/validation_metrics.json',
    'results/submission_check.json', 'results/kaggle_leaderboard.json',
    'results/reward_curve.png', 'results/diagnostics.png', 'results/success_rate_histogram.png',
    'results/validation_comparison.png', 'results/checkpoint_accuracy.png', 'results/train.log',
    'submission/submission.csv',
    'scripts/build_kaggle_bundle.py', 'scripts/verify_release.py', 'scripts/make_figures.py',
    'scripts/build_results_notebook.py',
    'data/README.md',
]
# Files whose hash must be listed in the manifest (all release files are listed; these are the ones that matter).
KEY_FILES = ['adapter/adapter_model.safetensors', 'adapter/adapter_config.json', 'adapter/inference_config.json',
             'submission/submission.csv', 'inference.py', 'prompts.py', 'reward.py', 'final01.py', 'scratchpad.py',
             'configs/final01.json', 'results/best_checkpoint.json', 'results/validation_metrics.json',
             'results/stats.json', 'notebooks/Project2_Kaggle.ipynb', 'notebooks/Project2_Colab.ipynb']
DATA_CSVS = ('train.csv', 'validation.csv', 'test.csv', 'sample_submission.csv')
FORBIDDEN_NAME = re.compile(
    r'(^|/)(blind_eval|blind_score\.py|experiments|__pycache__|\.pytest_cache|\.ipynb_checkpoints|\.cache|dist)(/|$)'
    r'|\.zip$|^(?!report/).*\.pdf$|\.pt$|\.pth$|\.bin$|\.gguf$|\.onnx$|\.pkl$|(^|/)\.env$|kaggle\.json$|credentials'
    r'|(^|/)(train|validation|test|sample_submission)\.csv$|submission \(|step_\d+|epoch_\d+|sft_best|sft_candidates'
    r'|validation_predictions|validation_traces|submission_traces|screening_samples',
    re.I)
TEXT_SUFFIXES = {'.py', '.md', '.json', '.jsonl', '.csv', '.ipynb', '.txt', '.log', '.cfg', '.toml', '.yaml',
                 '.yml', ''}
ABS_PATH = re.compile(r'(?<![A-Za-z0-9])[A-Za-z]:(\\\\|\\|/)[A-Za-z0-9_.$ -]+(\\\\|\\|/)'  # C:\dir\ or D:/dir/
                      r'|(?<![A-Za-z0-9_])/(Users|home|mnt/[a-z])/[A-Za-z0-9_.-]+'
                      r'|AppData|\.cache[\\/]huggingface')
SECRET = re.compile(r'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}'
                    r'|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|xox[baprs]-[A-Za-z0-9-]{10,}'
                    r'|(?i:(api[_-]?key|access[_-]?token|secret|password|cookie)\s*[=:]\s*["\'][^"\']{8,}["\'])')
EMAIL = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}')
ALLOWED_EMAIL = re.compile(r'^noreply@', re.I)
MAX_FILE_BYTES = 8 * 1024 * 1024
DTYPE_BYTES = {'F32': 4, 'F16': 2, 'BF16': 2, 'F64': 8}

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    return ok


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def read_csv(rel):
    with open(ROOT / rel, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def release_files():
    """Files that are (or would be) committed: tracked + untracked-but-not-ignored. Falls back to a walk."""
    if (ROOT / '.git').exists():
        r = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard', '-z'], cwd=ROOT, capture_output=True)
        if r.returncode == 0:
            return sorted(p for p in r.stdout.decode('utf-8').split('\0') if p)
    out = []
    for p in ROOT.rglob('*'):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and not re.search(r'(^|/)(\.git|__pycache__|dist|\.pytest_cache|\.ipynb_checkpoints)(/|$)',
                                         rel) and rel not in DATA_CSVS:
            out.append(rel)
    return sorted(out)


# --------------------------------------------------------------------------------------------- checks
def check_files(files):
    missing = [f for f in REQUIRED if f not in files]
    check('required files present', not missing, f'missing: {missing}' if missing else f'{len(REQUIRED)} files')
    bad = [f for f in files if FORBIDDEN_NAME.search(f)]
    check('no forbidden files (blind eval, data CSVs, zips, PDFs, extra adapters, caches)', not bad, str(bad))
    st = [f for f in files if f.endswith('.safetensors')]
    check('exactly one adapter weight file', st == ['adapter/adapter_model.safetensors'], str(st))
    nested = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob('.git') if p.parent != ROOT]
    check('no nested .git', not nested, str(nested))
    big = [(f, (ROOT / f).stat().st_size) for f in files if (ROOT / f).stat().st_size > MAX_FILE_BYTES]
    check(f'no file larger than {MAX_FILE_BYTES // 2**20} MiB', not big, str(big))
    if (ROOT / '.git').exists():
        tracked_data = [f for f in DATA_CSVS if f in files]
        check('course CSVs are not committed (git-ignored if present)', not tracked_data, str(tracked_data))


def safetensors_shapes(path):
    raw = path.read_bytes()
    n = struct.unpack('<Q', raw[:8])[0]
    header = json.loads(raw[8:8 + n].decode('utf-8'))
    header.pop('__metadata__', None)
    spans = sorted(tuple(v['data_offsets']) for v in header.values())
    contiguous = spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    sizes_ok = all((v['data_offsets'][1] - v['data_offsets'][0])
                   == DTYPE_BYTES[v['dtype']] * _prod(v['shape']) for v in header.values())
    complete = 8 + n + spans[-1][1] == len(raw)
    return header, contiguous and sizes_ok and complete


def _prod(shape):
    out = 1
    for s in shape:
        out *= s
    return out


def check_adapter():
    cfg = load_json('adapter/adapter_config.json')
    inf = load_json('adapter/inference_config.json')
    check('adapter base model = Qwen/Qwen2.5-0.5B-Instruct',
          cfg.get('base_model_name_or_path') == 'Qwen/Qwen2.5-0.5B-Instruct' == inf.get('base_model'))
    check('adapter LoRA: q/v/o, r=9, alpha=18, no extra trainable modules',
          cfg.get('peft_type') == 'LORA' and cfg.get('r') == 9 and cfg.get('lora_alpha') == 18
          and sorted(cfg.get('target_modules') or []) == ['o_proj', 'q_proj', 'v_proj']
          and not cfg.get('modules_to_save') and not cfg.get('rank_pattern') and not cfg.get('alpha_pattern')
          and cfg.get('bias') == 'none', json.dumps({k: cfg.get(k) for k in ('r', 'lora_alpha', 'target_modules')}))
    check('inference config: prompt final01, max_new_tokens 128, repetition_penalty 1.0, greedy, one completion',
          inf.get('prompt') == 'final01' and inf.get('max_new_tokens') == 128
          and inf.get('repetition_penalty') == 1.0 and inf.get('parser') == 'reward.parse_answer'
          and 'greedy' in inf.get('decoding', '') and 'one completion' in inf.get('decoding', ''), json.dumps(inf))
    header, intact = safetensors_shapes(ROOT / 'adapter/adapter_model.safetensors')
    check('adapter safetensors intact (header, offsets, file length)', intact, f'{len(header)} tensors')
    names_ok = all(re.search(r'\.(q_proj|v_proj|o_proj)\.lora_[AB]\.weight$', k) for k in header)
    n_params = sum(_prod(v['shape']) for v in header.values())
    check('adapter tensors are only q/v/o lora_A/lora_B', names_ok and len(header) == 24 * 3 * 2, f'{len(header)}')
    stats = load_json('results/stats.json')
    check('trainable parameters = 995,328 (< 1,000,000), same in stats.json',
          n_params == 995_328 == stats.get('trainable_parameters') and n_params < 1_000_000, f'{n_params:,d}')


def check_selection_and_metrics():
    best = load_json('results/best_checkpoint.json')
    stats = load_json('results/stats.json')
    check('final checkpoint = grpo_step_50 (best_checkpoint.json, stats.json, single adapter)',
          best.get('selected') == 'grpo_step_50' == stats.get('selected_checkpoint') and best.get('single_adapter'))
    rows = read_csv('results/checkpoint_validation.csv')
    sel = [r['candidate'] for r in rows if r['selected'] == 'True']
    top = max(float(r['overall']) for r in rows)
    check('checkpoint table: grpo_step_50 is the only selected row and has the top overall',
          sel == ['grpo_step_50'] and float(next(r for r in rows if r['candidate'] == 'grpo_step_50')['overall']) == top,
          f'selected={sel}, top={top}')
    m = load_json('results/validation_metrics.json')['by_level']
    got = {k: (m[k]['correct'], m[k]['n']) for k in ('overall', 'easy', 'medium', 'hard')}
    want = {'overall': (298, 300), 'easy': (100, 100), 'medium': (100, 100), 'hard': (98, 100)}
    check('validation = 298/300; easy 100/100, medium 100/100, hard 98/100', got == want, str(got))
    tp = load_json('results/stats.json')['final_validation_templates']
    check('per-template validation sums to 298/300 (a*b+-c 48/50, all others 100%)',
          (sum(v['correct'] for v in tp.values()), sum(v['n'] for v in tp.values())) == (298, 300)
          and tp['a*b+-c']['correct'] == 48 and all(v['accuracy'] == 1.0 for k, v in tp.items() if k != 'a*b+-c'))
    ex = load_json('results/report_summary.json')['representative_examples']
    sys.path.insert(0, str(ROOT))
    try:
        from reward import parse_answer
    finally:
        sys.path.remove(str(ROOT))
    succ = [e for v in ex.values() for e in v['successes']]
    fails = [e for v in ex.values() for e in v['failures']]
    check('representative_examples: small set, successes parse to the label, exactly the 2 final failures',
          0 < len(succ) <= 20 and all(parse_answer(e['completion']) == e['label'] for e in succ)
          and len(fails) == 300 - 298 and all(parse_answer(e['completion']) != e['label'] for e in fails),
          f'{len(succ)} successes, {len(fails)} failures')
    inf = load_json('results/validation_metrics.json')['inference']
    check('validation run used greedy, 128 tokens, repetition_penalty 1.0, prompt final01, 995,328 params',
          inf.get('max_new_tokens') == 128 and inf.get('repetition_penalty') == 1.0 and inf.get('prompt') == 'final01'
          and inf.get('adapter_parameters') == 995_328 and 'greedy' in inf.get('decoding', ''))


def check_submission():
    with open(ROOT / 'submission/submission.csv', encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    ids = [r[0] for r in body]
    check('submission header is id,answer', header == ['id', 'answer'], str(header))
    check('submission has exactly 600 rows, 2 columns each', len(body) == 600 and all(len(r) == 2 for r in body),
          str(len(body)))
    check('submission ids unique and equal to test_0000..test_0599 in order',
          len(set(ids)) == len(ids) and ids == [f'test_{i:04d}' for i in range(600)])
    check('submission answers are integers', all(re.fullmatch(r'[+-]?\d+', r[1]) for r in body))
    check('submission has no invalid-format sentinel (-999999)', all(r[1] != '-999999' for r in body))
    if (ROOT / 'test.csv').is_file():  # optional: only ids are compared; test.csv has no labels
        with open(ROOT / 'test.csv', encoding='utf-8', newline='') as f:
            check('submission ids match test.csv', [r['id'] for r in csv.DictReader(f)] == ids)
    sc = load_json('results/submission_check.json')
    check('run-time submission check recorded 600 rows, 0 invalid, no errors',
          sc.get('rows') == 600 and sc.get('invalid_format_predictions') == 0 and not sc.get('errors')
          and sc.get('ids_ok') and sc.get('in_test_order'))


def check_no_test_labels(files):
    bad = []
    for f in files:
        if f == 'submission/submission.csv':
            continue
        p = ROOT / f
        if p.suffix in ('.csv', '.jsonl', '.json', '.log', '.txt') and re.search(r'test_\d{4}', p.read_text(
                encoding='utf-8', errors='replace')):
            bad.append(f)  # a data file that mentions test ids (labels, traces or per-question test results)
        if re.search(r'(test[_-]?(labels?|answers?|solutions?|gold))|blind', Path(f).name, re.I):
            bad.append(f)
    check('no test labels/answers: no data file besides submission.csv refers to test ids', not bad, str(bad))
    src = (ROOT / 'scratchpad.py').read_text(encoding='utf-8')
    check("scratchpad/reward builder refuses rows whose id is not train_*",
          "startswith('train_')" in src and 'check_train_row(row)' in src)
    eu = (ROOT / 'exp_utils.py').read_text(encoding='utf-8')
    check('training data guard present (load_train_rows refuses validation/test)',
          "refusing to train on" in eu and "startswith('train_')" in eu)


def check_inference_code():
    src = (ROOT / 'inference.py').read_text(encoding='utf-8')
    gen = re.search(r'model\.generate\((.*?)\)\r?\n', src, re.S)
    call = gen.group(1) if gen else ''
    check('inference.py: generate(do_sample=False), no extra sequences/beams, fixed parser',
          'do_sample=False' in call and not re.search(r'num_return_sequences\s*=', src) and 'num_beams' not in call
          and 'from reward import parse_answer' in src and 'parse_answer(t)' in src)
    forbidden = re.compile(r'(?<![.\w])(eval|exec)\(|sympy|numexpr|do_sample\s*=\s*True')
    hits = [f for f in ('inference.py', 'prompts.py', 'reward.py', 'exp_utils.py')
            if forbidden.search((ROOT / f).read_text(encoding='utf-8'))]
    imports = set(re.findall(r'^\s*(?:from|import)\s+(\w+)', src, re.M))
    check('inference path has no eval/exec/sympy/calculator and imports no training code',
          not hits and not imports & {'scratchpad', 'screening', 'variants', 'final01', 'max01'}, str(hits))
    eu = (ROOT / 'exp_utils.py').read_text(encoding='utf-8')
    check('MAX_INFERENCE_TOKENS = 128', re.search(r'^MAX_INFERENCE_TOKENS = 128\b', eu, re.M) is not None)
    sys.path.insert(0, str(ROOT))
    try:
        from prompts import PROMPTS
        fn = PROMPTS['final01']
        params = list(inspect.signature(fn).parameters)
        a, b = fn('17 * 9')[0]['content'], fn('(75 - 23) * 7')[0]['content']
        same = a.replace('17 * 9', '<E>') == b.replace('(75 - 23) * 7', '<E>')
        check('final01 prompt depends only on the expression (no id, no difficulty)',
              params == ['expression'] and same, str(params))
    finally:
        sys.path.remove(str(ROOT))


def check_notebooks(files):
    try:
        import nbformat
    except ImportError:
        nbformat = None
    for f in [x for x in files if x.endswith('.ipynb')]:
        try:
            nb = json.loads((ROOT / f).read_text(encoding='utf-8'))
            if nbformat is not None:
                nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            ok = isinstance(nb.get('cells'), list) and nb.get('nbformat') == 4
            check(f'{f}: valid notebook JSON', ok, f"{len(nb['cells'])} cells")
        except Exception as e:  # noqa: BLE001
            check(f'{f}: valid notebook JSON', False, repr(e)[:200])
    nb = json.loads((ROOT / 'notebooks/results.ipynb').read_text(encoding='utf-8'))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    no_out = [i for i, c in enumerate(code) if not c.get('outputs') or c.get('execution_count') is None]
    errors = [i for i, c in enumerate(code) for o in c.get('outputs', []) if o.get('output_type') == 'error']
    check('results.ipynb: every code cell executed with saved output, no errors', code and not no_out and not errors,
          f'{len(code)} code cells; without output {no_out}; errors {errors}')
    src = '\n'.join(''.join(c['source']) for c in code)
    check('results.ipynb loads no model and runs no inference',
          not re.search(r'\b(torch|transformers|peft|trl)\b|from_pretrained|generate\(|inference\.', src))
    for f in ('notebooks/Project2_Kaggle.ipynb', 'notebooks/Project2_Colab.ipynb'):
        s = (ROOT / f).read_text(encoding='utf-8')
        check(f'{f}: no Kaggle/GitHub API, no automatic submission',
              not re.search(r'kaggle competitions submit|KaggleApi|kaggle\.api|api\.github\.com|gh repo', s))


def check_text_hygiene(files):
    abs_hits, secret_hits, email_hits = [], [], []
    for f in files:
        p = ROOT / f
        if p.suffix not in TEXT_SUFFIXES:
            continue
        text = p.read_text(encoding='utf-8', errors='replace')
        if p.suffix == '.ipynb':  # embedded images are base64 noise: blank them out (one line each, numbering kept)
            text = re.sub(r'"image/[a-z+]+": "[A-Za-z0-9+/=\\n]*"', '"image": "<removed>"', text)
        for i, line in enumerate(text.splitlines(), 1):
            if f != 'scripts/verify_release.py':  # this file holds the patterns themselves
                if ABS_PATH.search(line):
                    abs_hits.append(f'{f}:{i}')
                if SECRET.search(line):
                    secret_hits.append(f'{f}:{i}')
            for e in EMAIL.findall(line):
                if not ALLOWED_EMAIL.match(e) and not e.endswith(('.png', '.json', '.py')):
                    email_hits.append(f'{f}:{i}')
    check('no absolute local paths (Kaggle /kaggle/* and Colab /content are allowed)', not abs_hits,
          str(abs_hits[:10]))
    check('no secrets (tokens, keys, passwords, cookies)', not secret_hits, str(secret_hits[:10]))
    check('no e-mail addresses', not email_hits, str(email_hits[:10]))


PUBLIC_DOCS = ['README.md', 'REPRODUCIBILITY.md', 'ACKNOWLEDGMENTS.md', 'REFERENCES.md', 'EXPERIMENTS.md',
               'report/README.md', 'data/README.md', 'adapter/README.md']
CODENAME = re.compile(r'\b(Max01|Final01|Exp01)\b')
TODO_MARK = re.compile(r'\b(TODO|TBD|FIXME)\b|placeholder|coming soon|to be added', re.I)


def prose(text):
    """Markdown text without fenced code blocks and inline code (file names and commands keep their real names)."""
    return re.sub(r'`[^`\n]*`', '', re.sub(r'```.*?```', '', text, flags=re.S))


def public_prose_issues():
    out = []
    for f in PUBLIC_DOCS:
        for i, line in enumerate(prose((ROOT / f).read_text(encoding='utf-8')).splitlines(), 1):
            if CODENAME.search(line) or TODO_MARK.search(line):
                out.append(f'{f}: {line.strip()[:80]}')
    return out


def check_docs():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    need = ['298/300', '99.33', '995,328', '0.98888', '178/180', '0.99285', '417/420', '595/600', '99.17',
            'grpo_step_50']
    check('README has the key numbers, including the final Public/Private leaderboard results',
          all(n in readme for n in need), str([n for n in need if n not in readme]))
    check('README: Repository line is the public GitHub URL',
          re.search(r'^\*\*Repository:\*\* ' + re.escape(REPO_URL) + r'\s*$', readme, re.M) is not None)
    check('README states the final leaderboard rank 34', re.search(r'rank[^\n]{0,20}\b34\b', readme, re.I) is not None)
    stale = re.compile(r'PUBLIC_REPOSITORY_URL|pending|private score is unknown|private unknown', re.I)
    stale_hits = [f for f in ('README.md', 'REPRODUCIBILITY.md', 'EXPERIMENTS.md', 'ACKNOWLEDGMENTS.md',
                              'report/README.md', 'notebooks/results.ipynb', 'results/kaggle_leaderboard.json')
                  if (ROOT / f).is_file() and stale.search((ROOT / f).read_text(encoding='utf-8'))]
    check('no URL placeholder or "pending"/"unknown" leaderboard wording in the result documents', not stale_hits,
          str(stale_hits))
    docs = {f: (ROOT / f).read_text(encoding='utf-8') for f in ('README.md', 'REPRODUCIBILITY.md')}
    phrase = 'approximately 102 minutes end-to-end on one tesla t4, excluding kaggle version finalization'
    check('README and REPRODUCIBILITY: run time stated as approximately 102 minutes excl. version finalization',
          all(phrase in re.sub(r'\s+', ' ', t.replace('*', '')).lower() for t in docs.values()))
    check('README and REPRODUCIBILITY say "Kaggle Public leaderboard accuracy" and list each result source',
          all('Kaggle Public leaderboard accuracy' in t and 'report_summary' in t and 'configs/official_baseline.json' in t
              for t in docs.values()))
    loose = [f for f, t in docs.items() if re.search(r'test(-set)? accuracy[^.\n]{0,30}98\.88', t, re.I)]
    check('the public score is never called plain "test accuracy"', not loose, str(loose))
    lb = load_json('results/kaggle_leaderboard.json')
    issues = public_prose_issues()
    check('public docs: no internal run codenames (Max01/Final01/Exp01) in prose, no to-do markers', not issues,
          str(issues[:10]))
    pub, prv = lb['public'], lb['private']
    check('leaderboard file: Public 0.98888 (178/180), Private 0.99285 (417/420), 595/600, rank 34',
          pub['score'] == 0.98888 and pub['correct'] == 178 and pub['questions'] == 180
          and prv['status'] == 'final' and prv['score'] == 0.99285 and prv['correct'] == 417
          and prv['questions'] == 420 and lb['full_test_correct'] == 595 == pub['correct'] + prv['correct']
          and lb['full_test_questions'] == 600 and lb['final_rank'] == 34)


def write_manifest(files):
    old = load_json(MANIFEST) if (ROOT / MANIFEST).is_file() else {}
    listed = [f for f in files if f != MANIFEST]
    old['files'] = {f: {'sha256': sha256(ROOT / f), 'bytes': (ROOT / f).stat().st_size} for f in listed}
    (ROOT / MANIFEST).write_text(json.dumps(old, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{MANIFEST}: {len(listed)} files hashed')


def check_manifest(files):
    man = load_json(MANIFEST)
    listed = man.get('files', {})
    want = sorted(f for f in files if f != MANIFEST)
    check('MANIFEST.json lists exactly the release files', sorted(listed) == want,
          f'missing {sorted(set(want) - set(listed))[:5]}, extra {sorted(set(listed) - set(want))[:5]}')
    wrong = [f for f in want if f in listed and listed[f]['sha256'] != sha256(ROOT / f)]
    check('every SHA256 in MANIFEST.json matches', not wrong, str(wrong[:10]))
    check('key files (adapter, submission, inference code, configs, notebooks) are hashed',
          all(k in listed for k in KEY_FILES))
    src = man.get('source_artifact', {})
    check('MANIFEST records the source run artifact and the adapter/submission origin',
          src.get('crc_ok') is True and len(src.get('sha256', '')) == 64
          and man.get('provenance', {}).get('adapter/adapter_model.safetensors', {}).get('path', '').endswith(
              'final/adapter/adapter_model.safetensors'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--update-manifest', action='store_true')
    a = p.parse_args(argv)
    files = release_files()
    if a.update_manifest:
        write_manifest(files)
    for fn in (check_files, check_no_test_labels, check_notebooks, check_text_hygiene, check_manifest):
        try:
            fn(files)
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f'crashed: {e!r}'[:300])
    for fn in (check_adapter, check_selection_and_metrics, check_submission, check_inference_code, check_docs):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f'crashed: {e!r}'[:300])
    width = max(len(n) for n, *_ in RESULTS)
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}" + (f'  [{detail}]' if detail and not ok else ''))
    failed = sum(not ok for _, ok, _ in RESULTS)
    print(f'\n{len(RESULTS) - failed}/{len(RESULTS)} checks passed; {len(files)} release files.')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

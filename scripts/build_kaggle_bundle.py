"""Build the one-click bundle for notebooks/Project2_Kaggle.ipynb (or the Colab notebook).

The course data is not in this repository. Put the four starter-kit CSVs (train.csv, validation.csv, test.csv,
sample_submission.csv) in the repository root, or pass --data-dir, then:

    python scripts/build_kaggle_bundle.py --dry-run          # check the CSVs and list the files, write nothing
    python scripts/build_kaggle_bundle.py                    # -> dist/project2_kaggle_bundle.zip (+ manifest)
    python scripts/build_kaggle_bundle.py --name project2_colab_bundle.zip   # same content, Colab file name

The bundle has the same 27-file layout as the bundle used for the reported Kaggle run: code, configs, the CPU
tests, the docs the code refers to, and the four CSVs. It never contains the adapter, results/, submission/,
notebooks, caches or Git metadata. The zip is CRC-tested and compared byte-for-byte with its sources.
"""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE_FILES = [
    'final01.py', 'scratchpad.py', 'screening.py', 'max01.py', 'inference.py', 'experiment.py', 'exp_utils.py',
    'variants.py', 'prompts.py', 'baseline.py', 'reward.py', 'requirements.txt',
    'README.md', 'EXPERIMENTS.md', 'REFERENCES.md',
    'tests/test_framework.py', 'tests/test_max01.py', 'tests/test_final01.py',
    'configs/final01.json', 'configs/max01.json', 'configs/exp01_group8.json', 'configs/official_baseline.json',
    'configs/smoke.json',
]
# name -> (header, rows, id prefix)
DATA_FILES = {
    'train.csv': (['id', 'expression', 'difficulty', 'answer'], 1800, 'train_'),
    'validation.csv': (['id', 'expression', 'difficulty', 'answer'], 300, 'validation_'),
    'test.csv': (['id', 'expression', 'difficulty'], 600, 'test_'),
    'sample_submission.csv': (['id', 'answer'], 600, 'test_'),
}
FORBIDDEN_PARTS = ('adapter/', 'results/', 'submission/', 'notebooks/', 'blind', 'experiments/', '__pycache__',
                   '.git', '.cache', '.ipynb_checkpoints', 'dist/', '.safetensors', '.zip', '.pdf')
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # constant zip timestamps: same inputs -> same zip bytes


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_csv(path, header, n_rows, prefix):
    """Return a list of problems (empty if the file looks like the starter-kit file)."""
    if not path.is_file():
        return [f'{path.name}: missing (copy it from the course starter kit)']
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    errs = []
    if not rows or rows[0] != header:
        errs.append(f'{path.name}: header {rows[0] if rows else None} != {header}')
        return errs
    body = rows[1:]
    if len(body) != n_rows:
        errs.append(f'{path.name}: {len(body)} rows, expected {n_rows}')
    ids = [r[0] for r in body if r]
    if len(set(ids)) != len(ids):
        errs.append(f'{path.name}: duplicate ids')
    if any(not i.startswith(prefix) for i in ids):
        errs.append(f'{path.name}: ids must start with {prefix!r}')
    if any(len(r) != len(header) for r in body):
        errs.append(f'{path.name}: some rows do not have {len(header)} columns')
    return errs


def plan(data_dir):
    """[(archive name, source path)] for every bundle file, plus a list of problems."""
    errs, items = [], []
    for name in CODE_FILES:
        src = ROOT / name
        if not src.is_file():
            errs.append(f'{name}: missing from the repository')
        items.append((name, src))
    for name, (header, n, prefix) in DATA_FILES.items():
        errs += check_csv(data_dir / name, header, n, prefix)
        items.append((name, data_dir / name))
    if (data_dir / 'test.csv').is_file() and (data_dir / 'sample_submission.csv').is_file():
        read_ids = lambda p: [r['id'] for r in csv.DictReader(open(p, encoding='utf-8', newline=''))]  # noqa: E731
        if read_ids(data_dir / 'test.csv') != read_ids(data_dir / 'sample_submission.csv'):
            errs.append('test.csv and sample_submission.csv ids differ')
    for name, _ in items:
        if any(part in name for part in FORBIDDEN_PARTS):
            errs.append(f'{name}: not allowed in the bundle')
    return items, errs


def build(items, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, src in items:
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, src.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad is not None:
            raise SystemExit(f'CRC check failed for {bad}')
        names = z.namelist()
        if names != [n for n, _ in items]:
            raise SystemExit('zip file list differs from the plan')
        for name, src in items:
            if z.read(name) != src.read_bytes():
                raise SystemExit(f'{name}: zip content differs from the source file')
    tmp.replace(out)
    manifest = {'bundle': out.name, 'sha256': sha256(out.read_bytes()), 'bytes': out.stat().st_size,
                'files': {n: {'sha256': sha256(s.read_bytes()), 'bytes': s.stat().st_size} for n, s in items},
                'crc_ok': True}
    man = out.with_name(out.stem + '.manifest.json')
    man.write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    return manifest, man


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', type=Path, default=ROOT, help='folder with the four CSVs (default: repo root)')
    p.add_argument('--out-dir', type=Path, default=ROOT / 'dist')
    p.add_argument('--name', default='project2_kaggle_bundle.zip',
                   help='project2_kaggle_bundle.zip (Kaggle) or project2_colab_bundle.zip (Colab)')
    p.add_argument('--dry-run', action='store_true', help='check the inputs and list the files; write nothing')
    a = p.parse_args(argv)
    items, errs = plan(a.data_dir.resolve())
    for name, src in items:
        size = src.stat().st_size if src.is_file() else 0
        print(f'  {size:>9,d}  {name}')
    print(f'{len(items)} files')
    if errs:
        print('\nProblems:\n  ' + '\n  '.join(errs))
        return 1
    if a.dry_run:
        print('Dry run: inputs OK, nothing written.')
        return 0
    manifest, man = build(items, a.out_dir / a.name)
    print(f"Wrote {a.out_dir.name}/{a.name}: {manifest['bytes']:,d} bytes, CRC OK, sha256 {manifest['sha256'][:16]}...")
    print(f'Manifest: {a.out_dir.name}/{man.name}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

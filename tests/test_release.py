"""CPU tests for the release scripts (scripts/build_kaggle_bundle.py, scripts/verify_release.py).

Not part of the Kaggle/Colab bundle: they check this repository, not the training code.
"""
import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import build_kaggle_bundle as B  # noqa: E402
import verify_release as V  # noqa: E402

HAVE_DATA = all((ROOT / f).is_file() for f in B.DATA_FILES)


class TestBundlePlan(unittest.TestCase):
    def test_same_27_file_layout_as_the_run_bundle(self):
        names = B.CODE_FILES + list(B.DATA_FILES)
        self.assertEqual(len(names), 27)
        self.assertEqual(len(set(names)), 27)
        for n in names:
            self.assertFalse(any(part in n for part in B.FORBIDDEN_PARTS), n)
        self.assertNotIn('tests/test_release.py', names)  # the Kaggle notebook runs `unittest discover -s tests`

    def test_missing_or_wrong_csvs_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            items, errs = B.plan(Path(d))
            self.assertEqual(len(items), 27)
            self.assertEqual(sum('missing' in e for e in errs), 4)
            Path(d, 'train.csv').write_text('id,expression,answer\nvalidation_0000,1 + 1,2\n', encoding='utf-8')
            _, errs = B.plan(Path(d))
            self.assertTrue(any(e.startswith('train.csv: header') for e in errs), errs)

    def test_wrong_ids_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'train.csv')
            p.write_text('id,expression,difficulty,answer\nvalidation_0000,1 + 1,easy,2\n', encoding='utf-8')
            errs = B.check_csv(p, *B.DATA_FILES['train.csv'])
            self.assertTrue(any("start with 'train_'" in e for e in errs), errs)
            self.assertTrue(any('rows, expected 1800' in e for e in errs), errs)

    @unittest.skipUnless(HAVE_DATA, 'needs the four course CSVs in the repository root (see data/README.md)')
    def test_dry_run_and_build_in_a_temporary_folder(self):
        self.assertEqual(B.main(['--dry-run']), 0)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(B.main(['--out-dir', d]), 0)
            z = Path(d) / 'project2_kaggle_bundle.zip'
            with zipfile.ZipFile(z) as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(zf.namelist(), B.CODE_FILES + list(B.DATA_FILES))
                self.assertEqual(zf.read('final01.py'), (ROOT / 'final01.py').read_bytes())
            man = json.loads((Path(d) / 'project2_kaggle_bundle.manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(man['files']), 27)
            self.assertTrue(man['crc_ok'])
            first = z.read_bytes()
            self.assertEqual(B.main(['--out-dir', d]), 0)
            self.assertEqual(z.read_bytes(), first)  # deterministic


class TestVerifyRelease(unittest.TestCase):
    def test_release_passes(self):
        V.RESULTS.clear()
        self.assertEqual(V.main([]), 0, [r for r in V.RESULTS if not r[1]])

    def test_forbidden_names(self):
        for bad in ('blind_eval/history.csv', 'blind_score.py', 'experiments/final01/stats.json', 'train.csv',
                    'test.csv', 'project2_kaggle_bundle.zip', 'project2.pdf', 'adapter/step_100/x.json',
                    'a/__pycache__/x.pyc', 'submission (4).csv', 'sft_candidates/qvo/epoch_1/a.json',
                    'results/validation_predictions.csv', 'results/validation_traces.jsonl'):
            self.assertTrue(V.FORBIDDEN_NAME.search(bad), bad)
        for ok in ('submission/submission.csv', 'tests/test_final01.py', 'results/train.log',
                   'adapter/adapter_model.safetensors', 'data/README.md'):
            self.assertFalse(V.FORBIDDEN_NAME.search(ok), ok)

    def test_path_patterns(self):
        local = ['C:' + '\\' + 'Users' + '\\' + 'someone' + '\\' + 'x', 'D:/' + 'study/x', '/' + 'home/someone/x']
        for s in local:
            self.assertTrue(V.ABS_PATH.search(s), s)
        for s in ('/kaggle/working/project2/x', '/kaggle/input', '/content/project2', 'https://github.com/x/y',
                  '"    except Exception as e:\\n",', 'ratio 1:2/3'):
            self.assertFalse(V.ABS_PATH.search(s), s)

    def test_no_per_question_validation_files(self):
        self.assertFalse((ROOT / 'results' / 'validation_predictions.csv').exists())
        self.assertFalse((ROOT / 'results' / 'validation_traces.jsonl').exists())
        self.assertNotIn('results/validation_predictions.csv', V.REQUIRED)

    def test_final_leaderboard_results(self):
        lb = json.loads((ROOT / 'results' / 'kaggle_leaderboard.json').read_text(encoding='utf-8'))
        self.assertEqual((lb['public']['score'], lb['public']['correct'], lb['public']['questions']),
                         (0.98888, 178, 180))
        self.assertEqual((lb['private']['status'], lb['private']['score'], lb['private']['correct'],
                          lb['private']['questions']), ('final', 0.99285, 417, 420))
        self.assertEqual((lb['full_test_correct'], lb['full_test_questions'], lb['final_rank']), (595, 600, 34))

    def test_readme_has_public_url_and_no_placeholder(self):
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        self.assertIn('**Repository:** ' + V.REPO_URL, readme)
        self.assertEqual(V.REPO_URL, 'https://github.com/jasonpeng-dev/nyu-dl-project2-arithmetic-reasoning')
        self.assertNotIn('PUBLIC_REPOSITORY_URL', readme)
        self.assertNotRegex(readme, r'(?i)pending')
        for s in ('0.98888', '178/180', '0.99285', '417/420', '595/600', '99.17%'):
            self.assertIn(s, readme)

    def test_public_docs_have_no_codenames_or_todo_markers(self):
        self.assertEqual(V.public_prose_issues(), [])
        # file names and commands in code spans keep their real names; prose does not use run codenames
        self.assertEqual(V.prose('run `python final01.py check` here'), 'run  here')
        self.assertTrue(V.CODENAME.search(V.prose('the Final01 run')))
        self.assertTrue(V.TODO_MARK.search('TODO: fill in'))

    def test_submission_csv_shape(self):
        with open(ROOT / 'submission' / 'submission.csv', encoding='utf-8', newline='') as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ['id', 'answer'])
        self.assertEqual(len(rows) - 1, 600)


if __name__ == '__main__':
    unittest.main()

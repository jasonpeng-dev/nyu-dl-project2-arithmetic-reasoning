"""CPU-only checks of the experiment framework (no GPU, no model download, no trl/peft needed).

Run from the project root:   python -m unittest discover -s tests -v
"""
import argparse
import ast
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exp_utils as U  # noqa: E402
import experiment as E  # noqa: E402
import reward  # noqa: E402
import inference  # noqa: E402
import prompts  # noqa: E402
import variants  # noqa: E402


def baseline_call_kwargs(func_name, env):
    """Evaluate the keyword arguments of `func_name(...)` as written in baseline.py."""
    tree = ast.parse((ROOT / 'baseline.py').read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == func_name:
            return {kw.arg: eval(compile(ast.Expression(kw.value), 'baseline.py', 'eval'), env)
                    for kw in node.keywords}
    raise AssertionError(f'{func_name}(...) not found in baseline.py')


def baseline_args():
    return argparse.Namespace(steps=150, lr=2e-5, seed=42, rank=8, output=Path('run'))


def official_cfg():
    return E.build_config(argparse.Namespace(config=ROOT / 'configs' / 'official_baseline.json'))


class TestOfficialBaselineEquivalence(unittest.TestCase):
    def test_config_file_equals_code_defaults(self):
        defaults = E.build_config(argparse.Namespace(config=None, name='official_baseline'))
        self.assertEqual(official_cfg(), defaults)

    def test_grpo_config_matches_baseline_py(self):
        cfg = official_cfg()
        for bf16 in (False, True):
            theirs = baseline_call_kwargs('GRPOConfig', {'a': baseline_args(), 'bf16': bf16, 'str': str})
            ours = E.grpo_kwargs(cfg, 'run', bf16)
            theirs.pop('output_dir'), ours.pop('output_dir')
            self.assertEqual(ours, theirs)

    def test_lora_config_matches_baseline_py(self):
        theirs = baseline_call_kwargs('LoraConfig', {'a': baseline_args()})
        self.assertEqual(E.lora_kwargs(official_cfg()), theirs)
        self.assertEqual(theirs['lora_alpha'], 16)

    def test_baseline_cli_defaults(self):
        """baseline.py train defaults: steps 150, rank 8, lr 2e-5, seed 42."""
        src = (ROOT / 'baseline.py').read_text(encoding='utf-8')
        for flag, val in (('steps', '150'), ('rank', '8'), ('lr', '2e-5'), ('seed', '42')):
            self.assertRegex(src, rf"'--{flag}',type=\w+,default={re.escape(val)}\)")
        cfg = official_cfg()
        self.assertEqual((cfg.steps, cfg.lora_rank, cfg.learning_rate, cfg.seed), (150, 8, 2e-5, 42))

    def test_official_variants_are_starter_objects(self):
        self.assertIs(variants.REWARDS['official'], reward.arithmetic_reward)
        self.assertIs(prompts.PROMPTS['official'], reward.messages)
        rows = U.read_rows(ROOT / 'train.csv')
        out, shuffle = variants.SAMPLING['official'](rows, official_cfg())
        self.assertIs(out, rows)
        self.assertTrue(shuffle)

    def test_parameter_estimate_matches_pdf(self):
        self.assertEqual(U.estimate_lora_params(8, ['q_proj', 'v_proj']), 540_672)

    def test_training_plan_matches_readme(self):
        p = E.training_plan(official_cfg(), 1800)
        self.assertEqual((p['completions_per_step'], p['prompts_per_step'], p['total_prompts']), (8, 2, 300))


class TestExperimentConfigs(unittest.TestCase):
    def test_exp01_changes_only_group_size(self):
        exp = E.build_config(argparse.Namespace(config=ROOT / 'configs' / 'exp01_group8.json'))
        base = official_cfg()
        diff = {k for k in vars(base) if getattr(base, k) != getattr(exp, k)}
        self.assertEqual(diff, {'name', 'num_generations', 'per_device_train_batch_size'})
        self.assertEqual((exp.num_generations, exp.per_device_train_batch_size), (8, 4))
        E.validate_config(exp)
        # same prompts per step and per run -> same RepeatSampler chunks (same 300 questions, same order)
        pb, pe = E.training_plan(base, 1800), E.training_plan(exp, 1800)
        self.assertEqual((pe['prompts_per_step'], pe['total_prompts']), (pb['prompts_per_step'], pb['total_prompts']))
        self.assertEqual(pe['completions_per_step'], 16)

    def test_all_configs_valid(self):
        for f in sorted((ROOT / 'configs').glob('*.json')):
            if f.name.startswith(('max', 'final')):
                continue  # Max01 uses its own nested config format (tests/test_max01.py)
            with self.subTest(f.name):
                E.validate_config(E.build_config(argparse.Namespace(config=f)))


class TestRewardAndParser(unittest.TestCase):
    def test_starter_self_test(self):
        r = subprocess.run([sys.executable, 'reward.py'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('passed', r.stdout)

    def test_parser_cases(self):
        P, INV = reward.parse_answer, reward.INVALID
        self.assertEqual(P('43 - 17 = 26\n26 * 6 = 156\nFINAL: 156'), 156)
        self.assertEqual(P('final: -5'), -5)
        self.assertEqual(P('FINAL:   1234567'), INV)  # more than 6 digits
        self.assertEqual(P('FINAL: 12 apples'), INV)
        self.assertEqual(P('The answer is 7'), INV)

    def test_reward_values(self):
        comps = [[{'role': 'assistant', 'content': t}] for t in ('FINAL: 7', 'FINAL: 8', 'seven')]
        self.assertEqual(reward.arithmetic_reward(comps, [7, 7, 7]), [1.0, 0.1, 0.0])

    def test_prompts_depend_only_on_expression(self):
        import inspect
        for name, fn in prompts.PROMPTS.items():
            self.assertEqual(list(inspect.signature(fn).parameters), ['expression'], name)


class TestConfigValidation(unittest.TestCase):
    def cfg(self, **kw):
        c = official_cfg()
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def test_official_is_valid(self):
        self.assertEqual(E.validate_config(official_cfg()), 540_672)

    def test_rejections(self):
        bad = [dict(model_name='Qwen/Qwen2.5-1.5B-Instruct'), dict(inference_max_new_tokens=129),
               dict(train_data='validation.csv'), dict(train_data='test.csv'), dict(num_generations=3),
               dict(num_generations=1), dict(reward='nope'), dict(sampling='nope'), dict(prompt='nope'),
               dict(name=''), dict(name='../x'), dict(lora_rank=16, target_modules=list(U.QWEN_LINEAR_SHAPES))]
        for kw in bad:
            with self.subTest(**{k: str(v) for k, v in kw.items()}), self.assertRaises(SystemExit):
                E.validate_config(self.cfg(**kw))

    def test_param_cap(self):
        U.enforce_param_cap(1_000_000)
        for n in (1_000_001, 0):
            with self.assertRaises(SystemExit):
                U.enforce_param_cap(n)
        self.assertGreater(U.estimate_lora_params(8, list(U.QWEN_LINEAR_SHAPES)), U.PARAM_CAP)
        self.assertIsNone(U.estimate_lora_params(8, ['lm_head']))

    def test_cli_overrides_and_alpha_rule(self):
        p = argparse.ArgumentParser()
        E.add_config_args(p)
        a = p.parse_args(['--config', str(ROOT / 'configs/official_baseline.json'), '--name', 'exp01',
                          '--lr', '5e-5', '--lora-rank', '4', '--target-modules', 'q_proj', 'k_proj',
                          '--top-k', 'none', '--scale-rewards', 'false'])
        c = E.build_config(a)
        self.assertEqual((c.name, c.learning_rate, c.lora_rank, c.lora_alpha), ('exp01', 5e-5, 4, 8))
        self.assertEqual(c.target_modules, ['q_proj', 'k_proj'])
        self.assertIsNone(c.top_k)
        self.assertIs(c.scale_rewards, False)
        self.assertEqual(E.grpo_kwargs(c, 'x', False)['scale_rewards'], False)
        self.assertNotIn('scale_rewards', E.grpo_kwargs(official_cfg(), 'x', False))

    def test_unknown_config_key(self):
        with self.assertRaises(SystemExit):
            E.config_from_dict({'learning_rat': 1e-4})


class TestData(unittest.TestCase):
    def test_train_counts(self):
        rows = U.load_train_rows(ROOT / 'train.csv')
        self.assertEqual(len(rows), 1800)
        self.assertEqual(U.difficulty_counts(rows), {'easy': 600, 'medium': 600, 'hard': 600})

    def test_eval_counts(self):
        self.assertEqual(U.difficulty_counts(U.read_rows(ROOT / 'validation.csv')),
                         {'easy': 100, 'medium': 100, 'hard': 100})
        self.assertEqual(len(U.read_rows(ROOT / 'test.csv')), 600)

    def test_refuses_eval_data_for_training(self):
        for f in ('validation.csv', 'test.csv'):
            with self.assertRaises(SystemExit):
                U.load_train_rows(ROOT / f)
        with tempfile.TemporaryDirectory() as d:  # renamed copy of validation data is caught by ids
            p = Path(d) / 'my_train.csv'
            p.write_text((ROOT / 'validation.csv').read_text(encoding='utf-8'), encoding='utf-8')
            with self.assertRaises(SystemExit):
                U.load_train_rows(p)

    def test_strategy_row_guard(self):
        rows = U.read_rows(ROOT / 'train.csv')
        U.check_strategy_rows(rows, rows[::-1][:10] + rows[:5])  # reorder / subset / repeat is fine
        fake = dict(rows[0], answer='0')
        with self.assertRaises(SystemExit):
            U.check_strategy_rows(rows, [fake])
        with self.assertRaises(SystemExit):
            U.check_strategy_rows(rows, [{'id': 'train_9999', 'expression': '1 + 1', 'answer': '2'}])

    def test_accuracy(self):
        rows = U.read_rows(ROOT / 'validation.csv')
        acc = U.accuracy_by_level(rows, [int(r['answer']) for r in rows])
        self.assertEqual(acc['overall']['accuracy'], 1.0)
        acc = U.accuracy_by_level(rows, [reward.INVALID] * len(rows))
        self.assertEqual((acc['hard']['accuracy'], acc['hard']['invalid_format']), (0.0, 100))


class TestSubmission(unittest.TestCase):
    def setUp(self):
        self.test_rows = U.read_rows(ROOT / 'test.csv')
        self.sample = ROOT / 'sample_submission.csv'

    def test_sample_format_passes(self):
        rep = U.check_submission(U.read_rows(self.sample), self.test_rows, self.sample)
        self.assertEqual((rep['rows'], rep['invalid_format_predictions']), (600, 600))

    def test_bad_submissions(self):
        good = [{'id': r['id'], 'answer': 1} for r in self.test_rows]
        bad_cases = [good[:-1], good[:-1] + [good[0]], good[:-1] + [{'id': good[-1]['id'], 'answer': '3.5'}],
                     good[:-1] + [{'id': 'test_9999', 'answer': 1}]]
        U.check_submission(good, self.test_rows, self.sample)
        for b in bad_cases:
            with self.assertRaises(SystemExit):
                U.check_submission(b, self.test_rows, self.sample)

    def test_inference_token_limit_guard(self):
        with self.assertRaises(SystemExit):
            inference.predict(None, None, [], 'official', max_new_tokens=129, batch_size=8, desc='x')


class TestOutputsAndPlots(unittest.TestCase):
    def test_train_refuses_existing_experiment(self):
        old = U.EXPERIMENTS_DIR
        with tempfile.TemporaryDirectory() as d:
            U.EXPERIMENTS_DIR = Path(d)
            (Path(d) / 'exp_x').mkdir()
            (Path(d) / 'exp_x' / 'stats.json').write_text('{}')
            try:
                with self.assertRaises(SystemExit) as cm:
                    E.main(['train', '--name', 'exp_x', '--steps', '5'])
                self.assertIn('already exists', str(cm.exception))
            finally:
                U.EXPERIMENTS_DIR = old

    def test_plots_and_summary_from_history(self):
        hist = [{'step': s, 'reward': 0.3 + s / 1000, 'reward_std': 0.1, 'frac_reward_zero_std': 0.7,
                 'kl': 1e-4 * s, 'completions/mean_length': 40, 'learning_rate': 2e-5, 'loss': 0.0}
                for s in range(5, 155, 5)] + [{'step': 150, 'train_runtime': 300.0}]
        with tempfile.TemporaryDirectory() as d:
            written = U.plot_history(hist, d, 'test')
            self.assertEqual({p.name for p in written}, {'reward_curve.png', 'diagnostics.png'})
            s = U.history_summary(hist)
            self.assertAlmostEqual(s['mean_frac_reward_zero_std'], 0.7)
            self.assertEqual(len(U.train_log_rows(hist)), 30)

    def test_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            U.write_json(Path(d) / 'a.json', {'x': 1})
            self.assertEqual(U.read_json(Path(d) / 'a.json'), {'x': 1})


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, 'experiment.py', *args], cwd=ROOT, capture_output=True, text=True)

    def test_help(self):
        for cmd in ([], ['train'], ['validate'], ['submit'], ['check'], ['summary'], ['plot']):
            r = self.run_cli(*cmd, '--help')
            self.assertEqual(r.returncode, 0, (cmd, r.stderr))

    def test_check_official(self):
        r = self.run_cli('check', '--config', 'configs/official_baseline.json')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('540,672', r.stdout)
        self.assertIn('Config OK', r.stdout)

    def test_check_rejects_too_many_params(self):
        r = self.run_cli('check', '--name', 'big', '--lora-rank', '64', '--target-modules', 'q_proj', 'v_proj')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('cap', r.stdout + r.stderr)

    def test_check_submission_cli(self):
        r = self.run_cli('check-submission', '--file', 'sample_submission.csv')
        self.assertEqual(r.returncode, 0, r.stderr)


class TestStaticCompliance(unittest.TestCase):
    """Cheap static scan: no solver / sampling tricks in the code that produces predictions."""

    def test_no_forbidden_constructs(self):
        # (?<![.\w]) so that model.eval() (switching the model to inference mode) is not flagged.
        forbidden = [r'(?<![.\w])eval\(', r'(?<![.\w])exec\(', r'sympy', r'numexpr', r'do_sample\s*=\s*True',
                     r'num_return_sequences\s*=', r'num_beams\s*=\s*[2-9]']
        for f in ('experiment.py', 'exp_utils.py', 'variants.py', 'reward.py', 'inference.py', 'prompts.py', 'max01.py',
                  'final01.py', 'scratchpad.py'):
            src = (ROOT / f).read_text(encoding='utf-8')
            for pat in forbidden:
                self.assertIsNone(re.search(pat, src), f'{pat} found in {f}')


if __name__ == '__main__':
    unittest.main()

"""CPU-only tests for Final01: canonical scratchpads, algorithmic_v1 reward, screening, sampling plans, config
guards, inference decoding settings and data-split protections. No model is loaded.

Run from the project root:   python -m unittest discover -s tests -v
"""
import ast
import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import exp_utils as U  # noqa: E402
import final01  # noqa: E402
import inference  # noqa: E402
import scratchpad as S  # noqa: E402
import screening  # noqa: E402
import variants  # noqa: E402
from prompts import PROMPTS  # noqa: E402
from reward import INVALID, parse_answer  # noqa: E402


def cfg():
    return final01.load_config()


def row(expr, ans, rid='train_9999', diff='hard'):
    return {'id': rid, 'expression': expr, 'answer': str(ans), 'difficulty': diff}


def msgs(texts):
    return [[{'role': 'assistant', 'content': t}] for t in texts]


TRAIN = U.load_train_rows(ROOT / 'train.csv')


# ------------------------------------------------------------------------------- canonical scratchpads
class TestScratchpadTargets(unittest.TestCase):
    def test_add_sub(self):
        self.assertEqual(S.scratchpad_target(row('69 - 41', 28)), 'STEP1: 69 - 41 = 28\nFINAL: 28')
        self.assertEqual(S.scratchpad_target(row('47 + 38', 85)), 'STEP1: 47 + 38 = 85\nFINAL: 85')

    def test_mul_one_digit(self):
        self.assertEqual(S.scratchpad_target(row('17 * 9', 153)), 'STEP1: 17 * 9 = 90 + 63 = 153\nFINAL: 153')

    def test_add_mul(self):
        self.assertEqual(S.scratchpad_target(row('50 + 8 * 9', 122)),
                         'STEP1: 8 * 9 = 72\nSTEP2: 50 + 72 = 122\nFINAL: 122')

    def test_paren_mul(self):
        self.assertEqual(S.scratchpad_target(row('(75 - 23) * 7', 364)),
                         'STEP1: 75 - 23 = 52\nSTEP2: 52 * 7 = 350 + 14 = 364\nFINAL: 364')
        self.assertEqual(S.scratchpad_target(row('(43 - 17) * 6', 156)),
                         'STEP1: 43 - 17 = 26\nSTEP2: 26 * 6 = 120 + 36 = 156\nFINAL: 156')

    def test_two_digit_mul_sub(self):
        self.assertEqual(S.scratchpad_target(row('66 * 78 - 26', 5122)),
                         'STEP1: 66 * 70 = 4200 + 420 = 4620\nSTEP2: 66 * 8 = 480 + 48 = 528\n'
                         'STEP3: 4620 + 528 = 5148\nSTEP4: 5148 - 26 = 5122\nFINAL: 5122')
        self.assertEqual(S.scratchpad_target(row('23 * 14 - 37', 285)).splitlines()[-1], 'FINAL: 285')

    def test_every_train_row_matches_official_answer_and_fits_budget(self):
        counts = {}
        for r in TRAIN:
            t = S.scratchpad_target(r)
            self.assertEqual(parse_answer(t), int(r['answer']), r['id'])
            self.assertTrue(S.scratchpad_ok(t), r['id'])
            self.assertEqual(S.process_fraction(t, r), 1.0)
            counts[S.template_of(r['expression'])] = counts.get(S.template_of(r['expression']), 0) + 1
            self.assertLessEqual(len(t), 160)  # characters; tokens are checked on Colab (<= 99 measured)
        self.assertEqual(counts, {'a+-b': 600, 'a*b': 300, 'a+-b*c': 300, '(a-b)*c': 300, 'a*b+-c': 300})

    def test_zero_and_negative_answers(self):
        self.assertEqual(S.scratchpad_target(row('(59 - 59) * 5', 0)).splitlines()[-2:],
                         ['STEP2: 0 * 5 = 0', 'FINAL: 0'])
        self.assertEqual(S.scratchpad_target(row('12 - 45', -33)), 'STEP1: 12 - 45 = -33\nFINAL: -33')
        self.assertEqual(S.scratchpad_target(row('10 * 12 - 150', -30)).splitlines()[-1], 'FINAL: -30')
        neg = S.scratchpad_target(row('(23 - 75) * 7', -364))
        self.assertEqual(parse_answer(neg), -364)
        self.assertEqual(S.process_fraction(neg, row('(23 - 75) * 7', -364)), 1.0)

    def test_rejects_validation_and_test_rows(self):
        for rid in ('val_0001', 'test_0001', 'validation_1', '', 'x_train_1'):
            with self.assertRaises(ValueError):
                S.scratchpad_target(row('1 + 2', 3, rid=rid))
            with self.assertRaises(ValueError):
                S.algorithmic_components('STEP1: 1 + 2 = 3\nFINAL: 3', row('1 + 2', 3, rid=rid))
        for f in ('validation.csv', 'test.csv'):
            r = U.read_rows(ROOT / f)[0]
            with self.assertRaises(ValueError):
                S.canonical_steps(r)

    def test_fails_fast_on_answer_mismatch(self):
        with self.assertRaises(ValueError):
            S.scratchpad_target(row('17 * 9', 154))

    def test_no_eval_in_training_code(self):
        for f in ('scratchpad.py', 'screening.py', 'final01.py'):
            src = (ROOT / f).read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'(?<![.\w])(eval|exec)\(', src), f)
            self.assertNotIn('sympy', src)


# ------------------------------------------------------------------------------------- algorithmic_v1
class TestAlgorithmicReward(unittest.TestCase):
    R = row('66 * 78 - 26', 5122)
    FULL = S.scratchpad_target(R)

    def total(self, text, r=None):
        return S.algorithmic_reward_value(text, r or self.R)

    def test_full_correct_trace(self):
        self.assertAlmostEqual(self.total(self.FULL), 1.40)

    def test_correct_final_without_trace(self):
        self.assertAlmostEqual(self.total('FINAL: 5122'), 1.02)

    def test_partial_trace(self):
        t = ('STEP1: 66 * 70 = 4200 + 420 = 4620\nSTEP2: 66 * 8 = 480 + 48 = 538\n'
             'STEP3: 4620 + 538 = 5158\nSTEP4: 5158 - 26 = 5132\nFINAL: 5132')
        # 8 expected integers: 4200 420 4620 | 480 48 [528] | [5148] | [5122] -> 5/8 right
        self.assertAlmostEqual(S.process_fraction(t, self.R), 5 / 8)
        self.assertAlmostEqual(self.total(t), 0.02 + 0.03 + 0.35 * 5 / 8)

    def test_all_wrong_trace(self):
        t = 'STEP1: 1 + 1 = 2\nSTEP2: 3 + 3 = 6\nFINAL: 7'
        self.assertAlmostEqual(self.total(t), 0.05)

    def test_invalid_and_duplicated_final_get_nothing(self):
        for t in (self.FULL.replace('FINAL: 5122', 'FINAL: 5122.0'), self.FULL + '\nFINAL: 5122',
                  self.FULL.replace('FINAL: 5122', 'Answer 5122'), self.FULL + '\nthanks', '', 'FINAL: -999999'):
            self.assertEqual(self.total(t), 0.0, t[-30:])

    def test_no_numeric_closeness(self):
        self.assertEqual(self.total('FINAL: 5123'), self.total('FINAL: 1'))
        self.assertEqual(self.total('FINAL: 5123'), 0.02)

    def test_final_correctness_dominates(self):
        wrong_final_perfect_steps = self.FULL.replace('FINAL: 5122', 'FINAL: 5121')
        self.assertLessEqual(self.total(wrong_final_perfect_steps), 0.40 + 1e-9)
        self.assertGreater(self.total('FINAL: 5122'), self.total(wrong_final_perfect_steps))

    def test_negative_and_zero_answers(self):
        r0 = row('(59 - 59) * 5', 0)
        self.assertAlmostEqual(self.total(S.scratchpad_target(r0), r0), 1.40)
        rn = row('12 - 45', -33)
        self.assertAlmostEqual(self.total('STEP1: 12 - 45 = -33\nFINAL: -33', rn), 1.40)
        self.assertAlmostEqual(self.total('STEP1: 12 - 45 = 33\nFINAL: 33', rn), 0.05)

    def test_bad_step_numbering_loses_structure_bonus(self):
        t = self.FULL.replace('STEP2:', 'STEP3:', 1)
        self.assertFalse(S.scratchpad_ok(t))
        self.assertLess(self.total(t), 1.40)

    def test_trl_reward_functions(self):
        rewards = variants.REWARDS['algorithmic_v1']
        self.assertEqual([f.__name__ for f in rewards],
                         ['alg_final_correct', 'alg_format', 'alg_scratchpad', 'alg_process'])
        comps = msgs([self.FULL, 'FINAL: 5122', 'FINAL: 9'])
        kw = {'row_id': ['train_0001'] * 3, 'expression': ['66 * 78 - 26'] * 3, 'answer': [5122] * 3}
        totals = [sum(v) for v in zip(*[f(comps, **kw) for f in rewards])]
        self.assertEqual([round(x, 6) for x in totals], [1.4, 1.02, 0.02])
        with self.assertRaises(ValueError):
            rewards[0](comps, **{**kw, 'row_id': ['val_0001'] * 3})
        with self.assertRaises(ValueError):
            rewards[0](comps, answer=[5122] * 3)


# ----------------------------------------------------------------------------------------- screening
class TestScreening(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(screening.classify(8, 8, True, 0.0), 'MASTERED')
        self.assertEqual(screening.classify(1, 8, False, 0.4), 'MIXED')
        self.assertEqual(screening.classify(7, 8, True, 0.1), 'MIXED')
        self.assertEqual(screening.classify(0, 8, True, 0.1), 'PROCESS_PROGRESS')
        self.assertEqual(screening.classify(0, 8, True, 0.0), 'DEAD')
        self.assertEqual(screening.classify(0, 8, False, 0.2), 'DEAD')

    def test_score_group(self):
        r = row('(75 - 23) * 7', 364, rid='train_0005')
        good = S.scratchpad_target(r)
        half = 'STEP1: 75 - 23 = 52\nSTEP2: 52 * 7 = 350 + 14 = 365\nFINAL: 365'
        rec = screening.score_group(r, [good] * 3 + [half] * 5, [20] * 8)
        self.assertEqual((rec['n_correct'], rec['category']), (3, 'MIXED'))
        rec = screening.score_group(r, [half] * 7 + ['junk'], [20] * 8)
        self.assertEqual((rec['n_correct'], rec['category'], rec['invalid_format']), (0, 'PROCESS_PROGRESS', 1))
        rec = screening.score_group(r, ['FINAL: 1'] * 8, [5] * 8)
        self.assertEqual(rec['category'], 'DEAD')
        rec = screening.score_group(r, [good] * 8, [20] * 8)
        self.assertEqual(rec['category'], 'MASTERED')
        with self.assertRaises(ValueError):
            screening.score_group(row('1 + 2', 3, rid='test_0001'), ['FINAL: 3'], [3])

    def test_summary(self):
        recs = [{'category': c, 'template': 'a*b', 'n_correct': n, 'k': 8, 'success_rate': n / 8,
                 'step_fraction_mean': 0.5, 'invalid_format': 0, 'mean_completion_tokens': 10}
                for c, n in (('MASTERED', 8), ('MIXED', 3), ('DEAD', 0))]
        s = screening.summarize(recs)
        self.assertEqual(s['classes'], {'MASTERED': 1, 'MIXED': 1, 'PROCESS_PROGRESS': 0, 'DEAD': 1})
        self.assertEqual(s['success_rate_histogram']['3'], 1)

    def pool(self, n_mixed, n_pp):
        recs = []
        for i, r in enumerate(TRAIN[:n_mixed + n_pp + 50]):
            cat = 'MIXED' if i < n_mixed else 'PROCESS_PROGRESS' if i < n_mixed + n_pp else 'MASTERED'
            recs.append({**r, 'category': cat})
        return recs

    def test_grpo_plan_quotas_and_determinism(self):
        st = cfg()['grpo']['stages']
        recs = self.pool(400, 200)
        a, rep = screening.grpo_plan(recs, st, 2, 42)
        b, _ = screening.grpo_plan(recs, st, 2, 42)
        self.assertEqual([r['id'] for r in a], [r['id'] for r in b])
        self.assertEqual(len(a), 1200)
        self.assertEqual(rep[0]['counts'], {'MIXED': 480, 'PROCESS_PROGRESS': 120})
        self.assertEqual(rep[1]['counts'], {'MIXED': 360, 'PROCESS_PROGRESS': 240})
        ok = {r['id'] for r in recs if r['category'] in ('MIXED', 'PROCESS_PROGRESS')}
        self.assertTrue({r['id'] for r in a} <= ok)

    def test_grpo_plan_fills_small_pool(self):
        st = cfg()['grpo']['stages']
        _, rep = screening.grpo_plan(self.pool(400, 10), st, 2, 42, max_repeats=3)
        self.assertEqual(rep[1]['counts'], {'MIXED': 570, 'PROCESS_PROGRESS': 30})
        self.assertTrue(rep[1]['fills'])
        _, rep = screening.grpo_plan(self.pool(0, 50), st, 2, 42, max_repeats=3)
        self.assertEqual(sum(rep[0]['counts'].values()), 600)
        with self.assertRaises(ValueError):
            screening.grpo_plan(self.pool(0, 0), st, 2, 42)

    def test_grpo_plan_refuses_non_train(self):
        recs = self.pool(5, 5) + [{**row('1 + 2', 3, rid='val_0001'), 'category': 'MIXED'}]
        with self.assertRaises(ValueError):
            screening.grpo_plan(recs, cfg()['grpo']['stages'], 2, 42)


# -------------------------------------------------------------------------------------------- SFT data
class TestSFTPlan(unittest.TestCase):
    def test_template_balanced_and_deterministic(self):
        plan, rep = final01.sft_epoch_plan(TRAIN, 4, 1800, 42)
        plan2, _ = final01.sft_epoch_plan(TRAIN, 4, 1800, 42)
        self.assertEqual([[r['id'] for r in e] for e in plan], [[r['id'] for r in e] for e in plan2])
        for ep in rep['epochs']:
            self.assertEqual(set(ep['templates'].values()), {360})
        self.assertEqual(sum(rep['id_counts'].values()), 7200)
        self.assertEqual(rep['train_rows_used'], 1800)  # 4 x 360 = 1440 > 600 a+-b rows: all rows are used
        self.assertTrue(all(i.startswith('train_') for i in rep['id_counts']))

    def test_refuses_non_train_rows(self):
        with self.assertRaises(ValueError):
            final01.sft_epoch_plan(TRAIN[:10] + [row('1 + 2', 3, rid='test_0001')], 1, 10, 42)

    def test_examples_mask_prompt_and_never_truncate(self):
        class Tok:
            def apply_chat_template(self, m, tokenize=True, add_generation_prompt=True):
                return [ord(c) for c in '<u>' + m[0]['content'] + '<a>']

            def __call__(self, text, add_special_tokens=False):
                return {'input_ids': [ord(c) for c in text]}

            def convert_tokens_to_ids(self, t):
                return 999
        rows = TRAIN[:20]
        ex = final01.build_sft_examples(rows, Tok(), PROMPTS['final01'], 4000)
        for r in rows:
            e = ex[r['id']]
            target = [t for t in e['labels'] if t != -100]
            self.assertEqual(target[-1], 999)
            self.assertEqual(''.join(map(chr, target[:-1])), S.scratchpad_target(r))
            self.assertEqual(e['labels'][:e['prompt_tokens']], [-100] * e['prompt_tokens'])
        with self.assertRaises(SystemExit):
            final01.build_sft_examples(rows, Tok(), PROMPTS['final01'], 50)


# ------------------------------------------------------------------------------------------ config
class TestConfig(unittest.TestCase):
    def test_valid_and_parameter_estimates(self):
        est = final01.validate_config(cfg(), training=True)
        self.assertEqual(est, {'qvo': 995_328, 'all_linear': 992_256})

    def bad(self, mutate):
        c = copy.deepcopy(cfg())
        mutate(c)
        with self.assertRaises(SystemExit):
            final01.validate_config(c)

    def test_rejections(self):
        self.bad(lambda c: c['lora_candidates']['qvo']['ranks'].update(q_proj=10))  # > cap / != expected
        self.bad(lambda c: c['lora_candidates']['all_linear']['ranks'].update(k_proj=2))
        self.bad(lambda c: c['grpo'].update(microbatch_fallbacks=[[8, 4], [4, 4]]))  # changes completions/step
        self.bad(lambda c: c['grpo'].update(num_generations=12))  # 32 not divisible by 12
        self.bad(lambda c: c['inference'].update(max_new_tokens=129))
        self.bad(lambda c: c['inference'].update(repetition_penalty=1.1))
        self.bad(lambda c: c['grpo'].update(checkpoint_steps=[50, 600, 300]))
        self.bad(lambda c: c['grpo']['stages'][0]['weights'].update(MASTERED=0.1))
        self.bad(lambda c: c.update(prompt='nope'))
        self.bad(lambda c: c['sft'].update(target_format='final_only'))

    def test_lora_kwargs(self):
        c = cfg()['lora_candidates']
        self.assertEqual(final01.lora_kwargs(c['qvo'])['r'], 9)
        self.assertNotIn('rank_pattern', final01.lora_kwargs(c['qvo']))
        kw = final01.lora_kwargs(c['all_linear'])
        self.assertEqual((kw['r'], kw['lora_alpha']), (1, 2))
        self.assertEqual(kw['rank_pattern'], {'q_proj': 5, 'v_proj': 5, 'o_proj': 5})
        self.assertEqual(kw['alpha_pattern'], {'q_proj': 10, 'v_proj': 10, 'o_proj': 10})
        self.assertEqual(kw['lora_dropout'], 0.0)

    def test_grpo_batch(self):
        g = cfg()['grpo']
        self.assertEqual((g['num_generations'], final01.prompts_per_step(g)), (16, 2))
        for bs, ga in g['microbatch_fallbacks']:
            self.assertEqual(final01.prompts_per_step(g, (bs, ga)), 2)
        self.assertEqual((g['beta'], g['learning_rate'], g['loss_type']), (0.0, 5e-6, 'grpo'))

    def test_select_best(self):
        acc = lambda o, h, m: {'overall': o, 'easy': 1, 'medium': m, 'hard': h}  # noqa: E731
        self.assertEqual(final01.select_best({'a': acc(.8, .5, .7), 'b': acc(.81, .4, .7)}), 'b')
        self.assertEqual(final01.select_best({'a': acc(.8, .5, .7), 'b': acc(.8, .6, .6)}), 'b')
        self.assertEqual(final01.select_best({'a': acc(.8, .5, .6), 'b': acc(.8, .5, .7)}), 'b')
        self.assertEqual(final01.select_best({'a': acc(.8, .5, .7), 'b': acc(.8, .5, .7)}), 'a')

    def test_eval_mode_generate_wrapper(self):
        import torch

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin, self.seen = torch.nn.Linear(2, 2), []

            def generate(self, x):
                self.seen.append((self.training, self.lin.training))
                return x
        m = M()
        m.train()
        final01.eval_mode_generate(m)
        self.assertEqual(m.generate(5), 5)
        self.assertEqual(m.seen, [(False, False)])  # generation ran in eval mode (KV cache allowed)
        self.assertTrue(m.training and m.lin.training)  # training mode restored for the loss computation

    def test_check_cli(self):
        r = subprocess.run([sys.executable, 'final01.py', 'check'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('992,256', r.stdout)
        self.assertIn('Config OK.', r.stdout)


# ----------------------------------------------------------------------------- inference / rule guards
class TestInferenceRules(unittest.TestCase):
    def test_prompt_is_fixed(self):
        a, b = PROMPTS['final01']('1 + 2'), PROMPTS['final01']('(43 - 17) * 6')
        self.assertEqual(a[0]['content'].replace('1 + 2', 'X'), b[0]['content'].replace('(43 - 17) * 6', 'X'))
        self.assertTrue(a[0]['content'].endswith('Expression: 1 + 2'))

    def test_repetition_penalty_roundtrip_and_greedy_call(self):
        from test_max01 import FakeModel, FakeTok
        with tempfile.TemporaryDirectory() as d:
            inference.write_inference_config(d, 'final01', 128, 1.0)
            self.assertEqual(inference.adapter_repetition_penalty(d), 1.0)
            self.assertEqual(inference.adapter_settings(d), ('final01', 128))
            inference.write_inference_config(d, 'max01', 128)
            self.assertIsNone(inference.adapter_repetition_penalty(d))  # old adapters: unchanged behaviour
        tok = FakeTok()
        model = FakeModel(tok)
        rows = [{'id': f'test_{i:04d}', 'expression': f'{i} + 1'} for i in range(5)]
        inference.predict(model, tok, rows, 'final01', 128, 2, 'T', device='cpu', repetition_penalty=1.0)
        for call in model.calls:
            self.assertEqual((call['do_sample'], call['repetition_penalty'], call['max_new_tokens']), (False, 1.0, 128))
            self.assertNotIn('num_return_sequences', call)
        model2 = FakeModel(tok)
        inference.predict(model2, tok, rows, 'final01', 128, 2, 'T', device='cpu')
        self.assertNotIn('repetition_penalty', model2.calls[0])

    def test_inference_path_imports_no_training_code(self):
        code = ('import sys, inference, prompts; bad = [m for m in ("variants", "scratchpad", "screening", '
                '"final01", "max01", "blind_score") if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)')
        r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_inference_source_has_no_solver_or_sampling(self):
        for f in ('inference.py', 'prompts.py', 'reward.py'):
            src = (ROOT / f).read_text(encoding='utf-8')
            tree = ast.parse(src)
            names = {n.names[0].name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) and n.names}
            mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            self.assertFalse({'scratchpad', 'screening', 'variants', 'sympy', 'numexpr'} & (names | mods), f)
            self.assertIsNone(re.search(r'do_sample\s*=\s*True|num_return_sequences\s*=|(?<![.\w])eval\(', src), f)

    def test_trace_metrics(self):
        recs = [{'expression': '(43 - 17) * 6', 'correct': True, 'prediction': 156, 'n_tokens': 40,
                 'completion': 'STEP1: 43 - 17 = 26\nSTEP2: 26 * 6 = 120 + 36 = 156\nFINAL: 156'},
                {'expression': '23 * 14 - 37', 'correct': False, 'prediction': INVALID, 'n_tokens': 128,
                 'completion': 'STEP1: 23 * 10 = 230'}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 't.jsonl'
            p.write_text('\n'.join(json.dumps(r) for r in recs), encoding='utf-8')
            m = final01.trace_metrics(p)
        self.assertEqual(m['templates']['(a-b)*c']['accuracy'], 1.0)
        self.assertEqual(m['templates']['a*b+-c']['accuracy'], 0.0)
        self.assertEqual((m['invalid_format'], m['scratchpad_fraction'], m['max_completion_tokens']), (1, 0.5, 128))


# ------------------------------------------------------------------------------ real LoRA parameter count
def _have_real_libs():
    import importlib
    import importlib.util
    try:
        return importlib.util.find_spec('peft') is not None and \
            hasattr(importlib.import_module('transformers'), 'Qwen2Config')
    except Exception:
        return False


@unittest.skipUnless(_have_real_libs(), 'needs transformers>=4.37 and peft (installed in Colab)')
class TestRealLoraCounts(unittest.TestCase):
    def test_both_candidates_on_real_architecture(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        import max01
        expect = {'qvo': (995_328, 72), 'all_linear': (992_256, 168)}
        for name, spec in cfg()['lora_candidates'].items():
            q = Qwen2Config(hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                            num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True)
            with torch.device('meta'):
                m = Qwen2ForCausalLM(q)
            m = get_peft_model(m, LoraConfig(**final01.lora_kwargs(spec)))
            n, _ = max01.check_trainable(m, spec['expected_parameters'])
            self.assertEqual((n, sum(1 for k, _ in m.named_modules() if k.endswith('lora_A'))), expect[name])
            layer = m.base_model.model.model.layers[3]
            for mod in spec['target_modules']:
                lin = getattr(layer.self_attn if mod in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else layer.mlp, mod)
                self.assertEqual(lin.r['default'], spec['ranks'][mod], mod)
                self.assertEqual(lin.scaling['default'], spec['alphas'][mod] / spec['ranks'][mod], mod)


if __name__ == '__main__':
    unittest.main()

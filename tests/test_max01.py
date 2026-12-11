"""CPU-only tests for the Max01 pipeline, shaped reward, curriculum and the competition-rule guards.

Run from the project root:   python -m unittest discover -s tests -v
The real-library LoRA count test runs only where transformers>=4.37 and peft are installed (e.g. Colab).
"""
import ast
import copy
import inspect
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exp_utils as U  # noqa: E402
import inference  # noqa: E402
import max01  # noqa: E402
import variants  # noqa: E402
from prompts import PROMPTS  # noqa: E402
from reward import INVALID, parse_answer  # noqa: E402

CFG_PATH = ROOT / 'configs' / 'max01.json'


def cfg():
    return max01.load_config(CFG_PATH)


def msgs(texts):
    return [[{'role': 'assistant', 'content': t}] for t in texts]


# ------------------------------------------------------------------------------------- reward
class TestShapedReward(unittest.TestCase):
    R = staticmethod(lambda text, gold: variants.shaped_v1_reward(msgs([text]), [gold])[0])

    def test_exact_correct(self):
        self.assertEqual(self.R('work\nFINAL: 156', 156), 1.0)
        self.assertEqual(self.R('FINAL: -12', '-12'), 1.0)  # labels may arrive as strings

    def test_invalid_format(self):
        for t in ('156', 'FINAL: 15.6', 'FINAL: 1\nFINAL: 2', 'FINAL: 156\nmore', '', 'FINAL: 1234567'):
            self.assertEqual(self.R(t, 156), 0.0, t)

    def test_off_by_one(self):
        r = self.R('FINAL: 157', 156)  # scale = max(5, 15.6) = 15.6
        self.assertAlmostEqual(r, 0.10 + 0.30 * math.exp(-1 / 15.6), places=12)
        self.assertTrue(0.10 <= r < 0.40)

    def test_monotone_slightly_vs_very_wrong(self):
        gold = 1567
        rewards = [self.R(f'FINAL: {gold + d}', gold) for d in (1, 10, 100, 1000, 100000)]
        self.assertEqual(rewards, sorted(rewards, reverse=True))
        self.assertLess(rewards[-1], 0.10 + 1e-6)
        self.assertGreaterEqual(rewards[-1], 0.10)

    def test_negative_and_zero_gold(self):
        self.assertAlmostEqual(self.R('FINAL: -13', -12), 0.10 + 0.30 * math.exp(-1 / 5.0))
        self.assertAlmostEqual(self.R('FINAL: 3', 0), 0.10 + 0.30 * math.exp(-3 / 5.0))
        self.assertAlmostEqual(self.R('FINAL: -3', 0), self.R('FINAL: 3', 0))
        self.assertEqual(self.R('FINAL: 0', 0), 1.0)

    def test_extremes_finite_and_bounded(self):
        for text, gold in (('FINAL: 999999', -9999), ('FINAL: -999998', 9999), ('FINAL: 1', 999999)):
            r = self.R(text, gold)
            self.assertTrue(math.isfinite(r) and 0.10 <= r < 0.40, (text, gold, r))
        # -999999 is the parser's INVALID sentinel, so it scores like an invalid answer
        self.assertEqual(self.R('FINAL: -999999', 9999), 0.0)

    def test_correct_always_dominates(self):
        golds = [0, 1, -5, 85, 156, 1567, 9644, -300]
        wrong = [self.R(f'FINAL: {g + d}', g) for g in golds for d in (-7, -1, 1, 2, 50)]
        self.assertLess(max(wrong), 0.40)
        self.assertTrue(all(self.R(f'FINAL: {g}', g) == 1.0 for g in golds))

    def test_components_sum_to_total_and_are_registered(self):
        texts = ['FINAL: 156', 'FINAL: 150', 'nope', 'x\nFINAL: -3']
        golds = [156, 156, 156, 7]
        parts = [f(msgs(texts), golds) for f in variants.REWARDS['shaped_v1']]
        total = variants.shaped_v1_reward(msgs(texts), golds)
        for i in range(len(texts)):
            self.assertAlmostEqual(sum(p[i] for p in parts), total[i], places=12)
        self.assertEqual([f.__name__ for f in variants.REWARDS['shaped_v1']],
                         ['shaped_v1_correct', 'shaped_v1_format', 'shaped_v1_closeness'])
        self.assertIs(variants.REWARDS['official'].__module__, 'reward')

    def test_group_of_wrong_answers_now_has_spread(self):
        """All-wrong groups gave identical official rewards (0.1); shaped_v1 separates them."""
        texts = ['FINAL: 150', 'FINAL: 160', 'FINAL: 500', 'FINAL: 1']
        from reward import arithmetic_reward
        self.assertEqual(len(set(arithmetic_reward(msgs(texts), [156] * 4))), 1)
        self.assertEqual(len(set(variants.shaped_v1_reward(msgs(texts), [156] * 4))), 4)


# --------------------------------------------------------------------------------- curriculum
class TestCurriculum(unittest.TestCase):
    def setUp(self):
        self.rows = U.load_train_rows(ROOT / 'train.csv')
        self.c = cfg()

    def test_exact_counts_and_only_train_rows(self):
        ordered, report = max01.grpo_plan(self.c, self.rows)
        self.assertEqual(len(ordered), 2000)  # 1000 steps x 2 prompts
        self.assertEqual(report[0]['counts'], {'easy': 120, 'medium': 300, 'hard': 180})
        self.assertEqual(report[1]['counts'], {'easy': 140, 'medium': 490, 'hard': 770})
        self.assertEqual((report[0]['first_step'], report[0]['last_step'], report[1]['last_step']), (1, 300, 1000))
        U.check_strategy_rows(self.rows, ordered)  # every row is an unmodified train.csv row
        a = ordered[:600]
        self.assertEqual(sum(r['difficulty'] == 'hard' for r in a), 180)  # stage A really comes first

    def test_deterministic(self):
        o1, _ = max01.grpo_plan(self.c, self.rows)
        o2, _ = max01.grpo_plan(self.c, self.rows)
        self.assertEqual([r['id'] for r in o1], [r['id'] for r in o2])

    def test_refuses_non_train_rows(self):
        val = U.read_rows(ROOT / 'validation.csv')
        with self.assertRaises(SystemExit):
            max01.grpo_plan(self.c, self.rows + val[:1])

    def test_stage_of(self):
        _, report = max01.grpo_plan(self.c, self.rows)
        f = max01.stage_of_fn(report)
        self.assertEqual([f(1), f(300), f(301), f(1000)], ['stage_a', 'stage_a', 'stage_b', 'stage_b'])


# ------------------------------------------------------------------------------------- config
class TestMax01Config(unittest.TestCase):
    def test_valid_and_param_estimate(self):
        self.assertEqual(max01.validate_config(cfg(), training=True), 995_328)
        self.assertLessEqual(995_328, U.PARAM_CAP)

    def test_rejections(self):
        def bad(mut):
            c = copy.deepcopy(cfg())
            mut(c)
            with self.assertRaises(SystemExit):
                max01.validate_config(c, training=True)
        bad(lambda c: c['lora'].update(rank=10))                       # 1,105,920 > cap
        bad(lambda c: c.update(model_name='Qwen/Qwen2.5-1.5B-Instruct'))
        bad(lambda c: c.update(prompt='nope'))
        bad(lambda c: c['grpo'].update(reward='nope'))
        bad(lambda c: c['inference'].update(max_new_tokens=129))
        bad(lambda c: c['grpo'].update(num_generations=3))             # 16 completions not divisible by 3
        bad(lambda c: c['grpo'].update(steps=999))                     # stages no longer sum to steps
        bad(lambda c: c['grpo'].update(checkpoint_steps=[250, 500]))   # must end at the last step
        bad(lambda c: c['grpo']['stages'][0]['weights'].update(easy=0.5))  # weights must sum to 1
        bad(lambda c: c['sft'].update(target_format='cot'))
        bad(lambda c: c['grpo'].update(kl_reference='other'))

    def test_inference_validation_does_not_need_rewards(self):
        max01.validate_config(cfg())  # training=False path


# ---------------------------------------------------------------------------------------- SFT
class CharTok:
    """Character-level stand-in for the tokenizer (CPU tests only)."""
    eos_token_id, unk_token_id, pad_token_id = 998, None, 0

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        return '<user>' + m[0]['content'] + '<assistant>'

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(ch) for ch in text]}

    def convert_tokens_to_ids(self, t):
        return 999 if t == '<|im_end|>' else None


class TestSFTData(unittest.TestCase):
    def setUp(self):
        self.rows = U.load_train_rows(ROOT / 'train.csv')

    def test_targets_are_formatted_official_answers(self):
        for r in self.rows:
            t = max01.sft_target(r)
            self.assertEqual(t, f'FINAL: {int(r["answer"])}')
            self.assertEqual(parse_answer(t), int(r['answer']))

    def test_examples_mask_prompt_and_supervise_only_target(self):
        ex = max01.build_sft_examples(self.rows[:50], CharTok(), PROMPTS['max01'], 10_000)
        for e, r in zip(ex, self.rows[:50]):
            sup = [x for x in e['labels'] if x != -100]
            self.assertEqual(sup[-1], 999)  # end-of-turn token
            self.assertEqual(''.join(map(chr, sup[:-1])), f'FINAL: {int(r["answer"])}')
            n_prompt = e['labels'].index(sup[0])
            prompt = ''.join(map(chr, e['input_ids'][:n_prompt]))
            self.assertEqual(prompt, CharTok().apply_chat_template(PROMPTS['max01'](r['expression'])))
            self.assertNotIn(r['answer'], prompt.replace(r['expression'], ''))

    def test_sft_only_train_rows(self):
        for f in ('validation.csv', 'test.csv'):
            with self.assertRaises(SystemExit):
                max01.build_sft_examples(U.read_rows(ROOT / f)[:3], CharTok(), PROMPTS['max01'], 10_000)

    def test_no_truncation(self):
        with self.assertRaises(SystemExit):
            max01.build_sft_examples(self.rows[:3], CharTok(), PROMPTS['max01'], 20)

    def test_collate_right_pads(self):
        ids, mask, labels = max01.collate([{'input_ids': [5, 6, 7], 'labels': [-100, 6, 7]},
                                           {'input_ids': [5], 'labels': [5]}], pad_id=0)
        self.assertEqual(ids.tolist(), [[5, 6, 7], [5, 0, 0]])
        self.assertEqual(mask.tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(labels.tolist(), [[-100, 6, 7], [5, -100, -100]])

    def test_training_phases_never_read_validation_or_test(self):
        for fn in (max01.cmd_sft, max01.cmd_grpo, max01.build_sft_examples, max01.grpo_plan):
            src = inspect.getsource(fn)
            self.assertNotIn('validation.csv', src, fn.__name__)
            self.assertNotIn('test.csv', src, fn.__name__)
        for fn in (max01.cmd_sft, max01.cmd_grpo):
            self.assertIn("load_train_rows(U.ROOT / 'train.csv')", inspect.getsource(fn))


# ---------------------------------------------------------------------------------- inference
class RecordingRow(dict):
    accessed = set()

    def __getitem__(self, k):
        RecordingRow.accessed.add(k)
        return super().__getitem__(k)


class FakeTok:
    pad_token_id, eos_token_id = 0, 1

    def __init__(self):
        self.vocab, self.last = {}, []

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        assert add_generation_prompt and not tokenize and len(m) == 1
        return '<user>' + m[0]['content'] + '<assistant>'

    def __call__(self, prompts, padding=True, add_special_tokens=False, return_tensors='pt'):
        import torch
        self.last = list(prompts)

        class Batch(dict):
            def to(self, device):
                return self
        n = len(prompts)
        return Batch(input_ids=torch.full((n, 4), 7), attention_mask=torch.ones((n, 4), dtype=torch.long))

    def batch_decode(self, gen, skip_special_tokens=True):
        return [self.vocab[int(g[0])] for g in gen]


class FakeModel:
    """Deterministic stand-in 'LLM': its text depends only on the prompt it receives."""
    generation_config = SimpleNamespace(eos_token_id=1, num_beams=1, num_return_sequences=1)

    def __init__(self, tok):
        self.tok, self.calls = tok, []

    def generate(self, **kw):
        import torch
        self.calls.append({k: v for k, v in kw.items() if k not in ('input_ids', 'attention_mask')})
        out = []
        for p in self.tok.last:
            tid = 100 + len(self.tok.vocab)
            self.tok.vocab[tid] = f'working\nFINAL: {len(p) % 97}' if len(p) % 5 else 'no final line'
            out.append([tid, 1, 0])
        return torch.cat([kw['input_ids'], torch.tensor(out)], dim=1)


class TestInferenceRules(unittest.TestCase):
    def run_fake(self, rows):
        tok = FakeTok()
        model = FakeModel(tok)
        recs = inference.predict(model, tok, rows, 'max01', 128, 16, 'Test inference', device='cpu')
        return tok, model, recs

    def test_greedy_single_sequence_and_parser_answers(self):
        test_rows = U.read_rows(ROOT / 'test.csv')
        tok, model, recs = self.run_fake(test_rows)
        self.assertEqual(len(recs), 600)
        for c in model.calls:
            self.assertIs(c['do_sample'], False)
            self.assertLessEqual(c['max_new_tokens'], 128)
            for k in ('num_return_sequences', 'num_beams', 'temperature', 'top_p', 'top_k'):
                self.assertNotIn(k, c)
        for r, rec in zip(test_rows, recs):
            self.assertEqual(rec['id'], r['id'])
            self.assertEqual(rec['prediction'], parse_answer(rec['completion']))
        self.assertTrue(any(rec['prediction'] == INVALID for rec in recs))
        with tempfile.TemporaryDirectory() as d:  # exactly 600 rows, ids in test order, integer answers
            inference.save_submission(d, test_rows, recs, {'note': 'fake model'})
            sub = U.read_rows(Path(d) / 'submission.csv')
            self.assertEqual([s['id'] for s in sub], [r['id'] for r in test_rows])
            self.assertEqual([int(s['answer']) for s in sub], [rec['prediction'] for rec in recs])

    def test_only_expression_and_id_are_read(self):
        RecordingRow.accessed = set()
        rows = [RecordingRow(r) for r in U.read_rows(ROOT / 'validation.csv')[:40]]
        self.run_fake(rows)
        self.assertEqual(RecordingRow.accessed, {'id', 'expression'})  # never difficulty or answer

    def test_same_prompt_template_for_every_test_row(self):
        test_rows = U.read_rows(ROOT / 'test.csv')
        for name, fn in PROMPTS.items():
            templates = {json.dumps(fn(r['expression'])).replace(r['expression'], '<EXPR>') for r in test_rows}
            self.assertEqual(len(templates), 1, name)
            self.assertEqual(list(inspect.signature(fn).parameters), ['expression'])

    def test_token_limit_guard(self):
        with self.assertRaises(SystemExit):
            inference.predict(None, None, [], 'max01', 129, 8, 'x', device='cpu')

    def test_generate_call_is_greedy_in_source(self):
        tree = ast.parse((ROOT / 'inference.py').read_text(encoding='utf-8'))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'generate']
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIsInstance(kw['do_sample'], ast.Constant)
        self.assertIs(kw['do_sample'].value, False)
        self.assertFalse({'num_return_sequences', 'num_beams', 'temperature', 'top_p'} & set(kw))

    def test_inference_never_imports_training_rewards(self):
        def local_imports(mod):
            tree = ast.parse((ROOT / f'{mod}.py').read_text(encoding='utf-8'))
            names = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    names |= {a.name.split('.')[0] for a in n.names}
                elif isinstance(n, ast.ImportFrom) and n.module:
                    names.add(n.module.split('.')[0])
            return {m for m in names if (ROOT / f'{m}.py').exists()}
        seen, todo = set(), ['inference']
        while todo:
            m = todo.pop()
            if m not in seen:
                seen.add(m)
                todo += list(local_imports(m))
        self.assertNotIn('variants', seen)
        self.assertEqual(seen, {'inference', 'exp_utils', 'prompts', 'reward'})
        code = ('import sys; sys.path.insert(0, %r); import inference, max01, experiment; '
                'max01.validate_config(max01.load_config(%r)); '
                'assert "variants" not in sys.modules, "variants imported"; print("ok")') % (str(ROOT), str(CFG_PATH))
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_inference_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            inference.write_inference_config(d, 'max01', 128)
            self.assertEqual(inference.adapter_settings(d), ('max01', 128))
        self.assertEqual(inference.adapter_settings(None), ('official', 64))


# ---------------------------------------------------------------------------------- selection
class TestSelection(unittest.TestCase):
    def test_single_best_with_tie_breaks(self):
        r = {'sft': dict(overall=.6, easy=.9, medium=.6, hard=.3),
             'step_250': dict(overall=.7, easy=.9, medium=.7, hard=.5),
             'step_500': dict(overall=.7, easy=.95, medium=.6, hard=.55),
             'step_750': dict(overall=.7, easy=.9, medium=.65, hard=.55),
             'step_1000': dict(overall=.65, easy=.9, medium=.6, hard=.45)}
        self.assertEqual(max01.select_best(r), 'step_750')  # tie on overall & hard -> medium
        r['step_750']['medium'] = .6
        self.assertEqual(max01.select_best(r), 'step_500')  # full tie -> earlier checkpoint
        self.assertIsInstance(max01.select_best(r), str)

    def test_candidates(self):
        self.assertEqual(max01.candidates(cfg()), ['sft', 'step_250', 'step_500', 'step_750', 'step_1000'])


# ------------------------------------------------------------------------ real LoRA parameter count
def _have_real_libs():
    import importlib
    import importlib.util
    try:
        return importlib.util.find_spec('peft') is not None and \
            hasattr(importlib.import_module('transformers'), 'Qwen2Config')
    except Exception:
        return False


@unittest.skipUnless(_have_real_libs(), 'needs transformers>=4.37 and peft (installed in Colab)')
class TestRealLoraCount(unittest.TestCase):
    def test_qvo_rank9_on_real_architecture(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        qcfg = Qwen2Config(hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                           num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True)
        with torch.device('meta'):
            m = Qwen2ForCausalLM(qcfg)
        m = get_peft_model(m, LoraConfig(**max01.lora_kwargs(cfg())))
        n_train, _ = max01.check_trainable(m, 995_328)
        self.assertEqual(n_train, 995_328)
        self.assertEqual(sum(1 for n, _ in m.named_modules() if n.endswith('lora_A')), 72)


class TestMax01CLI(unittest.TestCase):
    def test_check_command(self):
        r = subprocess.run([sys.executable, 'max01.py', 'check'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('995,328', r.stdout)
        self.assertIn("'hard': 770", r.stdout)


if __name__ == '__main__':
    unittest.main()

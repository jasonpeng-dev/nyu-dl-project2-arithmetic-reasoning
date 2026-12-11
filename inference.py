"""Competition inference: the exact script used for validation and for the Kaggle submission.

  python inference.py --adapter experiments/max01/final/adapter --data test.csv --out-dir my_run
  python inference.py --adapter experiments/max01/final/adapter --data validation.csv --out-dir my_run

What it does (project2.pdf rules):
  * Qwen/Qwen2.5-0.5B-Instruct + ONE LoRA adapter (trainable/adapter parameters <= 1,000,000 checked);
  * one fixed prompt template for every row (prompts.py), built only from the expression text,
    never from the row id, difficulty label or answer;
  * exactly ONE greedy completion per question (do_sample=False, no beams, no extra sequences),
    at most 128 new tokens;
  * the answer is whatever the fixed parser (reward.parse_answer) reads from the model's text.
    No arithmetic, eval, calculator, solver, reranking, voting or ensembling.
Labels (validation only) are attached AFTER generation, only to score the predictions.
This module never imports the training rewards (variants.py).
"""
import argparse
import sys
import time
from pathlib import Path

import exp_utils as U
from prompts import PROMPTS
from reward import parse_answer

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
INFERENCE_CONFIG = 'inference_config.json'  # stored next to every adapter we save
DEVICE = 'cuda'  # no CPU fallback (tests may patch this for a tiny-model smoke test)


def write_inference_config(adapter_dir, prompt, max_new_tokens, repetition_penalty=None):
    """repetition_penalty=None keeps the model's own generation_config value (official/Max01 behaviour);
    Final01 stores 1.0 = plain greedy argmax, the same decoding distribution TRL samples from in training."""
    cfg = {'base_model': MODEL, 'prompt': prompt, 'max_new_tokens': max_new_tokens,
           'decoding': 'greedy, one completion per question', 'parser': 'reward.parse_answer'}
    if repetition_penalty is not None:
        cfg['repetition_penalty'] = float(repetition_penalty)
    U.write_json(Path(adapter_dir) / INFERENCE_CONFIG, cfg)


def adapter_settings(adapter_dir):
    """(prompt name, max_new_tokens) saved with the adapter; official defaults if absent."""
    cfg = U.read_json(Path(adapter_dir) / INFERENCE_CONFIG, {}) if adapter_dir else {}
    return cfg.get('prompt', 'official'), cfg.get('max_new_tokens', 64)


def adapter_repetition_penalty(adapter_dir):
    """None (= model default) unless the adapter's inference_config.json fixes it."""
    cfg = U.read_json(Path(adapter_dir) / INFERENCE_CONFIG, {}) if adapter_dir else {}
    return cfg.get('repetition_penalty')


def model_in_cache():
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(MODEL, 'model.safetensors'), str)
    except Exception:
        return True


def load_model(adapter_dir=None, quiet=False):
    """Base model (+ adapter) on the GPU, in the same dtype rule as baseline.py. Returns (model, tok, info)."""
    U.require_cuda()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bf16, dtype = U.pick_dtype()
    say = (lambda *_: None) if quiet else U.say
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not model_in_cache():
        say('      Model not in local Hugging Face cache: downloading ~1 GB...')
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(DEVICE)
    n_adapter = 0
    if adapter_dir:
        from peft import PeftModel
        adapter_dir = Path(adapter_dir)
        base = U.read_json(adapter_dir / 'adapter_config.json', {}).get('base_model_name_or_path')
        if base != MODEL:
            raise SystemExit(f'ERROR: adapter {adapter_dir} was trained on {base!r}, expected {MODEL}.')
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        n_adapter = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)
        U.enforce_param_cap(n_adapter, 'adapter parameters')
    model.eval()
    model.config.use_cache = True
    gc = model.generation_config
    if (getattr(gc, 'num_beams', 1) or 1) != 1 or (getattr(gc, 'num_return_sequences', 1) or 1) != 1:
        raise SystemExit('ERROR: generation config requests beam search / multiple sequences.')
    say(f'      Model: {MODEL}' + (f' + adapter {adapter_dir} ({n_adapter:,} params, cap {U.PARAM_CAP:,})'
                                     if adapter_dir else ' (frozen, no adapter)'))
    say(f'      Device: {next(model.parameters()).device} | dtype {"bfloat16" if bf16 else "float16"} | '
        f'{U.gpu_line()}')
    say(f'      Decoding: greedy (do_sample=False), 1 sequence, '
        f'repetition_penalty={getattr(gc, "repetition_penalty", None)} (model generation_config)')
    info = {'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16' if bf16 else 'float16',
            'adapter': str(adapter_dir) if adapter_dir else None, 'adapter_parameters': n_adapter}
    return model, tok, info


def predict(model, tok, rows, prompt_name, max_new_tokens, batch_size, desc, device=None, repetition_penalty=None):
    """ONE greedy completion per row. Only r['expression'] is read from each row.
    repetition_penalty: None = model generation_config default; 1.0 = no penalty (plain greedy argmax)."""
    import torch
    from tqdm import tqdm
    if not 1 <= max_new_tokens <= U.MAX_INFERENCE_TOKENS:
        raise SystemExit(f'ERROR: max_new_tokens must be in [1, {U.MAX_INFERENCE_TOKENS}] (competition rule).')
    device = device or DEVICE
    prompt_fn = PROMPTS[prompt_name]
    gc = getattr(model, 'generation_config', None)
    eos = getattr(gc, 'eos_token_id', None)
    eos = tok.eos_token_id if eos is None else eos
    stop_ids = {tok.pad_token_id, *(eos if isinstance(eos, (list, tuple)) else [eos])}
    plain = not sys.stderr.isatty()  # e.g. piped output in Colab: also print milestone lines
    next_mark, records, t0 = 0.1, [], time.monotonic()
    extra = {} if repetition_penalty is None else {'repetition_penalty': float(repetition_penalty)}
    U.say(f'{desc}: 0 / {len(rows)}  (prompt={prompt_name}, greedy, max_new_tokens={max_new_tokens}, '
          f'batch={batch_size}, repetition_penalty={extra.get("repetition_penalty", "model default")})')
    with tqdm(total=len(rows), desc=desc, unit='q', mininterval=1.0) as bar:
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            prompts = [tok.apply_chat_template(prompt_fn(r['expression']), tokenize=False, add_generation_prompt=True)
                       for r in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id, use_cache=True, **extra)
            if ids.shape[0] != len(batch):
                raise SystemExit('ERROR: generate() returned more than one sequence per question.')
            gen = ids[:, inputs['input_ids'].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for r, g, t in zip(batch, gen, texts):
                records.append({'id': r['id'], 'completion': t, 'prediction': parse_answer(t),
                                'n_tokens': int((g != tok.pad_token_id).sum()),
                                'truncated': bool(gen.shape[1] == max_new_tokens and int(g[-1]) not in stop_ids)})
            bar.update(len(batch))
            if plain and len(records) >= next_mark * len(rows) - 1e-9:
                U.say(f'{desc}: {len(records)} / {len(rows)} ({U.fmt_time(time.monotonic() - t0)} elapsed)')
                next_mark += 0.1
    U.say(f'{desc} finished: {len(records)} / {len(rows)} in {U.fmt_time(time.monotonic() - t0)}')
    return records


def _info(base_info, prompt_name, max_new_tokens, batch_size, seconds, repetition_penalty=None):
    return {**base_info, 'prompt': prompt_name, 'max_new_tokens': max_new_tokens, 'batch_size': batch_size,
            'decoding': 'greedy, 1 completion per question', 'seconds': seconds,
            'repetition_penalty': 'model default' if repetition_penalty is None else repetition_penalty}


def save_validation(out_dir, rows, records, info, suffix='', title='Validation Results'):
    """Score (labels attached only now), print, and write validation_{metrics,predictions,traces}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acc = U.accuracy_by_level(rows, [rec['prediction'] for rec in records])
    for rec, r in zip(records, rows):
        rec.update(expression=r['expression'], difficulty=r['difficulty'], label=int(r['answer']),
                   correct=rec['prediction'] == int(r['answer']))
    U.print_accuracy(acc, title)
    metrics = {'n': len(rows), 'accuracy': {k: v['accuracy'] for k, v in acc.items()}, 'by_level': acc,
               'mean_completion_tokens': sum(r['n_tokens'] for r in records) / max(1, len(records)),
               'truncated_fraction': sum(r['truncated'] for r in records) / max(1, len(records)),
               'inference': info, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    U.write_csv(out_dir / f'validation_predictions{suffix}.csv', records,
                ['id', 'answer', 'label', 'correct', 'difficulty', 'expression'], rename={'prediction': 'answer'})
    U.write_jsonl(out_dir / f'validation_traces{suffix}.jsonl', records)
    U.write_json(out_dir / f'validation_metrics{suffix}.json', metrics)
    U.say(f'Mean completion length {metrics["mean_completion_tokens"]:.1f} tokens | hit the token limit: '
          f'{100 * metrics["truncated_fraction"]:.1f}% | saved to {out_dir}')
    return metrics


def save_submission(out_dir, test_rows, records, info):
    """Check and write submission.csv (+ traces and check report)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = [{'id': rec['id'], 'answer': rec['prediction']} for rec in records]
    report = U.check_submission(pred_rows, test_rows, U.ROOT / 'sample_submission.csv')
    U.write_csv(out_dir / 'submission.csv', pred_rows, ['id', 'answer'])
    U.write_jsonl(out_dir / 'submission_traces.jsonl', records)
    U.write_json(out_dir / 'submission_check.json', {**report, 'inference': info})
    U.say(f'Submission check passed: {report["rows"]} rows, all {report["expected_rows"]} test ids, integer '
          f'answers ({report["invalid_format_predictions"]} invalid-format sentinels). Saved {out_dir / "submission.csv"}')
    return report


def run_validation(adapter_dir, rows, out_dir, prompt_name=None, max_new_tokens=None, batch_size=8,
                   suffix='', desc='Validation', title='Validation Results'):
    if not rows or 'answer' not in rows[0]:
        raise SystemExit('ERROR: validation data must contain an answer column.')
    p, m = adapter_settings(adapter_dir)
    prompt_name, max_new_tokens = prompt_name or p, max_new_tokens or m
    rp = adapter_repetition_penalty(adapter_dir)
    model, tok, base_info = load_model(adapter_dir)
    t0 = time.monotonic()
    records = predict(model, tok, rows, prompt_name, max_new_tokens, batch_size, desc, repetition_penalty=rp)
    info = _info(base_info, prompt_name, max_new_tokens, batch_size, time.monotonic() - t0, rp)
    _free(model)
    return save_validation(out_dir, rows, records, info, suffix, title)


def run_test(adapter_dir, test_rows, out_dir, prompt_name=None, max_new_tokens=None, batch_size=8):
    if any(not r['id'].startswith('test_') for r in test_rows):
        raise SystemExit('ERROR: submission data must be test.csv.')
    p, m = adapter_settings(adapter_dir)
    prompt_name, max_new_tokens = prompt_name or p, max_new_tokens or m
    rp = adapter_repetition_penalty(adapter_dir)
    model, tok, base_info = load_model(adapter_dir)
    t0 = time.monotonic()
    records = predict(model, tok, test_rows, prompt_name, max_new_tokens, batch_size, 'Test inference',
                      repetition_penalty=rp)
    info = _info(base_info, prompt_name, max_new_tokens, batch_size, time.monotonic() - t0, rp)
    _free(model)
    return save_submission(out_dir, test_rows, records, info)


def _free(model):
    import gc
    import torch
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--adapter', type=Path, help='LoRA adapter directory (omit for the frozen base model)')
    p.add_argument('--data', type=Path, default=Path('test.csv'), help='test.csv or validation.csv')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--prompt', choices=sorted(PROMPTS), help='default: from the adapter\'s inference_config.json')
    p.add_argument('--max-new-tokens', type=int, help='default: from inference_config.json (<= 128)')
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    U.banner('Inference', str(a.adapter or 'frozen base model'))
    data = a.data if a.data.is_absolute() else U.ROOT / a.data
    rows = U.read_rows(data)
    if rows and 'answer' in rows[0]:
        run_validation(a.adapter, rows, a.out_dir, a.prompt, a.max_new_tokens, a.batch)
    else:
        run_test(a.adapter, rows, a.out_dir, a.prompt, a.max_new_tokens, a.batch)


if __name__ == '__main__':
    main()

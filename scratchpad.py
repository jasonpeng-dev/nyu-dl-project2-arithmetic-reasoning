"""Final01 algorithmic scratchpads + the algorithmic_v1 training reward (TRAINING ONLY).

Never imported by inference.py. Validation/test inference uses only the model's own text + reward.parse_answer.

Canonical scratchpad = a deterministic rewrite of an EXISTING train.csv row (its expression and its official
answer) into small place-value steps. No new problems are created; validation/test rows are refused; the
final line must equal the official train answer (fail fast otherwise).

Design (see REFERENCES.md): every multiplication is reduced to one primitive that the model uses everywhere,
    X * m = <tens part> + <ones part> = <result>        e.g.  17 * 9 = 90 + 63 = 153
where each part is a single-digit product followed by zeros. Template B (a*b) is exactly this primitive, so
B, D and E share one skill. Steps are compact so that the longest trace stays far below 128 new tokens.

  a +- b      STEP1: 69 - 41 = 28
  a * b       STEP1: 17 * 9 = 90 + 63 = 153
  a +- b * c  STEP1: 8 * 9 = 72 / STEP2: 50 + 72 = 122
  (a - b) * c STEP1: 75 - 23 = 52 / STEP2: 52 * 7 = 350 + 14 = 364
  a * b +- c  STEP1: 66 * 70 = 4200 + 420 = 4620 / STEP2: 66 * 8 = 480 + 48 = 528 /
              STEP3: 4620 + 528 = 5148 / STEP4: 5148 - 26 = 5122
"""
import re

from reward import INVALID, parse_answer

TEMPLATES = ('a+-b', 'a*b', 'a+-b*c', '(a-b)*c', 'a*b+-c')
_N = r'(\d+)'
_PATTERNS = (  # order matters: the most specific pattern first
    ('(a-b)*c', re.compile(rf'\(\s*{_N}\s*([+-])\s*{_N}\s*\)\s*\*\s*{_N}')),
    ('a+-b*c', re.compile(rf'{_N}\s*([+-])\s*{_N}\s*\*\s*{_N}')),
    ('a*b+-c', re.compile(rf'{_N}\s*\*\s*{_N}\s*([+-])\s*{_N}')),
    ('a*b', re.compile(rf'{_N}\s*\*\s*{_N}')),
    ('a+-b', re.compile(rf'{_N}\s*([+-])\s*{_N}')),
)

# algorithmic_v1 weights
W_FINAL, W_FORMAT, W_SCRATCH, W_PROCESS = 1.00, 0.02, 0.03, 0.35


def template_of(expression):
    """Template name of an expression (string pattern only; used for sampling plans and reporting)."""
    for name, pat in _PATTERNS:
        if pat.fullmatch(expression.strip()):
            return name
    return 'other'


def _parse(expression):
    for name, pat in _PATTERNS:
        m = pat.fullmatch(expression.strip())
        if m:
            g = m.groups()
            return name, [int(x) if x.isdigit() else x for x in g]
    raise ValueError(f'unsupported expression: {expression!r}')


def _add(x, op, y):
    return x + y if op == '+' else x - y


def _mul_step(x, m):
    """(lhs, values) for X * m using place value of X. values = [parts..., result] or [result]."""
    if -10 < x < 10:
        return f'{x} * {m}', [x * m]
    sign, ax = (-1 if x < 0 else 1), abs(x)
    digits = str(ax)
    parts = [sign * int(d) * 10 ** (len(digits) - 1 - i) * m for i, d in enumerate(digits)]
    return f'{x} * {m}', parts + [x * m]


def _render(lhs, values):
    if len(values) == 1:
        return f'{lhs} = {values[0]}'
    return f'{lhs} = {" + ".join(str(v) for v in values[:-1])} = {values[-1]}'


def check_train_row(row):
    rid = str(row.get('id', ''))
    if not rid.startswith('train_'):
        raise ValueError(f'scratchpads/rewards are only built for train.csv rows (got id {rid!r})')
    if 'answer' not in row or row['answer'] in (None, ''):
        raise ValueError(f'train row {rid} has no official answer')


def canonical_steps(row):
    """[(lhs, values), ...] for one train row. The last value must equal the official answer."""
    check_train_row(row)
    name, g = _parse(row['expression'])
    if name == 'a+-b':
        a, op, b = g
        steps = [(f'{a} {op} {b}', [_add(a, op, b)])]
    elif name == 'a*b':
        a, b = g
        steps = [_mul_step(a, b)] if b < 10 else _two_factor(a, b)
    elif name == 'a+-b*c':
        a, op, b, c = g
        p = _mul_step(b, c)
        steps = [p, (f'{a} {op} {p[1][-1]}', [_add(a, op, p[1][-1])])]
    elif name == '(a-b)*c':
        a, op, b, c = g
        d = _add(a, op, b)
        steps = [(f'{a} {op} {b}', [d]), _mul_step(d, c)]
    else:  # a*b+-c
        a, b, op, c = g
        steps = _two_factor(a, b) if b >= 10 else [_mul_step(a, b)]
        prod = steps[-1][1][-1]
        steps.append((f'{prod} {op} {c}', [_add(prod, op, c)]))
    final = steps[-1][1][-1]
    if final != int(row['answer']):
        raise ValueError(f'canonical scratchpad for {row["id"]} ({row["expression"]}) gives {final}, '
                         f'official answer is {row["answer"]}')
    return steps


def _two_factor(a, b):
    """a * b with b >= 10: split b by place value (tens part, ones part), then add the partial products."""
    tens, ones = b - b % 10, b % 10
    s1, s2 = _mul_step(a, tens), _mul_step(a, ones)
    if b >= 100:
        raise ValueError('second factor >= 100 is not supported')
    p1, p2 = s1[1][-1], s2[1][-1]
    return [s1, s2, (f'{p1} + {p2}', [p1 + p2])]


def scratchpad_target(row):
    """The SFT target text for one train row (before the end-of-turn token)."""
    steps = canonical_steps(row)
    lines = [f'STEP{i}: {_render(lhs, vals)}' for i, (lhs, vals) in enumerate(steps, 1)]
    return '\n'.join(lines + [f'FINAL: {steps[-1][1][-1]}'])


def expected_items(row):
    """Per step: the integers after the first '=' (partial products and the step result)."""
    return [vals for _, vals in canonical_steps(row)]


# --------------------------------------------------------------------------------- parsing model output
_STEP_RE = re.compile(r'^\s*STEP\s*(\d+)\s*:(.*)$')
_INT_RE = re.compile(r'[+-]?\d+')


def parse_steps(text):
    """[(n, values or None, valid)] for every STEP line. A valid line is 'STEPn: <calc> = <integer>'.
    values = integers after the first '=' (terms separated by '+'); None where a term is not an integer."""
    out = []
    for line in text.splitlines():
        m = _STEP_RE.match(line)
        if not m:
            continue
        segs = m.group(2).split('=')
        if len(segs) < 2:
            out.append((int(m.group(1)), None, False))
            continue
        vals = []
        for seg in segs[1:]:
            for term in seg.split(' + '):
                term = term.strip()
                vals.append(int(term) if _INT_RE.fullmatch(term) else None)
        valid = bool(segs[0].strip()) and _INT_RE.fullmatch(segs[-1].strip()) is not None
        out.append((int(m.group(1)), vals, valid))
    return out


def scratchpad_ok(text):
    """At least one STEP line, every STEP line valid, numbered 1..n in order, all before the FINAL line."""
    steps = parse_steps(text)
    if not steps or not all(v for _, _, v in steps) or [n for n, _, _ in steps] != list(range(1, len(steps) + 1)):
        return False
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return not any(_STEP_RE.match(l) for l in lines[-1:])


def process_fraction(text, row):
    """Fraction of expected intermediate integers (partial products + step results) reproduced at the
    same STEP index and position. No numeric distance: an item is either exactly right or wrong."""
    expected = expected_items(row)
    got = {}
    for n, vals, _ in parse_steps(text):
        got.setdefault(n, vals or [])
    total = sum(len(v) for v in expected)
    hit = sum(1 for i, vals in enumerate(expected, 1) for j, v in enumerate(vals)
              if j < len(got.get(i, [])) and got[i][j] == v)
    return hit / total


def algorithmic_components(text, row):
    """(final_correct, format, scratchpad, process) for one completion; all 0 if the FINAL format is invalid."""
    check_train_row(row)
    pred = parse_answer(text)
    if pred == INVALID:
        return 0.0, 0.0, 0.0, 0.0
    return (W_FINAL if pred == int(row['answer']) else 0.0, W_FORMAT,
            W_SCRATCH if scratchpad_ok(text) else 0.0, W_PROCESS * process_fraction(text, row))


def algorithmic_reward_value(text, row):
    return sum(algorithmic_components(text, row))


# ------------------------------------------------------------------------------------- TRL reward functions
def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def _rows(kwargs, n):
    ids, exprs, answers = kwargs.get('row_id'), kwargs.get('expression'), kwargs.get('answer')
    if ids is None or exprs is None or answers is None:
        raise ValueError('algorithmic_v1 needs dataset columns row_id, expression and answer')
    rows = [{'id': i, 'expression': e, 'answer': a} for i, e, a in zip(ids, exprs, answers)]
    if len(rows) != n:
        raise ValueError('reward columns and completions differ in length')
    return rows


def _component(k):
    def fn(completions, **kwargs):
        texts = _texts(completions)
        return [algorithmic_components(t, r)[k] for t, r in zip(texts, _rows(kwargs, len(texts)))]
    return fn


alg_final_correct = _component(0)
alg_format = _component(1)
alg_scratchpad = _component(2)
alg_process = _component(3)
alg_final_correct.__name__, alg_format.__name__ = 'alg_final_correct', 'alg_format'
alg_scratchpad.__name__, alg_process.__name__ = 'alg_scratchpad', 'alg_process'
ALGORITHMIC_V1 = [alg_final_correct, alg_format, alg_scratchpad, alg_process]  # TRL sums these = total

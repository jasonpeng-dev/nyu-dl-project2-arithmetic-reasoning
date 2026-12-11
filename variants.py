"""TRAINING-side variant registries: reward functions and training-data strategies.

Prompts live in prompts.py. The inference path (inference.py) never imports this module, so no
training reward or label can reach validation/test inference.

Rules every variant must respect (project2.pdf):
  * Rewards may compare the parsed model answer with the provided TRAINING label (that is RLVR).
    They run only inside GRPO training, never at inference.
  * Sampling strategies may only filter / reorder / repeat rows of train.csv. They must not create
    new labeled examples and must not touch validation or test data. Callers check this with
    exp_utils.check_strategy_rows.
"""
import math
import random

from reward import INVALID, arithmetic_reward, parse_answer
from scratchpad import ALGORITHMIC_V1

LEVELS = ('easy', 'medium', 'hard')


def _texts(completions):
    # Conversational TRL datasets yield list-of-message completions.
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


# --------------------------------------------------------------------------------------------
# shaped_v1: exact answer 1.0; invalid format 0.0; valid but wrong 0.10 + 0.30 * closeness, where
#   closeness = exp(-|pred - gold| / max(5, 0.1 * |gold|))  is in (0, 1) for any wrong integer.
# So every wrong answer gets a reward in [0.10, 0.40), far below the 1.0 for an exact answer. Wrong
# answers that are closer to the label score higher, so groups where all answers are wrong still
# produce different rewards. `gold` is the train.csv label; the parser limits predictions to 6 digits.
# --------------------------------------------------------------------------------------------
SHAPED_FORMAT = 0.10
SHAPED_CLOSENESS_MAX = 0.30


def shaped_v1_components(text, gold):
    """(correct, format, closeness) parts of the shaped_v1 reward for one completion."""
    gold = int(gold)
    pred = parse_answer(text)
    if pred == INVALID:
        return 0.0, 0.0, 0.0
    if pred == gold:
        return 1.0, 0.0, 0.0
    scale = max(5.0, 0.10 * abs(gold))
    closeness = math.exp(-abs(pred - gold) / scale)
    if not math.isfinite(closeness):
        closeness = 0.0
    return 0.0, SHAPED_FORMAT, SHAPED_CLOSENESS_MAX * min(closeness, 1.0)


def shaped_v1_reward(completions, answer, **kwargs):
    """Total shaped_v1 reward (reference implementation; equals the sum of the three components)."""
    return [sum(shaped_v1_components(t, a)) for t, a in zip(_texts(completions), answer)]


# The three components are passed to TRL as separate reward functions (summed with weight 1), so TRL
# logs each one (rewards/<name>/mean, /std). Their sum, `reward`, is exactly shaped_v1_reward, and the
# group advantage is computed on that sum.
def shaped_v1_correct(completions, answer, **kwargs):
    return [shaped_v1_components(t, a)[0] for t, a in zip(_texts(completions), answer)]


def shaped_v1_format(completions, answer, **kwargs):
    return [shaped_v1_components(t, a)[1] for t, a in zip(_texts(completions), answer)]


def shaped_v1_closeness(completions, answer, **kwargs):
    return [shaped_v1_components(t, a)[2] for t, a in zip(_texts(completions), answer)]


# Value: one reward function, or a list of functions whose rewards TRL sums.
# Signature (TRL convention): fn(completions, answer, **kwargs) -> list[float]
REWARDS = {
    'official': arithmetic_reward,  # 1.0 correct, 0.1 valid-format-but-wrong, 0.0 invalid
    'shaped_v1': [shaped_v1_correct, shaped_v1_format, shaped_v1_closeness],
    # Final01: final exact (1.00) + valid FINAL (0.02) + scratchpad structure (0.03) + 0.35 * exact intermediate
    # integers vs the canonical train trace. No numeric closeness. Needs dataset columns row_id/expression/answer.
    'algorithmic_v1': ALGORITHMIC_V1,
}


# --------------------------------------------------------------------------------------------
# Training-data strategies for experiment.py.  Signature: fn(rows, cfg) -> (rows, shuffle)
# --------------------------------------------------------------------------------------------
def sampling_official(rows, cfg):
    """All 1,800 training rows; the trainer's RepeatSampler shuffles them using cfg.seed."""
    return rows, True


SAMPLING = {
    'official': sampling_official,
}


def _quotas(weights, n):
    """Split n slots by weight, using the largest remainder so the counts sum exactly to n."""
    raw = {lvl: weights.get(lvl, 0.0) * n for lvl in LEVELS}
    q = {lvl: int(math.floor(v)) for lvl, v in raw.items()}
    for lvl in sorted(LEVELS, key=lambda l: raw[l] - q[l], reverse=True)[:n - sum(q.values())]:
        q[lvl] += 1
    return q


def weighted_curriculum(rows, stages, prompts_per_step, seed):
    """Ordered training prompts for a staged, difficulty-weighted curriculum (used by max01.py).

    stages: [{'name', 'steps', 'weights': {'easy': w, 'medium': w, 'hard': w}}, ...]
    Each stage gets steps * prompts_per_step prompts, with exact per-difficulty quotas, randomly
    interleaved. Each difficulty pool is a seeded permutation of the existing train.csv rows, used in
    order and reshuffled only when it runs out, so rows repeat as little as possible.
    The trainer must consume the result in order (shuffle_dataset=False).
    Returns (ordered_rows, per_stage_report). No new rows are ever created.
    """
    rng = random.Random(seed)
    pools = {lvl: [r for r in rows if r['difficulty'] == lvl] for lvl in LEVELS}
    for lvl in LEVELS:
        rng.shuffle(pools[lvl])
    cursor = {lvl: 0 for lvl in LEVELS}

    def take(lvl):
        if not pools[lvl]:
            raise ValueError(f'no training rows with difficulty {lvl!r}')
        if cursor[lvl] == len(pools[lvl]):
            rng.shuffle(pools[lvl])
            cursor[lvl] = 0
        cursor[lvl] += 1
        return pools[lvl][cursor[lvl] - 1]

    ordered, report, first_step = [], [], 1
    for st in stages:
        n = st['steps'] * prompts_per_step
        quota = _quotas(st['weights'], n)
        slots = [lvl for lvl in LEVELS for _ in range(quota[lvl])]
        rng.shuffle(slots)
        stage_rows = [take(lvl) for lvl in slots]
        ordered += stage_rows
        report.append({'name': st['name'], 'steps': st['steps'], 'first_step': first_step,
                       'last_step': first_step + st['steps'] - 1, 'prompts': n, 'weights': st['weights'],
                       'counts': {lvl: sum(r['difficulty'] == lvl for r in stage_rows) for lvl in LEVELS},
                       'unique_rows': len({r['id'] for r in stage_rows})})
        first_step += st['steps']
    return ordered, report

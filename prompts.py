"""Fixed prompt templates. Used for BOTH training and inference.

Rules (project2.pdf): a prompt depends only on the expression text, never on the row id or the
difficulty label, and every validation/test row uses exactly the same template.
This module has no training code, so the inference path (inference.py) can import it without importing
any training reward.
"""
from reward import messages


def messages_max01(expression):
    return [{'role': 'user', 'content': (
        f'Evaluate the integer arithmetic expression exactly: {expression}\n'
        'Use standard order of operations (multiplication before addition and subtraction) and respect '
        'parentheses. Compute carefully. Keep any reasoning concise. '
        'The final non-empty line must be exactly:\n'
        'FINAL: <integer>')}]


def messages_final01(expression):
    return [{'role': 'user', 'content': (
        'Evaluate the integer arithmetic expression exactly.\n'
        'You must show a scratchpad before the final answer.\n'
        'Follow these rules:\n'
        '1. Evaluate parentheses first.\n'
        '2. Apply multiplication before addition or subtraction.\n'
        '3. For multi-digit multiplication, decompose a factor by place value and show the partial products.\n'
        '4. Write each calculation on its own line as STEP1: ..., STEP2: ..., each ending with = <integer>.\n'
        '5. Check every intermediate result.\n'
        'The final non-empty line must be exactly:\n'
        'FINAL: <integer>\n'
        '\n'
        f'Expression: {expression}')}]


PROMPTS = {
    'official': messages,        # starter prompt (reward.py), unchanged
    'max01': messages_max01,
    'final01': messages_final01,  # same text for every row; only the expression is substituted
}

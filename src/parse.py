"""parse.py - pulls the answer out of the model's raw output and grades it.

parse_answer(task, raw) -> (answer_or_None, parseable_bool)
is_correct(item, raw)   -> True only if parseable AND exact match with item["answer"]

Rules (strict on purpose, so "wrong answer" is separable from "wrong format"):
  - only the FIRST non-empty line of the output counts (base models keep writing)
  - \\boxed{...} is accepted too (in case a model writes it by itself)
  - anything else -> (None, False), and counts as wrong
"""
import re

_BOXED = re.compile(r"\\boxed\{\s*([^{}]*?)\s*\}")


def _first_line(raw):
    raw = raw.strip()
    if not raw:
        return ""
    return raw.split("\n")[0].strip()


def parse_answer(task, raw):
    if raw is None:
        return None, False
    first = _first_line(raw)
    m = _BOXED.search(first)
    if m:
        first = m.group(1).strip()
    if not first:
        return None, False

    if task == "operator_function":
        return (first, True) if re.fullmatch(r"-?\d+", first) else (None, False)

    if task == "noun_class_agreement":
        m = re.fullmatch(r"(yes|no)\.?", first, re.I)
        return (m.group(1).capitalize(), True) if m else (None, False)

    # letter tasks: position_shift, symbol_substitution
    if re.fullmatch(r"[A-Za-z](\s*[A-Za-z])*", first):
        return " ".join(re.findall(r"[A-Za-z]", first)), True
    return None, False


def is_correct(item, raw):
    ans, ok = parse_answer(item["task"], raw)
    return ok and ans == item["answer"]

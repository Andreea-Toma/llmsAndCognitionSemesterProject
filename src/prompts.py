"""prompts.py - builds the prompt text for one item in one condition.

Item format (one JSON object per line in all_items.jsonl / paper_items.jsonl):
  item_id, task, difficulty, input, answer, rule_id, rule_text, demos
  demos = [{"input": ..., "output": ...}, ...]   (own demos for each item)

Conditions: rules | examples | combined | examples_fmt | zero_shot
  rules         = rule in words + format hint + problem
  examples      = ONLY solved pairs, then "<input> ->"  (no instruction at all)
  combined      = rule + format hint + pairs + problem
  examples_fmt  = pairs + format hint (NO rule) + "<input> ->"
  zero_shot     = format hint + the problem only (NO rule, NO examples)

Every prompt of a condition ends at the same spot:
  rules / combined / zero_shot -> "Answer:"
  examples / examples_fmt   -> "<input> →"
"""
import json

CONDITIONS = ["rules", "examples", "combined", "examples_fmt", "zero_shot"]

HINT = {
    "position_shift": "Answer with the transformed letters only.",
    "symbol_substitution": "Answer with the transformed letters only.",
    "operator_function": "Answer with one integer.",
    "noun_class_agreement": "Answer with Yes or No.",
}


def load_items(path):
    """Read a .jsonl file -> list of item dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(item, condition):
    demos = "\n".join(f"{d['input']} → {d['output']}" for d in item["demos"])
    hint = HINT[item["task"]]
    problem = f"Problem: {item['input']}\nAnswer:"
    plain = f"{item['input']} →"
    if condition == "rules":
        return f"{item['rule_text']} {hint}\n\n{problem}"
    if condition == "examples":
        return f"{demos}\n\n{plain}"
    if condition == "combined":
        return f"{item['rule_text']} {hint}\n\nExamples:\n{demos}\n\n{problem}"
    if condition == "examples_fmt":
        return f"{demos}\n\n{hint}\n\n{plain}"
    if condition == "zero_shot":
        return f"{hint}\n\n{problem}"
    raise ValueError(f"unknown condition: {condition}")

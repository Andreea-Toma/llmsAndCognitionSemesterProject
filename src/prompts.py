HINT = {"position_shift": "Answer with the transformed letters only.",
        "symbol_substitution": "Answer with the transformed letters only.",
        "operator_function": "Answer with one integer.",
        "noun_class_agreement": "Answer with Yes or No."}

CONDITIONS = ["rules", "examples", "combined", "examples_fmt"]


def build_prompt(item, condition):
    demos = "\n".join(f"{d['input']} → {d['output']}" for d in item["demos"])
    hint = HINT[item["task"]]
    problem = f"Problem: {item['input']}\nAnswer:"
    plain = f"{item['input']} →"
    if condition == "rules":        return f"{item['rule_text']} {hint}\n\n{problem}"
    if condition == "examples":     return f"{demos}\n\n{plain}"
    if condition == "combined":     return f"{item['rule_text']} {hint}\n\nExamples:\n{demos}\n\n{problem}"
    if condition == "examples_fmt": return f"{demos}\n\n{hint}\n\n{plain}"
    raise ValueError(condition)
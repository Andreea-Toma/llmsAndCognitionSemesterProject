import re

def parse_answer(task, raw):
    if raw is None:
        return None, False
    first = raw.strip().split("\n")[0].strip()
    if task == "operator_function":
        return (first, True) if re.fullmatch(r"-?\d+", first) else (None, False)
    if task == "noun_class_agreement":
        m = re.fullmatch(r"(yes|no)\.?", first, re.I)
        return (m.group(1).capitalize(), True) if m else (None, False)
    if re.fullmatch(r"[A-Za-z](\s*[A-Za-z])*", first):
        return " ".join(re.findall(r"[A-Za-z]", first)), True
    return None, False


def is_correct(item, raw):
    ans, ok = parse_answer(item["task"], raw)
    return ok and ans == item["answer"]
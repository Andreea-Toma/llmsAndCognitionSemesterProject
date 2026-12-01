"""Runner: reads items, builds prompts per condition, generates with one model,
writes one Results JSONL line per item (resumable), saves hidden states for a subset.

Run from the repo root:
    python -m src.runner --model Qwen/Qwen2.5-3B-Instruct --tuning instruct \
        --items data/items/all_items.jsonl --limit-per-cell 20 --hs-per-cell 10

Output layout (under --out-dir):
    raw/<model>__<task>__<condition>.jsonl
    hidden_states/<model>__<task>__<condition>/<first_item_id>.npy (+ .json with item ids)
"""

#   What it does
#    It reads the items file and builds the prompt for each condition with build_prompt.
#    It generates greedily with a 30-token cap and stops at the first newline.
#    It writes one Results line per item to raw/<model>__<task>__<condition>.jsonl, with the fields from your schema.
#    It skips items already done, so you can re-run it after a crash.
#    For Noun Class it also adds yes_logit, no_logit, label_pred and label_correct (the label scoring from your plan).
#    It saves hidden states (float16, last prompt token, all layers) for the first N items per task and difficulty, as .npy chunks plus a .json listing the item ids.
#    If a batch runs out of memory, it falls back to one prompt at a time.

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.parse import is_correct, parse_answer
from src.prompts import CONDITIONS, build_prompt


def read_items(path, tasks, limit_per_cell):
    cells = {}
    with open(path) as f:
        for line in f:
            it = json.loads(line)
            if tasks and it["task"] not in tasks:
                continue
            cells.setdefault((it["task"], it["difficulty"]), []).append(it)
    items = []
    for cell_items in cells.values():
        if limit_per_cell and limit_per_cell < len(cell_items):
            step = len(cell_items) / limit_per_cell
            cell_items = [cell_items[int(i * step)] for i in range(limit_per_cell)]
        items += cell_items
    return items


def done_ids(path):
    if not path.exists():
        return set()
    ids = set()
    with open(path) as f:
        for line in f:
            try:
                ids.add(json.loads(line)["item_id"])
            except json.JSONDecodeError:  # half-written last line after a crash
                pass
    return ids


def yes_no_ids(tok):
    ids = {}
    for word in ("Yes", "No"):
        ids[word] = sorted({tok.encode(v, add_special_tokens=False)[0] for v in (word, " " + word)})
    return ids


def generate_batch(model, tok, prompts, max_new, want_hs):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            stop_strings=["\n"],
            tokenizer=tok,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            output_hidden_states=want_hs,
        )
    n_prompt = enc["input_ids"].shape[1]
    gen = out.sequences[:, n_prompt:]
    res = []
    for i in range(len(prompts)):
        text = tok.decode(gen[i], skip_special_tokens=True)
        res.append({
            "prompt_tokens": int(enc["attention_mask"][i].sum()),
            "gen_tokens": int((gen[i] != tok.pad_token_id).sum()),
            "full_text": text,
            "first_logits": out.scores[0][i].float().cpu(),
        })
    hs = None
    if want_hs:  # hidden_states[0] = prompt step; last position = last prompt token (left padding)
        hs = torch.stack([h[:, -1, :] for h in out.hidden_states[0]], dim=1)
        hs = hs.to(torch.float16).cpu().numpy()  # [batch, layers+1, hidden]
    return res, hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tuning", required=True, choices=["base", "instruct"])
    ap.add_argument("--items", default="data/items/all_items.jsonl")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--limit-per-cell", type=int, default=0, help="0 = all items; else first N per task x difficulty")
    ap.add_argument("--hs-per-cell", type=int, default=0, help="save hidden states for first N items per task x difficulty")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--hs-batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=30)
    args = ap.parse_args()

    short = args.model.split("/")[-1]
    out = Path(args.out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "hidden_states").mkdir(parents=True, exist_ok=True)

    items = read_items(args.items, args.tasks, args.limit_per_cell)
    hs_cells, hs_set = Counter(), set()
    for it in items:
        cell = (it["task"], it["difficulty"])
        if hs_cells[cell] < args.hs_per_cell:
            hs_set.add(it["item_id"])
            hs_cells[cell] += 1
    print(f"{len(items)} items, {len(hs_set)} with hidden states")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    yn = yes_no_ids(tok)

    tasks = args.tasks or sorted({it["task"] for it in items})
    for task in tasks:
        for cond in args.conditions:
            stem = f"{short}__{task}__{cond}"
            path = out / "raw" / f"{stem}.jsonl"
            done = done_ids(path)
            todo = [it for it in items if it["task"] == task and it["item_id"] not in done]
            if not todo:
                continue
            prompts = {it["item_id"]: build_prompt(it, cond) for it in todo}
            groups = [
                ([it for it in todo if it["item_id"] in hs_set], args.hs_batch_size, True),
                ([it for it in todo if it["item_id"] not in hs_set], args.batch_size, False),
            ]
            t0, n = time.time(), 0
            for group, bs, want_hs in groups:
                group = sorted(group, key=lambda it: len(prompts[it["item_id"]]))
                for k in range(0, len(group), bs):
                    batch = group[k:k + bs]
                    ps = [prompts[it["item_id"]] for it in batch]
                    try:
                        res, hs = generate_batch(model, tok, ps, args.max_new_tokens, want_hs)
                    except torch.cuda.OutOfMemoryError:  # fall back to one prompt at a time
                        torch.cuda.empty_cache()
                        res, hs_parts = [], []
                        for p in ps:
                            r, h = generate_batch(model, tok, [p], args.max_new_tokens, want_hs)
                            res += r
                            if want_hs:
                                hs_parts.append(h)
                        hs = np.concatenate(hs_parts) if want_hs else None
                        torch.cuda.empty_cache()

                    if want_hs:  # write hidden states before results, so resume stays consistent
                        hdir = out / "hidden_states" / stem
                        hdir.mkdir(exist_ok=True)
                        name = batch[0]["item_id"]
                        np.save(hdir / f"{name}.npy", hs)
                        (hdir / f"{name}.json").write_text(json.dumps([it["item_id"] for it in batch]))

                    with open(path, "a") as f:
                        for it, r in zip(batch, res):
                            raw = r["full_text"].split("\n")[0]
                            extracted, parseable = parse_answer(task, raw)
                            row = {
                                "item_id": it["item_id"], "model": args.model, "tuning": args.tuning,
                                "condition": cond, "template_id": f"{cond}_v1",
                                "task": task, "difficulty": it["difficulty"], "rule_id": it["rule_id"],
                                "prompt_tokens": r["prompt_tokens"], "gen_tokens": r["gen_tokens"],
                                "truncated": r["gen_tokens"] >= args.max_new_tokens and "\n" not in r["full_text"],
                                "raw_output": raw, "extracted": extracted, "parseable": parseable,
                                "correct": is_correct(it, raw),
                            }
                            if task == "noun_class_agreement":  # label scoring: compare Yes/No logits
                                lg = r["first_logits"]
                                y = max(lg[i].item() for i in yn["Yes"])
                                no = max(lg[i].item() for i in yn["No"])
                                row.update({"yes_logit": y, "no_logit": no,
                                            "label_pred": "Yes" if y > no else "No",
                                            "label_correct": ("Yes" if y > no else "No") == it["answer"]})
                            f.write(json.dumps(row) + "\n")
                    n += len(batch)
            print(f"{stem}: {n} items in {time.time() - t0:.0f}s ({(time.time() - t0) / max(n, 1):.2f}s/item)", flush=True)


if __name__ == "__main__":
    main()
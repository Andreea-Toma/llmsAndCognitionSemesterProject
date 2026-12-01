# Rules vs Examples: In-Context Learning in Small LLMs

Small-scale reproduction of "LLMs Learn Better In-Context from Rules than from Examples" (Fu et al.).

Team: Andreea Toma (runner / experiments), Sara-Maria Moldovan (tasks / prompts / parser), Alexa Dumitrache (interpretability / analysis).

## Structure
- `data/items/`: test items (JSONL), from Sara
- `src/prompts.py`, `src/parse.py`: prompt building and answer parsing (Sara)
- `src/runner.py`: model runs and hidden-state saving (Andreea)
- `src/probes.py`: linear probes and logit lens (Alexa)
- `results/raw/`: one JSONL per model, task and condition
- `results/hidden_states/`: float16 .npy files (not in git)

## Setup decisions
- Raw prompts (no chat template), greedy decoding, max 30 new tokens, stop at first newline
- Hidden states: last prompt token, all layers, float16
- Seed: 2026

Parts adapted from https://github.com/tinlaboratory/rules-vs-examples

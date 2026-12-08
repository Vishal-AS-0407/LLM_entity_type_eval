# Outputs of the two language models

Everything the language models returned, so that every score can be recomputed without calling a model.

## `qwen3.8-27b/`: the main model

One folder per benchmark, one pair of files per prompt condition.

| Folder | Files (conditions) |
|---|---|
| `scierc/` | `main`, `main_rep1`, `main_rep2` (three runs of the main prompt), `no_schema`, `names_only`, `full_schema`, `restricted` (three types removed), `enum_no_schema`, `enum_full_schema` (allowed label list in the output format) |
| `docred/` | `main`, `no_schema`, `full_schema` |
| `genia/` | `main`, `cellline` (the extra paragraph on the cell line convention) |
| `crossner/` | `ai`, `literature`, `music`, `politics`, `science` |

- `<condition>.jsonl`: one line per document or sentence, with its id and the parsed reply (entity strings and types).
- `<condition>.raw.jsonl`: the request log. For every request: the unit id, the attempt number, the outcome, the finish reason, the token limit and the token counts. Serving details and reasoning text were removed; no line holds a model reply.

## `gpt-oss-120b_resent/`: second model replies sent again

Most of the second model's replies are in `data/results/` (see `data/README.md`). This folder holds only the units that were sent again:

| Folder | What it holds |
|---|---|
| `g1/` | SciERC, DocRED and CrossNER units whose first reply was empty, sent once more |
| `g2/` | The SciERC allowed label run with the full schema, units sent again |
| `g3/` | The DocRED schema ablation for the documents after the first 250 |

`paper/analysis/paper_numbers.py` reads these together with `data/results/`. The checks in `paper/analysis/check_round3_resent.py` score the same margins with these replies counted as empty instead.

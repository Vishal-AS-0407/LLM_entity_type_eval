# Data

| Folder | What it holds |
|---|---|
| `raw/`, `processed/` | Empty in the repository. `python tools/get_data.py` downloads SciERC and DocRED into `raw/`; GENIA and CrossNER go to the Hugging Face cache. We do not redistribute the benchmarks. |
| `results/` | The second model's replies and the outputs of every trained extractor, plus the summary files of earlier analysis steps. |

## `results/`

| Path | What it holds |
|---|---|
| `scierc/extractions_gpt-oss-120b-medium*.json` | Second model on SciERC, main prompt: three runs (no suffix, `_rep1`, `_rep2`). `extractions.json` is the same file as the first run, under the name the older scripts read. |
| `scierc/extractions_gpt-oss-120b-low.json`, `extractions_llama-3.1-8b-instruct-none.json` | Smaller settings used in the model scale check |
| `scierc/prompt_abl_*.jsonl`, `v7_prompt_abl_restricted_*.jsonl`, `constrained_*.jsonl` | Second model under the SciERC schema conditions: no schema (`generic_ner`), names only (`minimal_schema`), full schema (`schema_aligned`), three types removed (`restricted`), and the allowed label runs (`constrained_*`) |
| `scierc/preds_*`, `r2b_preds_*`, `v7_preds_*` | Trained extractor outputs, one file per extractor and confidence threshold (GLiNER-large, GLiNER2, NuNER Zero, spaCy, GoLLIE-7B). `typed` files keep the predicted type; `described` files gave the extractor the type definitions |
| `docred/` | Second model on DocRED (`extractions.json`, the schema ablation in `prompt_abl_*.jsonl`) and the trained extractors' outputs |
| `genia/` | Second model on GENIA (`llm_cache_gpt-oss-120b-medium.jsonl`, the cell line paragraph run in `v7_llm_cache_cellline_*`) and the trained extractors' outputs |
| `crossner_multidomain/` | Second model replies per domain (`llm_cache_<domain>_gpt-oss-120b.jsonl`) and the trained extractors' outputs per domain and threshold |
| `v7_*.json`, `v8_*.json`, `v9_*.json`, `*_log.json` | Summaries written by the scripts in `scripts/scoring/` and `scripts/trained_extractors/` during earlier analysis steps. The article's numbers do not come from these files; they come from `paper/analysis/paper_numbers.py`. |

File names follow the script that wrote them; the docstring of that script (see `scripts/README.md`) describes the format.

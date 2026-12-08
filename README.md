# Type names in the prompt drive how well large language models label the entities they extract

This repository holds the prompts, the outputs of every system, the scoring code and the analysis scripts behind the article

> Vishal A S, Nandini Kuppala, Sarvesh Kannan and Keerthika T. *Type names in the prompt drive how well large language models label the entities they extract.* Submitted to Scientific Reports.

The study asks what the target schema in a prompt adds when a large language model extracts typed entities. It splits the usual single score into **detection** (finding a mention, type ignored) and **conformance** (finding it and giving it the right schema type). Two open weight models, Qwen3.8-27B (main model, 4-bit weights) and gpt-oss-120b (second model), are compared across ways of giving the schema and against trained zero shot extractors, on SciERC, DocRED, GENIA (JNLPBA) and five CrossNER domains.

Every number in the article can be recomputed on an ordinary computer **without calling any model**.

## Layout

```
prompts/        every prompt, word for word, one file per experiment
outputs/        the main model's replies (qwen3.8-27b/) and the second model's replies that were sent again
data/results/   the second model's other replies and the outputs of every trained extractor
analysis/       the scorer (analysis/tools/consolidate.py) and earlier analysis steps
paper/          the scripts that compute every number, table and figure of the article
scripts/        the code that ran the models and the trained extractors, grouped by what it does
tools/          download the benchmarks; export the prompts
docs/           PAPER_MAP.md: which files are behind each table and figure
```

Every folder has its own `README.md` that lists its files and what each one does.

## Where to start

| If you want to | Go to |
|---|---|
| Check a number in the article | `paper/analysis/NUMBERS.md`, then `paper/analysis/paper_numbers.py` |
| See which files are behind a table or figure | `docs/PAPER_MAP.md` |
| Read the exact prompts | `prompts/README.md` |
| See how a prediction is matched and scored | `analysis/tools/consolidate.py` (the protocol is in its docstring) |
| Look at what a model returned | `outputs/README.md` and `data/README.md` |
| Rerun a model or a trained extractor | `scripts/README.md` |

## Contents in more detail

| Path | What it holds |
|---|---|
| `prompts/` | Every prompt, word for word, one file per experiment. Start with `prompts/README.md`. |
| `outputs/qwen3.8-27b/` | The main model's replies: one folder per benchmark, one file per prompt condition (`main`, `main_rep1`, `main_rep2`, `no_schema`, `names_only`, `full_schema`, `restricted`, `enum_no_schema`, `enum_full_schema`, `cellline`, and the five CrossNER domains). `*.jsonl` holds the parsed reply of each unit; `*.raw.jsonl` is the request log (attempt, outcome, finish reason, token limit and token counts for every request). |
| `outputs/gpt-oss-120b_resent/` | Second model replies that were sent once more because the first reply was empty (`g1`, `g2`), and the DocRED schema ablation replies for the documents after the first 250 (`g3`). `paper_numbers.py` reads them together with `data/results/`. |
| `data/results/` | The second model's replies and the outputs of every trained extractor (GLiNER-large v2.1, GLiNER2 base, NuNER Zero, GoLLIE-7B, spaCy `en_core_web_lg`), plus summary files of earlier analysis steps. |
| `analysis/tools/consolidate.py` | The scorer: alignment, matching and the label map used for every system. |
| `paper/analysis/paper_numbers.py` | Computes every number printed in the article and the supplement from the files above, and writes `numbers.json`. `make_numbers_md.py` turns it into the readable `NUMBERS.md`. Both files are included as computed. |
| `paper/analysis/check_round3.py`, `check_round3_resent.py`, `check_round3_clean.py` | Further checks cited in the Methods: missed GENIA cell\_line mentions with a shorter prediction inside, gold strings with more than one type, the GENIA block bootstrap, the second model's margins with its re-sent replies scored as empty, and the main model's margins on the units that needed no second request. Their output is `ROUND3_CHECKS.md`. |
| `paper/tables/`, `paper/figures/` | The scripts that build every table and figure of the article from `numbers.json`. No number is typed by hand. |
| `scripts/` | `common/` (shared loaders and settings, including `modules/`, `baselines/`, `evaluation/`), `language_models/`, `trained_extractors/`, `benchmarks/` and `scoring/`. See `scripts/README.md`. |
| `tools/get_data.py` | Downloads the four benchmarks at the exact versions we scored and checks their hashes. |
| `SHA256SUMS` | Checksums of every file in the repository. |

## Reproducing the numbers

Tested with Python 3.13 on Linux.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Benchmarks: SciERC and DocRED into data/raw/, GENIA and CrossNER into the
#    Hugging Face cache. Needs internet once.
python tools/get_data.py

# 2. Every number of the article (no model is called; 5,000 bootstrap resamples, seed 42).
python paper/analysis/paper_numbers.py
python paper/analysis/make_numbers_md.py
python paper/analysis/check_round3.py && python paper/analysis/check_round3_resent.py && python paper/analysis/check_round3_clean.py

# 3. Tables (LaTeX, written to paper/tables/tables/) and figures (paper/figures/output/).
python paper/tables/make_tables.py
python paper/tables/make_supp_tables.py
python paper/tables/make_supp_note.py
python paper/figures/fig_workflow.py
python paper/figures/fig_schema_effect.py
python paper/figures/fig_margins.py
```

`paper_numbers.py --nboot 500` is much faster; intervals and P values then differ slightly from the article. We checked that a run from this repository reproduces the included `numbers.json` exactly.

## The scoring protocol in brief

The full protocol is in the article (Methods) and in the docstring of `analysis/tools/consolidate.py`.

- **Unit of scoring:** a document (SciERC, DocRED) or a sentence (GENIA, CrossNER).
- **Repeated mentions:** within a unit, gold and predicted mentions are reduced to distinct strings (lower case), for every system alike.
- **Matching:** greedy one to one alignment of strings, in the order the system returned them, under exact, fuzzy (similarity ratio of at least 80) or lenient (one string contains the other) matching.
- **Conformance:** an aligned pair counts only if the types agree after the same label map is applied to gold and predictions.
- **Trained extractors:** each is taken at the confidence threshold that gives its best score, chosen separately for each score.
- **Intervals:** paired bootstrap over units, 5,000 resamples, seed 42; Bonferroni correction over the 29 tests of each model.

## Model settings

- Main model weights: the 4-bit GGUF release of Qwen3.8-27B by Unsloth, https://huggingface.co/unsloth/Qwen3.8-27B-GGUF (base model https://huggingface.co/Qwen/Qwen3.8-27B).
- Both models: temperature 0.1, JSON output mode. gpt-oss-120b at medium reasoning effort; Qwen3.8-27B in its default thinking mode, text only.
- Main model: a reply was allowed 16,384 tokens. A reply cut off at that limit was requested again with the limit doubled, up to 32,768; an empty or unreadable reply was requested again with the same request, until every unit had a usable reply. The request logs in `outputs/qwen3.8-27b/*.raw.jsonl` show every such case.
- Second model: an empty reply on SciERC, DocRED or CrossNER was sent once more (`outputs/gpt-oss-120b_resent/`); on GENIA an empty reply was kept, since many sentences have no entity.
- A new run will not give exactly the same output. Three runs of the SciERC main prompt are included for each model.

## Benchmark versions and licenses

We do not redistribute the benchmarks; `tools/get_data.py` downloads them from their public sources.

| Benchmark | Source | Version used | Split |
|---|---|---|---|
| SciERC | `nlp.cs.washington.edu/sciIE` (`sciERC_processed.tar.gz`) | `test.json`, sha256 `7424da64…` | test, 100 abstracts |
| DocRED | Hugging Face `thunlp/docred` (`dev.json.gz`) | `dev.json`, sha256 `4554f748…` | development, 998 documents |
| GENIA (JNLPBA) | Hugging Face `siddharthtumre/jnlpba-split` | revision `5020949` | test, 3,856 sentences |
| CrossNER | Hugging Face `extraordinarylab/cross-ner` | revision `ecbcb61` | validation, five domains |

An earlier revision of the CrossNER copy (`d11bf08`) spells some tags differently, for example `METRICS` instead of `METRIC`. Use the pinned revision. Each dataset keeps its own license; see its source.

## Notes on the code

- **The code is the code that produced the results.** For this release we moved the scripts into `scripts/` and changed only the lines that locate files, so that every script finds the shared code and the outputs in this layout (run them from the repository root), and we removed from the request logs the serving details that do not affect any score (time stamps, server names, error texts, reasoning text).
- `paper_numbers.py` in our working copy also compared its results with intermediate score files from our own runs; those files are not part of this release, so that comparison is left out here. The comparison with `analysis/data/consolidated.json` is kept.
- A few GoLLIE scripts set `HF_HOME` to a Windows path (`D:\hf_cache`) only when it is not already set. Some comments mention an earlier draft of the article.
- Some runner scripts report extra metrics that the article does not use; the reported numbers come only from `paper/analysis/paper_numbers.py`.

## How to cite

If you use the prompts, outputs or code, please cite the article:

> Vishal A S, Nandini Kuppala, Sarvesh Kannan and Keerthika T. *Type names in the prompt drive how well large language models label the entities they extract.* Submitted to Scientific Reports.

`CITATION.cff` holds the same reference in a form GitHub shows as "Cite this repository". The benchmarks, models and trained extractors used here should be cited from their own papers; the article's reference list gives them.

## License

- **Code:** MIT (see `LICENSE`).
- **Model outputs and scores** in `outputs/`, `data/results/`, `analysis/data/` and `paper/analysis/`: CC BY 4.0.
- **Benchmarks:** their own licenses.

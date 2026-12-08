# Where each part of the article comes from

Every number in the article is computed by `paper/analysis/paper_numbers.py` and stored in `paper/analysis/numbers.json` (readable copy: `NUMBERS.md`). The table and figure scripts only read `numbers.json`. This page lists, for each display item, the script that draws it and the stored outputs behind it.

## Main article

| Item | Drawn by | Stored outputs behind it |
|---|---|---|
| Figure 1, set up and scoring | `paper/figures/fig_workflow.py` | none (a diagram) |
| Table 1, benchmarks and label sets | `paper/tables/make_tables.py` | the benchmarks (`tools/get_data.py`) |
| Table 2, detection and conformance under each way of giving the schema | `paper/tables/make_tables.py` | main model: `outputs/qwen3.8-27b/scierc/{no_schema,names_only,full_schema}`, `outputs/qwen3.8-27b/docred/{no_schema,full_schema}`; second model: `data/results/scierc/prompt_abl_*.jsonl`, `data/results/docred/prompt_abl_*.jsonl`, `outputs/gpt-oss-120b_resent/g1`, `g3` |
| Table 3, the reduced schema | `paper/tables/make_tables.py` | `outputs/qwen3.8-27b/scierc/restricted`, `data/results/scierc/v7_prompt_abl_restricted_*.jsonl` |
| Table 4, allowed label list | `paper/tables/make_tables.py` | `outputs/qwen3.8-27b/scierc/enum_*`, `data/results/scierc/constrained_*.jsonl`, `outputs/gpt-oss-120b_resent/g2` |
| Table 5, all systems on SciERC | `paper/tables/make_tables.py` | main prompt outputs of both models and every trained extractor output in `data/results/scierc/`; token position scoring from `scripts/scoring/run_span_protocol_eval.py` |
| Figure 2, effect of the schema | `paper/figures/fig_schema_effect.py` | as Tables 2 to 4 |
| Figure 3, margins over the strongest trained extractor | `paper/figures/fig_margins.py` | main prompt outputs of both models on all four benchmarks, and the trained extractor outputs in `data/results/` |

## Supplementary Information

| Item | Drawn by |
|---|---|
| Tables S1 to S8 | `paper/tables/make_supp_tables.py` |
| Supplementary Note (prompts of the schema conditions) | `paper/tables/make_supp_note.py`, which reads the prompt texts from the scripts that sent them |

## Checks cited in the Methods

`paper/analysis/check_round3.py`, `check_round3_resent.py` and `check_round3_clean.py` write `paper/analysis/ROUND3_CHECKS.md`.

## Prompts

Every prompt is in `prompts/`, exported word for word by `tools/export_prompts.py` from the scripts that sent them (`scripts/language_models/`, `scripts/trained_extractors/run_gollie_baseline.py` and `modules/entity_extractor.py` in `scripts/common/`).

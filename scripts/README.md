# Scripts

The code that produced the outputs and the earlier analysis steps, grouped by what it does. Run every script from the repository root, for example `python scripts/scoring/run_span_protocol_eval.py`. Each script starts with a longer note on what it does and why.

To check the paper you do not need any of these: `paper/analysis/paper_numbers.py` recomputes every number from the stored outputs (see the main README).

Scripts that call a language model read the server address and key from environment variables (`OPENAI_API_KEY`, `OPEN_ROUTER_API`); no key is stored in this repository.

## `common/`: Shared code

Loaders, settings and helpers that the other scripts import. Not run on their own.

| File | What it does |
|---|---|
| `config.py` | Settings shared by the older pipeline scripts (folders, model names, keys read from environment variables only). |
| `analysis_common.py` | Loads every benchmark from disk (SciERC, DocRED, GENIA, CrossNER) and the stored outputs of every system, in one format. |
| `fix_type_canonicalisation.py` | Maps the many spellings of a type label (for example plural or lower case) to one form, separately for each benchmark. |
| `modules/` | Benchmark loaders, the language model client and the extraction prompt builder. |
| `baselines/` | Wrappers that run GLiNER and spaCy. |
| `evaluation/` | Older matching and F1 code used by the first evaluation scripts. |

## `language_models/`: Language model runs

Scripts that sent the benchmark texts to a language model and stored the replies. They need a model server and a key in an environment variable; their stored outputs are already in `outputs/` and `data/results/`, so nothing here has to be rerun to check the paper.

| File | What it does |
|---|---|
| `run_extract.py` | Main prompt on SciERC and DocRED, sent to any OpenAI-compatible server; resumable. |
| `run_prompt_ablation.py` | SciERC schema conditions (no schema, names only, full schema); holds the prompt texts. |
| `run_prompt_ablation_gptoss.py` | The same SciERC schema conditions for the second model, with bootstrap intervals. |
| `run_prompt_ablation_typed.py` | Scores the SciERC schema conditions with the type taken into account (conformance). |
| `run_r3_scierc_restricted.py` | SciERC reduced schema prompt (three of the six types removed). |
| `run_constrained_decoding_test.py` | Allowed label list sent as the structured output format; holds the JSON schema. |
| `run_constrained_rescore.py` | Rescores the allowed label runs on the documents where every condition gave output. |
| `run_docred_prompt_ablation.py` | DocRED schema conditions (no schema, full schema); holds the DocRED prompt texts. |
| `run_docred_finalize.py` | Makes the finished DocRED extraction the file that the evaluators read. |
| `run_crossner_gptoss.py` | Second model on the five CrossNER domains; resumable. |
| `run_genia_gptoss.py` | Second model on the GENIA test set; resumable. |
| `run_r4_genia_cellline.py` | GENIA run with the extra paragraph on the cell line convention; holds that paragraph. |
| `run_decoding_variance.py` | Repeats the SciERC main run to measure how much one run varies. |
| `run_model_scale_eval.py` | Scores the smaller and cheaper settings on SciERC (Llama-3.1-8B-Instruct, low reasoning effort). |
| `estimate_run_cost.py` | Estimates the time and tokens of a planned run from a small sample. |
| `fetch_model.py` | Resumable download of model weights. |

## `trained_extractors/`: Trained zero shot extractors

Scripts that ran GLiNER-large, GLiNER2, NuNER Zero, GoLLIE-7B and spaCy, swept their confidence thresholds and stored their outputs in `data/results/`.

| File | What it does |
|---|---|
| `run_gliner_eval.py` | GLiNER-large on SciERC and DocRED. |
| `run_gliner_threshold_sweep.py` | GLiNER-large threshold sweep on SciERC. |
| `run_gliner_typed_eval.py` | Scores GLiNER-large with its predicted types. |
| `run_scierc_low_thresholds.py` | Extends the SciERC threshold grids to lower values. |
| `run_crossner_gliner_sweep.py` | GLiNER-large on CrossNER, predictions cached and threshold swept. |
| `run_docred_gliner_sweep.py` | GLiNER-large threshold sweep on DocRED. |
| `run_genia_gliner_sweep.py` | GLiNER-large threshold sweep on GENIA, predictions cached. |
| `run_gliner2_baseline.py` | GLiNER2 on SciERC with a threshold sweep. |
| `run_gliner2_crossner.py` | GLiNER2 on the five CrossNER domains. |
| `run_gliner2_genia_docred.py` | GLiNER2 on GENIA and DocRED, with and without type definitions. |
| `run_gliner2_described.py` | GLiNER2 on SciERC with type definitions. |
| `run_gliner2_typed.py` | GLiNER2 rerun keeping its predicted types. |
| `run_nuner_baseline.py` | NuNER Zero on SciERC with a threshold sweep. |
| `run_gollie_baseline.py` | GoLLIE-7B on SciERC (4-bit); holds the guidelines given to it. |
| `score_gollie.py` | Scores the GoLLIE-7B outputs with the paper's scorer. |
| `run_r2_typed_baselines.py` | Recaches the extractor outputs keeping the predicted type. |
| `run_typed_thresholds_r2.py` | Typed extractor outputs at every threshold of the sweep. |

## `benchmarks/`: Benchmark loaders and first evaluations

Loaders for CrossNER and GENIA that other scripts import, together with the first evaluation runs on those benchmarks.

| File | What it does |
|---|---|
| `run_crossner_multidomain.py` | CrossNER loader and domain settings (AI, Literature, Music, Politics, Science), and the first CrossNER evaluation. |
| `run_genia_eval.py` | GENIA (JNLPBA) loader and the first GENIA evaluation. |

## `scoring/`: Scoring checks

Scripts that rescored stored outputs in other ways. Two of them feed the paper directly: `run_span_protocol_eval.py` (token position scoring, Table 5) is imported by `paper/analysis/paper_numbers.py`; the others produced the intermediate files in `data/results/` and `analysis/data/` that the paper's checks were built on.

| File | What it does |
|---|---|
| `run_span_protocol_eval.py` | Token position scoring: a prediction counts only if it starts and ends on the gold tokens (Table 5). |
| `run_protocol_fair_eval.py` | Scores every system on the same documents under exact, fuzzy and lenient matching. |
| `run_per_type_eval.py` | Precision, recall and F1 for each SciERC type. |
| `recompute_f1_conformance.py` | Detection and conformance with one label spelling rule for every benchmark. |
| `recompute_f2_dedup.py` | Repeated mentions counted once on both sides (gold and predictions). |
| `recompute_f6_span_protocol.py` | Token position scoring extended to all systems. |
| `recompute_f8_margins.py` | Every margin over the strongest extractor under one rule for choosing it. |
| `recompute_f9_detection_ci.py` | Bootstrap interval for the detection change between schema conditions. |
| `recompute_f12_per_type.py` | Per type scores computed document by document. |
| `recompute_crossner_gliner_extended.py` | GLiNER-large CrossNER sweep extended past the end of its grid. |
| `rescore_r4_symmetric.py` | Rescores the GENIA cell line run with the paper's matching rules. |
| `analysis_v7_genia_symmetric.py` | GENIA rescored with one protocol for every system. |
| `analysis_v9_crossner_conformance.py` | Conformance on the five CrossNER domains for both sides. |
| `analysis_label_geometry.py` | Describes each label set (how many types, how common the names are). |
| `analysis_contamination.py` | Checks whether scores could come from remembered benchmark annotations. |

# Analysis

The scorer used for every system, and the analysis steps that came before the final paper scripts.

| Path | What it holds |
|---|---|
| `tools/consolidate.py` | **The scorer.** Alignment of predicted and gold strings, exact, fuzzy and lenient matching, and the label map. Every score in the article goes through it. Its docstring states the full protocol. |
| `tools/ablations_unified.py` | The schema conditions, the reduced schema and the allowed label runs, scored with the article's scorer |
| `tools/ablation_minimal_ci.py` | Names only against no schema on SciERC, with paired bootstrap intervals |
| `tools/round2_analyses.py` | Further checks on stored outputs: the DocRED schema ablation under each matching rule, the GENIA cell line paragraph, type accuracy given detection by type, and others listed in its docstring |
| `tools/prompt_example_overlap.py` | Checks whether the example mentions in the prompts also occur in the test texts |
| `tools/enum_compliance.py` | Share of returned type labels that fall inside the allowed list, for each allowed label run |
| `tools/sync_data.py`, `tools/ledger.py` | Helpers from an earlier draft: copy result files into `data/` and list the numbers that draft used |
| `data/` | The JSON files these tools wrote. `consolidated.json` is compared with the paper's own computation by `paper/analysis/paper_numbers.py`. `MANIFEST.sha256` lists their checksums. |
| `figures/` | Figure scripts of an earlier draft and the shared style file. The article's figures are made by `paper/figures/`. |
| `notes/GENIA_PARTIAL.md` | A short table of missed GENIA cell line mentions that contain a shorter predicted string |

Run the tools from the repository root, for example `python analysis/tools/consolidate.py`.

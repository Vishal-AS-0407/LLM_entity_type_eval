# Paper: numbers, tables and figures

Everything printed in the article and its supplement is computed here from the stored outputs. No number is typed by hand.

| Path | What it does |
|---|---|
| `analysis/paper_numbers.py` | Computes every number of the article and the supplement and writes `analysis/numbers.json`. Calls no model. Default: 5,000 bootstrap resamples, seed 42; `--nboot 500` is faster. |
| `analysis/make_numbers_md.py` | Turns `numbers.json` into the readable `analysis/NUMBERS.md` |
| `analysis/check_round3.py`, `check_round3_resent.py`, `check_round3_clean.py` | Further checks cited in the Methods; their output is `analysis/ROUND3_CHECKS.md` |
| `tables/make_tables.py` | Tables 1 to 5 of the article (LaTeX, into `tables/tables/`) |
| `tables/make_supp_tables.py` | Supplementary Tables S1 to S8 |
| `tables/make_supp_note.py` | The Supplementary Note with the prompts of the schema conditions, read from the scripts that sent them |
| `figures/fig_workflow.py`, `fig_schema_effect.py`, `fig_margins.py` | Figures 1, 2 and 3 (into `figures/output/`); `figstyle.py` holds the shared style |

See `docs/PAPER_MAP.md` for which file feeds each table and figure. Run order: `paper_numbers.py` first, then everything else.

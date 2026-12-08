# Tools

| File | What it does |
|---|---|
| `get_data.py` | Downloads the four benchmarks at the exact versions we scored and checks their hashes. SciERC and DocRED go to `data/raw/`; GENIA and CrossNER to the Hugging Face cache. Needs internet once. |
| `export_prompts.py` | Writes the files in `prompts/` from the scripts that sent the prompts, word for word |

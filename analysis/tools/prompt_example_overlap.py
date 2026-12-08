"""Which quoted strings in the main SciERC and DocRED prompts occur in the evaluation data?

    python analysis/tools/prompt_example_overlap.py  -> data/prompt_example_overlap.json

For every quoted example in USER_PROMPT_SCIERC / the DocRED prompt (modules/entity_extractor.py),
reports whether it is a gold mention string of the evaluation split and whether it occurs in
the evaluation text, and how many documents contain it.
"""
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
import os  # noqa: E402
os.chdir(ROOT)
import analysis_common as ac  # noqa: E402
import modules.entity_extractor as EE  # noqa: E402

out = {}
for name, bench in (("scierc", ac.load_scierc("nuner", "0.01")), ("docred", ac.load_docred("spacy"))):
    prompt = "\n".join(str(v) for k, v in vars(EE).items()
                       if isinstance(v, str) and name.upper() in k and "PROMPT" in k)
    examples = sorted(set(re.findall(r'"([^"]+)"', prompt)))
    gold = {ac.norm(n) for d in bench.docs for n, _ in d.gold}
    docs = [" ".join(d.tokens).lower() for d in bench.docs]
    rows = {}
    for e in examples:
        if len(e) < 2 or e.lower() in ("entities", "name", "type", "relations", "subject", "predicate", "object"):
            continue
        n_docs = sum(e.lower() in t for t in docs)
        rows[e] = {"gold_string": ac.norm(e) in gold, "docs_containing": n_docs}
    out[name] = {"n_docs": len(docs), "examples": rows,
                 "n_examples": len(rows),
                 "n_gold": sum(r["gold_string"] for r in rows.values()),
                 "n_in_text": sum(r["docs_containing"] > 0 for r in rows.values())}
p = PAPER / "data" / "prompt_example_overlap.json"
json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
for name, v in out.items():
    print(name, "examples", v["n_examples"], "gold strings", v["n_gold"], "in text", v["n_in_text"])
    for e, r in v["examples"].items():
        if r["gold_string"] or r["docs_containing"]:
            print("   ", repr(e), r)

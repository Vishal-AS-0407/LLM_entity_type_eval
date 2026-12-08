"""Review point m1c (1 Dec 2026): the second model's main-prompt replies that came back with no entities on SciERC, DocRED
and CrossNER were sent once more. Here those units are scored as empty instead, and the margins over the strongest
extractor are recomputed. CPU only, from stored outputs. Appends a section to ROUND3_CHECKS.md.
Run from this folder:  python check_round3_resent.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # paper_numbers changes the working folder

sys.argv = sys.argv[:1]
import paper_numbers as PN  # noqa: E402

C = PN.C
GO = PN.GO
FILES = {"scierc": "g1/scierc_main.jsonl", "docred": "g1/docred_main.jsonl",
         "crossner_ai": "g1/crossner_ai.jsonl", "crossner_science": "g1/crossner_science.jsonl"}
out = ["", "## 4. Second model, main prompt: margins with the re-sent empty replies scored as empty", "",
       "| Label set | Units re-sent | Score | Margin as reported | Margin with those units empty |", "|---|---|---|---|---|"]
for ls, f in FILES.items():
    keys = [json.loads(x)["key"] for x in open(GO / f, encoding="utf-8") if x.strip()]
    S = PN.label_set(ls)
    if ls in ("scierc", "docred"):
        ids = [str(i) for i in S["ids"]]
        norm = lambda k: k  # noqa: E731
    else:
        d = ls.split("_", 1)[1]
        ids = [f"{d}:{i}" for i in range(len(S["gold"]))]
        norm = lambda k: k  # noqa: E731
    pos = {k: i for i, k in enumerate(ids)}
    hit = [pos[norm(k)] for k in keys if norm(k) in pos]
    assert len(hit) == len(keys), (ls, keys[:3], ids[:3])
    preds = [list(x) for x in PN.main_preds("gptoss", ls)[0]]
    res = {}
    for tag, P in (("as reported", preds), ("empty", [[] if i in set(hit) else p for i, p in enumerate(preds)])):
        S2 = dict(S); S2["ours"] = P; S2["llm_extra"] = {}
        r, _ = C.run_label_set(S2, PN.NB)
        res[tag] = r["margins"]
    for m in ("det_fuzzy", "conf_fuzzy"):
        a, b = res["as reported"][m], res["empty"][m]
        out.append(f"| {ls} | {len(hit)} | {m} | {a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | "
                   f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] |")
open(HERE / "ROUND3_CHECKS.md", "a", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

"""Review point m1d (1 Dec 2026): the main model's margins over the strongest trained extractor on SciERC and DocRED,
recomputed on the units whose main prompt reply needed no second request (cut off, empty or not readable as JSON).
The extractors are scored on the same units, and the strongest one is chosen again on them. CPU only, from stored
outputs. Appends a section to ROUND3_CHECKS.md.
Run from this folder:  python check_round3_clean.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # paper_numbers changes the working folder
sys.argv = sys.argv[:1]
import paper_numbers as PN  # noqa: E402

C = PN.C
BAD = ("truncated", "empty_content", "unparseable")
out = ["", "## 5. Main model, main prompt: margins on the units that needed no second request", "",
       "| Label set | Units kept | Score | Margin on all units | Margin on units kept | Strongest extractor on units kept |",
       "|---|---|---|---|---|---|"]
for ls in ("scierc", "docred"):
    S = PN.label_set(ls)
    recs = [json.loads(x) for x in open(PN.QDIR / ls / "main.raw.jsonl", encoding="utf-8") if x.strip()]
    bad = {r["key"] for r in recs if r.get("outcome") in BAD}
    if ls == "scierc":
        bad = {PN.idx_key(k) for k in bad}
        keep = [i for i in range(len(S["gold"])) if i not in bad]
    else:
        keep = [i for i, k in enumerate(S["ids"]) if k not in bad]
    preds = [list(x) for x in PN.main_preds("qwen", ls)[0]]
    res = {}
    for tag, U in (("all", list(range(len(S["gold"])))), ("kept", keep)):
        S2 = dict(S)
        S2["ids"] = [S["ids"][i] for i in U]
        S2["gold"] = [S["gold"][i] for i in U]
        S2["ours"] = [preds[i] for i in U]
        S2["llm_extra"] = {}
        S2["baselines"] = {s: {t: [v[i] for i in U] for t, v in by.items()} for s, by in S["baselines"].items()}
        r, _ = C.run_label_set(S2, PN.NB)
        res[tag] = r["margins"]
    for m in ("det_fuzzy", "conf_fuzzy"):
        a, b = res["all"][m], res["kept"][m]
        out.append(f"| {ls} | {len(keep)} of {len(S['gold'])} | {m} | {a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | "
                   f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] | {b['baseline_system']} at {b['baseline_threshold']} |")
open(HERE / "ROUND3_CHECKS.md", "a", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

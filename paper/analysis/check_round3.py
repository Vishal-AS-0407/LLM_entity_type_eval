"""Checks asked by the final blind review (1 Dec 2026). CPU only, from stored outputs; no model runs.

1. GENIA cell_line mentions missed under fuzzy matching that contain a shorter predicted string (review m10).
2. Gold strings that carry more than one type within a unit, so that collapsing keeps the first type (m12).
3. GENIA detection margins with a block bootstrap over runs of consecutive sentences (m2a), since the
   sentences of one abstract are not independent and the copy we use has no abstract identifiers.
Run from this folder:  python check_round3.py   (writes ROUND3_CHECKS.md)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # paper_numbers changes the working folder
from collections import Counter, defaultdict

import numpy as np

sys.argv = sys.argv[:1]
import paper_numbers as PN  # noqa: E402

C, ac = PN.C, PN.ac
out = ["# Checks for the final blind review (1 Dec 2026)", ""]

# 1. GENIA cell_line boundary cases
gold = PN.label_set("genia")["gold"]
out += ["## 1. Missed GENIA cell_line mentions that contain a shorter predicted string", "",
        "Main prompt, fuzzy alignment as in the scorer. A predicted string counts if it is a whole-word part of the gold "
        "string, at least three characters long and not equal to it.", "",
        "| Model | cell_line gold | missed (fuzzy) | missed with a shorter prediction inside | examples |", "|---|---|---|---|---|"]
for model, name in (("qwen", "Qwen3.8-27B"), ("gptoss", "gpt-oss-120b")):
    preds = PN.main_preds(model, "genia")[0]
    s, ex = Counter(), []
    for g, p in zip(gold, preds):
        gc, pc = C.collapse(g), C.collapse(p)
        _, _, miss = ac.match_fuzzy([ac.norm(x) for x, _ in pc], [ac.norm(x) for x, _ in gc])
        s["gold"] += sum(str(t).lower() == "cell_line" for _, t in gc)
        for j in miss:
            gs, gt = gc[j]
            if str(gt).lower() != "cell_line":
                continue
            gn = ac.norm(gs)
            s["missed"] += 1
            inside = [ac.norm(x) for x, _ in pc
                      if len(ac.norm(x)) >= 3 and ac.norm(x) != gn and re.search(r"(?<!\w)" + re.escape(ac.norm(x)) + r"(?!\w)", gn)]
            if inside:
                s["inside"] += 1
                if len(ex) < 5:
                    ex.append(f"{gs} → {inside[0]}")
    out.append(f"| {name} | {s['gold']} | {s['missed']} | {s['inside']} | {'; '.join(ex)} |")

# 2. gold strings with more than one type in a unit
out += ["", "## 2. Gold strings with more than one type within a unit (collapsing keeps the first type)", "",
        "| Label set | Distinct gold strings | With more than one type |", "|---|---|---|"]
canon = {"scierc": C.CANON_SCIERC, "docred": C.CANON_DOCRED}
for ls in ["scierc", "docred", "genia"] + [f"crossner_{d}" for d in PN.DOMAINS]:
    cf = canon.get(ls, lambda t: str(t).strip().lower())
    distinct = multi = 0
    for g in PN.label_set(ls)["gold"]:
        d = defaultdict(set)
        for x, t in g:
            d[ac.norm(x)].add(cf(t))
        distinct += len(d)
        multi += sum(len(v) > 1 for v in d.values())
    out.append(f"| {ls} | {distinct} | {multi} |")

# 3. GENIA detection margins, block bootstrap
S = PN.label_set("genia")
ext = S["baselines"]["GLiNER-large"]["0.3"]
typed = "0.3" in S["typed"].get("GLiNER-large", set())
b = PN.score(ext, S["gold"], None, None, typed)[0]["det_fuzzy"]
out += ["", "## 3. GENIA fuzzy detection margin over GLiNER-large at 0.3, resampling blocks of consecutive sentences", "",
        "Block size 1 is the bootstrap used in the paper. 5000 resamples, seed 42.", "",
        "| Model | Block size | Blocks | Difference | 95% interval | P |", "|---|---|---|---|---|---|"]
for model, name in (("qwen", "Qwen3.8-27B"), ("gptoss", "gpt-oss-120b")):
    a = PN.score(PN.main_preds(model, "genia")[0], S["gold"])[0]["det_fuzzy"]
    for k in (1, 5, 10, 20):
        idx = np.arange(len(a)) // k
        A = np.stack([a[idx == i].sum(axis=0) for i in range(idx.max() + 1)])
        B = np.stack([b[idx == i].sum(axis=0) for i in range(idx.max() + 1)])
        r = C.bootstrap_diff(A.astype(float), B.astype(float), 5000)
        out.append(f"| {name} | {k} | {len(A)} | {r['diff']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.4f} |")

# do consecutive GENIA sentences come from one abstract? (the blocks above assume the copy keeps document order)
import random  # noqa: E402
sets = [{ac.norm(x) for x, _ in g} for g in S["gold"]]
cons = sum(bool(sets[i] & sets[i + 1]) for i in range(len(sets) - 1)) / (len(sets) - 1)
random.seed(1)
pairs = [random.sample(range(len(sets)), 2) for _ in range(20000)]
rnd = sum(bool(sets[i] & sets[j]) for i, j in pairs) / len(pairs)
out += ["", f"Order check: {cons:.3f} of consecutive sentence pairs share a gold string, against {rnd:.3f} of random pairs, "
        "so the copy keeps the sentences of an abstract together."]

open(HERE / "ROUND3_CHECKS.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

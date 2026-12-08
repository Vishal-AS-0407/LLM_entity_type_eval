"""Score the GoLLIE-7B baseline under the paper's own protocol.

Symmetric deduplication is applied to every system, ours included: gold is
deduplicated to unique lowercase surfaces per document, so predictions must be
too, or a system that repeats a mention accrues unconvertible false positives.
That asymmetry is defect F2 in FIX_E1_remediation.md; this script does not
reintroduce it.

Type-aware scoring aligns names first, then requires the canonical type to agree
on aligned pairs -- the same order of operations as the shipped tables.

Output: data/results/scierc/v7_gollie_scored.json
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf_cache")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import analysis_common as ac  # noqa: E402

RESULTS = Path("data/results")
OUT = RESULTS / "scierc" / "v7_gollie_scored.json"


def canon(t):
    return "".join(ch for ch in str(t).lower() if ch.isalnum())


def dedup_named(pairs):
    """[(name, type)] -> unique by lowercase name, first occurrence wins."""
    seen, out = set(), []
    for n, t in pairs:
        k = ac.norm(n)
        if k in seen:
            continue
        seen.add(k)
        out.append((n, t))
    return out


def typed_score(pred_docs, gold_docs, mode="exact"):
    """Align on names, then require canonical type agreement."""
    tp = fp = fn = 0
    for p, g in zip(pred_docs, gold_docs):
        pn = [ac.norm(n) for n, _ in p]
        gn = [ac.norm(n) for n, _ in g]
        pt = [canon(t) for _, t in p]
        gt = [canon(t) for _, t in g]
        if not pn and not gn:
            continue
        if not pn:
            fn += len(gn); continue
        if not gn:
            fp += len(pn); continue
        m = ac.match_exact(pn, gn) if mode == "exact" else ac.match_fuzzy(pn, gn)
        pairs, up, ug = m
        for i, j in pairs:
            if pt[i] and pt[i] == gt[j]:
                tp += 1
            else:
                fp += 1
                fn += 1
        fp += len(up)
        fn += len(ug)
    return ac.prf(tp, fp, fn)


def boot_margin(a_docs, b_docs, gold_docs, mode, n=5000, seed=0):
    """Paired document bootstrap of F1(a) - F1(b). Same resample for both arms."""
    rng = random.Random(seed)
    N = len(gold_docs)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        fa = ac.score([a_docs[i] for i in idx], [gold_docs[i] for i in idx], mode)["f1"]
        fb = ac.score([b_docs[i] for i in idx], [gold_docs[i] for i in idx], mode)["f1"]
        diffs.append(fa - fb)
    diffs.sort()
    lo = diffs[int(0.025 * n)]
    hi = diffs[int(0.975 * n)]
    p = 2 * min(sum(1 for d in diffs if d <= 0), sum(1 for d in diffs if d >= 0)) / n
    return lo, hi, min(p, 1.0)


def per_type_recall(pred_docs, gold_docs, mode="exact"):
    """Recall of each gold type: did any prediction align to that gold mention?

    Name-only alignment, so this isolates *detection* recall per gold type and
    does not conflate it with type confusion.
    """
    hit, tot = {}, {}
    for p, g in zip(pred_docs, gold_docs):
        pn = [ac.norm(n) for n, _ in p]
        gn = [ac.norm(n) for n, _ in g]
        gt = [t for _, t in g]
        for t in gt:
            tot[t] = tot.get(t, 0) + 1
        if not pn or not gn:
            continue
        pairs, _, _ = (ac.match_exact(pn, gn) if mode == "exact"
                       else ac.match_fuzzy(pn, gn))
        for _, j in pairs:
            hit[gt[j]] = hit.get(gt[j], 0) + 1
    return {t: {"gold": tot[t], "found": hit.get(t, 0),
                "recall": hit.get(t, 0) / tot[t] if tot[t] else 0.0}
            for t in sorted(tot, key=lambda x: -tot[x])}


def load_gollie(docs, tag):
    path = RESULTS / "scierc" / f"v7_preds_{tag}_scierc.jsonl"
    if not path.exists():
        return None
    cache = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("error"):
                cache[r["key"]] = r
    missing = [d.doc_id for d in docs if d.doc_id not in cache]
    if missing:
        print(f"[{tag}] SKIPPED: {len(missing)}/{len(docs)} documents missing")
        return None
    print(f"[{tag}] {len(cache)}/{len(docs)} documents cached, 0 missing")
    return [dedup_named([(e["name"], e["type"]) for e in cache[d.doc_id]["entities"]])
            for d in docs]


def main():
    bench = ac.load_scierc(baseline="nuner", threshold="0.01")
    docs = bench.docs

    gold = [dedup_named(d.gold) for d in docs]
    gold_n = [[n for n, _ in g] for g in gold]
    print(f"[gold] {sum(len(g) for g in gold)} entities")

    systems = {}
    matched = load_gollie(docs, "gollie7b")
    if matched:
        systems["GoLLIE-7B matched"] = matched
    rich = load_gollie(docs, "gollie7b_rich")
    if rich:
        systems["GoLLIE-7B rich"] = rich
    assert systems, "no GoLLIE predictions found"
    systems["SemantiGraph"] = [dedup_named(d.ours) for d in docs]

    # baselines cache names only, so they get name-only columns.
    # GLiNER2 is swept: fixing a threshold would understate the strongest
    # baseline, and the strongest baseline is what the margin must be quoted against.
    base_specs = [("nuner", "0.01"), ("gliner", None)]
    base_specs += [("gliner2", t) for t in ["0.1", "0.2", "0.3", "0.4", "0.5"]]
    base_only = {}
    for key, th in base_specs:
        b = ac.load_scierc(baseline=key, threshold=th) if th else ac.load_scierc(baseline=key)
        name = b.baseline_name + (f" @{th}" if key == "gliner2" else "")
        seen_docs = []
        for d in b.docs:
            s, o = set(), []
            for n in d.base:
                k = ac.norm(n)
                if k not in s:
                    s.add(k)
                    o.append(n)
            seen_docs.append(o)
        base_only[name] = seen_docs

    rows = {}
    for name, preds in systems.items():
        pn = [[n for n, _ in p] for p in preds]
        rows[name] = {
            "n_pred": sum(len(p) for p in pn),
            "name_exact": ac.score(pn, gold_n, "exact"),
            "name_fuzzy": ac.score(pn, gold_n, "fuzzy"),
            "type_exact": typed_score(preds, gold, "exact"),
            "type_fuzzy": typed_score(preds, gold, "fuzzy"),
        }
    for name, pn in base_only.items():
        rows[name] = {
            "n_pred": sum(len(p) for p in pn),
            "name_exact": ac.score(pn, gold_n, "exact"),
            "name_fuzzy": ac.score(pn, gold_n, "fuzzy"),
        }

    print()
    print("SciERC, 100 docs, symmetric dedup, per document")
    print("-" * 82)
    print(f"{'system':26s} {'#pred':>6s} {'P-ex':>7s} {'R-ex':>7s} "
          f"{'name-ex':>8s} {'name-fz':>8s} {'typ-ex':>8s} {'typ-fz':>8s}")
    order = (["SemantiGraph", "GoLLIE-7B matched", "GoLLIE-7B rich"]
             + [n for n in base_only])
    for name in order:
        if name not in rows:
            continue
        r = rows[name]
        te = f"{r['type_exact']['f1']:.4f}" if "type_exact" in r else "  --  "
        tf = f"{r['type_fuzzy']['f1']:.4f}" if "type_fuzzy" in r else "  --  "
        ne = r["name_exact"]
        print(f"{name:26s} {r['n_pred']:6d} {ne['precision']:7.3f} "
              f"{ne['recall']:7.3f} {ne['f1']:8.4f} {r['name_fuzzy']['f1']:8.4f} "
              f"{te:>8s} {tf:>8s}")

    # Per-type detection recall. If GoLLIE's shortfall concentrates on SciERC's
    # catch-all types, that is an independent confirmation of the mechanism the
    # paper attributes conformance loss to.
    ptr = {}
    print()
    print("per-type detection recall (name-only alignment, exact)")
    print("-" * 82)
    hdr = [n for n in order if n in rows and n in systems]
    print(f"{'gold type':28s} {'gold':>5s} " + " ".join(f"{n[:14]:>14s}" for n in hdr))
    ref = per_type_recall(systems[hdr[0]], gold, "exact")
    for name in hdr:
        ptr[name] = per_type_recall(systems[name], gold, "exact")
    for t in ref:
        cells = " ".join(f"{ptr[n][t]['recall']:14.3f}" for n in hdr)
        print(f"{t:28s} {ref[t]['gold']:5d} {cells}")

    ours_n = [[n for n, _ in p] for p in systems["SemantiGraph"]]
    margins = {}
    print()
    for gname in [n for n in ["GoLLIE-7B matched", "GoLLIE-7B rich"] if n in systems]:
        goll_n = [[n for n, _ in p] for p in systems[gname]]
        margins[gname] = {}
        for mode in ["exact", "fuzzy"]:
            f_ours = ac.score(ours_n, gold_n, mode)["f1"]
            f_g = ac.score(goll_n, gold_n, mode)["f1"]
            lo, hi, p = boot_margin(ours_n, goll_n, gold_n, mode)
            margins[gname][mode] = {"ours": f_ours, "gollie": f_g,
                                    "margin": f_ours - f_g, "ci": [lo, hi], "p": p}
            print(f"ours - {gname:18s} {mode:5s}: {f_ours - f_g:+.4f}  "
                  f"95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")

    # Which baseline is actually strongest? The margin must be quoted against that
    # one, not against whichever is most convenient.
    print()
    strongest = {}
    for mode in ["name_exact", "name_fuzzy"]:
        best, bf = None, -1.0
        for name, r in rows.items():
            if name == "SemantiGraph":
                continue
            if r[mode]["f1"] > bf:
                bf, best = r[mode]["f1"], name
        strongest[mode] = {"baseline": best, "f1": bf,
                           "ours": rows["SemantiGraph"][mode]["f1"],
                           "margin": rows["SemantiGraph"][mode]["f1"] - bf}
        print(f"strongest baseline, {mode}: {best} {bf:.4f}  "
              f"(ours {rows['SemantiGraph'][mode]['f1']:.4f}, "
              f"margin {rows['SemantiGraph'][mode]['f1'] - bf:+.4f})")

    OUT.write_text(json.dumps(
        {"experiment": "GoLLIE-7B SciERC baseline, matched vs rich guidelines",
         "quantisation": "bitsandbytes nf4 4-bit, bfloat16 compute",
         "decoding": "greedy, num_beams=1, max_new_tokens=512",
         "protocol": "symmetric dedup, per document, exact/fuzzy 80",
         "systems": rows, "margins_vs_gollie": margins,
         "per_type_detection_recall": ptr, "strongest_baseline": strongest},
        indent=2, default=float), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()

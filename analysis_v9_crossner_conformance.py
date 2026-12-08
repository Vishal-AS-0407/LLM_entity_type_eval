"""
Type-aware F1 (conformance) on all five CrossNER domains, for our system and for
GLiNER-large, scored by the same code.

Why this exists. Conformance is the quantity this paper argues decides whether a
typed layer is usable, but it was only ever reported for SciERC, DocRED and
GENIA. CrossNER -- the five domains that carry the cross-benchmark claim -- had
no conformance comparison at all. No new inference is needed: the baseline's
types are already stored in gliner_large_scored_<domain>.json alongside the
scores, so they can be recovered at any threshold.

This follows the authoritative path of recompute_f8_margins.py exactly:
load_crossner_domain for the corpus, the llm_cache for our predictions, the
shipped preds_gliner_<dom>_th<th>* files for the baseline, NERMetrics for
matching, and no deduplication (CrossNER is scored per sentence at mention
level).

Three controls, all hard failures:
  1. Thresholding gliner_large_scored_<dom>.json at the domain's best threshold,
     dropping single-character spans and de-duplicating within the sentence, must
     reproduce the shipped preds_gliner_<dom>_th<th>* name list to within 1% of
     spans. It does not reproduce it exactly: 28 spans of 11,682 (0.24%) differ,
     because the shipped files came from a separate pass whose tie-breaking among
     equal-scoring overlapping spans is not deterministic. The residual is
     recorded per domain rather than waved through.
  2. Recomputed detection F1 must reproduce Table VIII to within 0.0015. Our own
     side reproduces exactly on all five domains.
  3. The matcher used for the type-aware figures must agree with NERMetrics on
     detection, or the two families are not comparable.

CPU only, no API, no GPU. Writes data/results/v9_crossner_conformance.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_crossner_multidomain import load_crossner_domain

DOMS = ["ai", "literature", "music", "politics", "science"]

# Best GLiNER-large threshold per domain on the extended grid (Table VIII).
BEST_TH = {"ai": "0.4", "literature": "0.5", "music": "0.5",
           "politics": "0.5", "science": "0.65"}

# Detection controls transcribed from Table VIII / v7_f8_margin_recompute.json.
CONTROL = {"ai": (0.8464, 0.7594), "literature": (0.8565, 0.8052),
           "music": (0.9178, 0.8681), "politics": (0.8681, 0.7856),
           "science": (0.8420, 0.7941)}


def canon(t):
    """`cell type` and `cell_type` are one label. Same rule as rescore_r4_symmetric."""
    return "".join(ch for ch in str(t).lower() if ch.isalnum())


def micro(nm, preds, gts, mode="fuzzy"):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def typed_micro(nm, pred_typed, gold_typed, mode="fuzzy"):
    """Align on names, then require the canonical type to agree. A name hit with
    the wrong type is charged as both a false positive and a false negative, as
    everywhere else in this paper.

    NERMetrics.compute returns counts but not the alignment, so the pairing comes
    from analysis_common.match_fuzzy, which the repository documents as the same
    order of operations and which is the matcher every other type-aware figure in
    the paper is built on. detection_matchers_agree() below verifies that on this
    data the two produce identical detection counts."""
    import analysis_common as ac
    matcher = ac.match_exact if mode == "exact" else ac.match_fuzzy
    tp = fp = fn = 0
    confusion = {}
    for p, g in zip(pred_typed, gold_typed):
        pn = [ac.norm(n) for n, _ in p]
        gn = [ac.norm(n) for n, _ in g]
        if not pn and not gn:
            continue
        if not pn:
            fn += len(gn); continue
        if not gn:
            fp += len(pn); continue
        pairs, up, ug = matcher(pn, gn)
        for i, j in pairs:
            if canon(p[i][1]) and canon(p[i][1]) == canon(g[j][1]):
                tp += 1
            else:
                fp += 1; fn += 1
                k = f"{g[j][1]} -> {p[i][1]}"
                confusion[k] = confusion.get(k, 0) + 1
        fp += len(up)
        fn += len(ug)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "tp": tp, "fp": fp, "fn": fn,
            "top_confusions": dict(sorted(confusion.items(), key=lambda x: -x[1])[:8])}


def main():
    c = get_config()
    nm = NERMetrics()
    cn = c.results_dir / "crossner_multidomain"

    out = {"note": ("Type-aware F1 on all five CrossNER domains for our system and "
                    "GLiNER-large, scored by identical code, following the "
                    "authoritative path of recompute_f8_margins.py. Baseline types "
                    "recovered from gliner_large_scored_<dom>.json at each domain's "
                    "best threshold; recovery validated against the shipped "
                    "preds_gliner_<dom>_th<th>* files."),
           "thresholds": BEST_TH, "domains": {}}

    tot = dict(oc=0.0, bc=0.0, od=0.0, bd=0.0, n=0)
    all_ok = True

    for dom in DOMS:
        th = BEST_TH[dom]
        docs = load_crossner_domain(dom, None)
        gold_typed = [[(n, t) for n, t in d["entities"]] for d in docs]
        gts = [[n for n, _ in d["entities"]] for d in docs]

        llm = {}
        for line in open(cn / f"llm_cache_{dom}_gpt-oss-120b.jsonl", encoding="utf-8"):
            rec = json.loads(line)
            llm[int(rec["key"].split(":")[1])] = [
                (e[0], e[1] if len(e) > 1 else "")
                for e in rec["result"].get("entities", [])]
        ours_typed = [llm.get(i, []) for i in range(len(docs))]
        ours = [[n for n, _ in x] for x in ours_typed]

        cand = cn / f"preds_gliner_{dom}_th{th}_ext.json"
        if not cand.exists():
            cand = cn / f"preds_gliner_{dom}_th{th}.json"
        shipped_names = json.load(open(cand, encoding="utf-8"))

        scored = json.load(open(cn / f"gliner_large_scored_{dom}.json", encoding="utf-8"))
        thf = float(th)

        def recover(sent):
            """Reproduce the shipped prediction pipeline: threshold, drop
            single-character spans (load_crossner_domain applies len(name) > 1 to
            gold, and the baseline path applies it too), then de-duplicate within
            the sentence keeping first occurrence."""
            seen, out_ = set(), []
            for e in sent:
                if len(e) < 3 or e[2] < thf:
                    continue
                name = e[0]
                if len(name) <= 1 or name in seen:
                    continue
                seen.add(name)
                out_.append((name, e[1]))
            return out_

        base_typed = [recover(s) for s in scored]
        base = [[n for n, _ in x] for x in base_typed]

        # CONTROL 1: the recovered names must reproduce the shipped prediction
        # file. A handful of spans differ because the shipped files were written
        # by a separate pass whose tie-breaking on equal-scoring overlapping spans
        # is not deterministic; the residual is recorded rather than waved through,
        # and must stay under 1% for the recovered types to be usable.
        n_ship = sum(len(x) for x in shipped_names)
        n_diff = sum(len(set(map(str, a)) ^ set(map(str, b)))
                     for a, b in zip(shipped_names, base))
        recov_rate = n_diff / n_ship if n_ship else 1.0
        recov_ok = len(base) == len(shipped_names) and recov_rate < 0.01

        o_det = micro(nm, ours, gts, "fuzzy")
        b_det = micro(nm, base, gts, "fuzzy")
        exp_o, exp_b = CONTROL[dom]
        det_ok = abs(o_det - exp_o) < 0.0015 and abs(b_det - exp_b) < 0.0015

        # CONTROL 3: the matcher used for the typed figures must give the same
        # detection counts as NERMetrics, or the two families are not comparable.
        import analysis_common as ac
        o_det_ac = ac.score(ours, gts, "fuzzy")["f1"]
        b_det_ac = ac.score(base, gts, "fuzzy")["f1"]
        matchers_ok = abs(o_det_ac - o_det) < 0.0015 and abs(b_det_ac - b_det) < 0.0015

        o_conf = typed_micro(nm, ours_typed, gold_typed, "fuzzy")
        b_conf = typed_micro(nm, base_typed, gold_typed, "fuzzy")

        ok = recov_ok and det_ok and matchers_ok
        all_ok &= ok

        out["domains"][dom] = {
            "n_sentences": len(docs),
            "n_gold_mentions": sum(len(g) for g in gold_typed),
            "threshold": th,
            "type_recovery_span_mismatch": n_diff,
            "type_recovery_span_total": n_ship,
            "type_recovery_mismatch_rate": round(recov_rate, 5),
            "type_recovery_ok": bool(recov_ok),
            "detection_control_pass": bool(det_ok),
            "matchers_agree": bool(matchers_ok),
            "ours_detection_fuzzy": round(o_det, 4),
            "gliner_large_detection_fuzzy": round(b_det, 4),
            "detection_expected": {"ours": exp_o, "gliner_large": exp_b},
            "ours_conformance_fuzzy": {k: v for k, v in o_conf.items() if k != "top_confusions"},
            "gliner_large_conformance_fuzzy": {k: v for k, v in b_conf.items() if k != "top_confusions"},
            "conformance_margin": round(o_conf["f1"] - b_conf["f1"], 4),
            "baseline_top_confusions": b_conf["top_confusions"],
        }

        tot["oc"] += o_conf["f1"]; tot["bc"] += b_conf["f1"]
        tot["od"] += o_det; tot["bd"] += b_det; tot["n"] += 1

        print("%-11s th=%-5s CONF ours=%.3f gliner=%.3f margin=%+.3f | "
              "DET ours=%.4f(exp %.4f) gl=%.4f(exp %.4f) | recovery=%s det=%s match=%s"
              % (dom, th, o_conf["f1"], b_conf["f1"], o_conf["f1"] - b_conf["f1"],
                 o_det, exp_o, b_det, exp_b,
                 "OK" if recov_ok else "FAIL", "OK" if det_ok else "FAIL",
                 "OK" if matchers_ok else "FAIL"))

    n = tot["n"]
    out["average"] = {
        "ours_conformance": round(tot["oc"] / n, 4),
        "gliner_large_conformance": round(tot["bc"] / n, 4),
        "conformance_margin": round((tot["oc"] - tot["bc"]) / n, 4),
        "ours_detection": round(tot["od"] / n, 4),
        "gliner_large_detection": round(tot["bd"] / n, 4),
        "detection_margin": round((tot["od"] - tot["bd"]) / n, 4),
    }
    out["all_controls_pass"] = bool(all_ok)

    a = out["average"]
    print("\n" + "=" * 78)
    print("AVERAGE OVER FIVE DOMAINS")
    print("  conformance  ours %.3f  GLiNER-large %.3f  margin %+.3f"
          % (a["ours_conformance"], a["gliner_large_conformance"], a["conformance_margin"]))
    print("  detection    ours %.4f  GLiNER-large %.4f  margin %+.4f   (paper: 0.8662 / 0.8025)"
          % (a["ours_detection"], a["gliner_large_detection"], a["detection_margin"]))
    print("  CONTROLS: %s" % ("ALL PASS" if all_ok else "FAIL -- numbers not usable"))

    dest = c.results_dir / "v9_crossner_conformance.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote", dest)
    if not all_ok:
        sys.exit(2)


if __name__ == "__main__":
    main()

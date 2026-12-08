"""
F6 — extend the span-offset protocol to all five systems.

`run_span_protocol_eval.py` scores three systems (SemantiGraph, GLiNER-large at its
DEFAULT threshold 0.4, spaCy), not "every system". The two strongest baselines --
NuNER Zero and GLiNER2 -- are absent, so the experiment validates the +0.328 margin over
GLiNER-large-at-default rather than the headline margin over the strongest baseline. The
paper itself says elsewhere that quoting GLiNER-large that way "would considerably
overstate the result".

Cached predictions for both missing systems exist at every swept threshold, so no model
is loaded here. The scorer, the alignment and the gold construction are imported
unchanged from `run_span_protocol_eval.py`.

Note one property of the span protocol worth stating in the paper: `pred_set` is a set of
(start, end) offsets, so duplicate predicted strings collapse automatically. The span
protocol is therefore inherently symmetric with respect to the duplicate-emission defect
of F2, which makes it the cleanest available check on the corrected margin.

Every threshold is scored and the best reported, alongside the value at the threshold the
string protocol selects, so the margin cannot be accused of being read off a
span-protocol-optimal operating point.

Writes `data/results/v7_f6_span_protocol_ext.json`. Overwrites nothing.

Usage: python recompute_f6_span_protocol.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from run_span_protocol_eval import load_gold, score

NUNER_THS = ["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.3", "0.4"]
GLINER2_THS = ["0.1", "0.2", "0.3", "0.4", "0.5"]
GLINER_THS = ["0.001", "0.002", "0.005", "0.01", "0.02", "0.03", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5"]  # round 2: extended below 0.1

# threshold chosen by the STRING protocol, so the span result is not self-selected.
# (a) paper's protocol: dedup gold / raw preds; (b) symmetric: dedup gold / dedup preds.
STRING_BEST = {
    "NuNER Zero": {"paper": "0.01", "symmetric": "0.01"},
    "GLiNER2": {"paper": "0.3", "symmetric": "0.1"},
    "GLiNER-large v2.1": {"paper": "0.1", "symmetric": "0.1"},
}


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    gold = load_gold()
    doc_order = list(gold.keys())
    n_docs = len(gold)
    print(f"SciERC test: {n_docs} documents, "
          f"{sum(len(s) for _, s in gold.values())} gold mentions")

    def as_map(raw):
        assert len(raw) == n_docs, f"cached {len(raw)} predictions != {n_docs} documents"
        return {doc_order[i]: [x[0] if isinstance(x, list) else x for x in raw[i]]
                for i in range(n_docs)}

    ex = json.load(open(rd / "extractions.json", encoding="utf-8"))
    sg = {e["doc_id"]: [en["name"] for en in e["entities"]] for e in ex}
    assert len(sg) == n_docs, f"extractions cover {len(sg)} of {n_docs} documents"

    systems = {"SemantiGraph": {"-": sg}}
    systems["GLiNER-large v2.1"] = {
        th: as_map([[n for n, _ in doc] for doc in json.load(
            open(rd / f"preds_gliner_typed_scierc_th{th}.json", encoding="utf-8"))])
        for th in GLINER_THS}
    systems["GLiNER-large@default(0.4)"] = {
        "0.4": as_map(json.load(open(rd / "preds_gliner_scierc.json", encoding="utf-8")))}
    systems["NuNER Zero"] = {
        th: as_map(json.load(open(rd / f"preds_nuner_scierc_th{th}.json", encoding="utf-8")))
        for th in NUNER_THS}
    systems["GLiNER2"] = {
        th: as_map(json.load(open(rd / f"preds_gliner2_scierc_th{th}.json", encoding="utf-8")))
        for th in GLINER2_THS}
    systems["spaCy en_core_web_lg"] = {
        "-": as_map(json.load(open(rd / "preds_spacy_en_core_web_lg_scierc.json",
                                   encoding="utf-8")))}

    out = {"n_docs": n_docs, "systems": {}, "margins": {}}
    for mode in ("first", "all"):
        print(f"\n=== {mode}-occurrence span protocol ===")
        print(f"  {'system':<28}{'th':>7}{'P':>9}{'R':>9}{'spanF1':>9}{'unalign':>9}")
        for name, thmap in systems.items():
            per_th = {}
            for th, preds in thmap.items():
                per_th[th] = score(preds, gold, mode)
            best_th = max(per_th, key=lambda t: per_th[t]["f1"])
            out["systems"].setdefault(name, {})[mode] = {
                "per_threshold": per_th, "best_threshold": best_th,
                "best": per_th[best_th]}
            for tag, th in STRING_BEST.get(name, {}).items():
                if th in per_th:
                    out["systems"][name][mode][f"at_string_best_{tag}"] = {
                        "threshold": th, **per_th[th]}
            r = per_th[best_th]
            print(f"  {name:<28}{best_th:>7}{r['precision']:>9.4f}{r['recall']:>9.4f}"
                  f"{r['f1']:>9.4f}{r['unalignable_predictions']:>9}")

        ours = out["systems"]["SemantiGraph"][mode]["best"]["f1"]
        rows = {}
        for tag, chooser in (("span_best", "best"),
                             ("at_string_best_paper", "at_string_best_paper"),
                             ("at_string_best_symmetric", "at_string_best_symmetric")):
            cands = []
            for name in ("GLiNER-large v2.1", "NuNER Zero", "GLiNER2",
                         "spaCy en_core_web_lg"):
                blk = out["systems"][name][mode]
                cell = blk.get(chooser) or blk.get("best")
                cands.append((name, cell))
            bn, bc = max(cands, key=lambda x: x[1]["f1"])
            rows[tag] = {"ours": ours, "best_baseline": bc["f1"],
                         "baseline_name": bn,
                         "threshold": bc.get("threshold", "-"),
                         "margin": ours - bc["f1"]}
        gl_def = out["systems"]["GLiNER-large@default(0.4)"][mode]["best"]["f1"]
        rows["vs_gliner_large_default"] = {
            "ours": ours, "best_baseline": gl_def,
            "baseline_name": "GLiNER-large@default(0.4)", "threshold": "0.4",
            "margin": ours - gl_def}
        out["margins"][mode] = rows
        for tag, v in rows.items():
            print(f"  MARGIN[{tag:<26}] {v['margin']:+.4f} "
                  f"(ours {v['ours']:.4f} vs {v['baseline_name']}@{v['threshold']} "
                  f"{v['best_baseline']:.4f})")

    p = c.results_dir / "v7_f6_span_protocol_ext.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()

"""
F1 (+F11) — recompute the detection/conformance decomposition under dataset-aware
label-surface canonicalisation, on both schemas, symmetrically.

Uses the paper's own `_match_block` from `run_prompt_ablation_typed.py` and the paper's
own cached ablation predictions. Nothing is re-extracted; no API calls. The only thing
that changes is which surface strings count as the same type, per
`fix_type_canonicalisation.py` (tiers 0/1/2, defined there and applied identically to
both datasets).

Also regenerates, from the CURRENT caches, everything `tab:ablation_replication` prints
(F11 — the shipped table is a pre-14:42 run of the DocRED generic condition): the span
counts, the `concept`/`event` counts, and the distinct-label counts.

Outputs `data/results/v7_f1_conformance_recompute.json`. Overwrites nothing shipped.

Usage: python recompute_f1_conformance.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import run_prompt_ablation_typed as PAT
from config import get_config
from modules.data_loader import load_dataset_split
from fix_type_canonicalisation import make_canon

TIERS = [0, 1, 2]
TIER_NAME = {0: "paper (SciERC-only table)", 1: "tier1 expansion",
             2: "tier2 schema-gloss"}


def score_per_doc_with(canon, pred_by_doc, gt_by_doc, type_aware, exact=False):
    """`run_prompt_ablation_typed.score_per_doc`, with canon_type swapped for `canon`.

    The swap is done by monkey-patching the module global that `_match_block` closes
    over, so the matching code executed is byte-identical to the paper's.
    """
    old = PAT.canon_type
    PAT.canon_type = canon
    try:
        return PAT.score_per_doc(pred_by_doc, gt_by_doc, type_aware, exact)
    finally:
        PAT.canon_type = old


def load_scierc():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:100]
    gt = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]
    conds = {}
    raw_labels = {}
    for cond in ("generic_ner", "schema_aligned"):
        path = rd / f"prompt_abl_{cond}_gpt-oss-120b-medium.jsonl"
        by_idx = {}
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            by_idx[int(rec["key"].split(":")[1])] = rec["result"].get("entities", [])
        assert len(by_idx) == len(docs), \
            f"scierc/{cond}: cached {len(by_idx)} != expected {len(docs)}"
        pred = [[(str(n), str(t)) for n, t in by_idx[i]] for i in range(len(docs))]
        conds[cond] = pred
        raw_labels[cond] = Counter(t.lower().strip() for p in pred for _, t in p)
    return "scierc", docs, gt, conds, raw_labels


def load_docred():
    c = get_config()
    rd = c.results_dir / "docred"
    d = load_dataset_split("docred", c.raw_dir, c.processed_dir)
    docs = d.test[:250]
    gt_all = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]
    conds = {}
    raw_labels = {}
    gt_keep = None
    for cond in ("generic_ner", "schema_aligned"):
        path = rd / f"prompt_abl_{cond}_docred.jsonl"
        by_key = {}
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            res = rec["result"]
            by_key[rec["key"]] = None if res.get("__error__") else res.get("entities", [])
        assert len(by_key) == len(docs), \
            f"docred/{cond}: cached {len(by_key)} != expected {len(docs)}"
        pred, keep = [], []
        for i, doc in enumerate(docs):
            v = by_key.get(doc.doc_id)
            if v is None:
                continue
            keep.append(i)
            pred.append([(str(a), str(b)) for a, b in v])
        assert len(keep) == len(docs), f"docred/{cond}: {len(docs)-len(keep)} failures"
        conds[cond] = pred
        gt_keep = [gt_all[i] for i in keep]
        raw_labels[cond] = Counter(t.lower().strip() for p in pred for _, t in p)
    return "docred", docs, gt_keep, conds, raw_labels


def run(dataset_loader):
    ds, docs, gt, conds, raw_labels = dataset_loader()
    block = {"dataset": ds, "n_docs": len(docs),
             "n_gold": sum(len(g) for g in gt), "tiers": {}, "inventory": {}}

    for cond, pred in conds.items():
        block["inventory"][cond] = {
            "n_spans": sum(len(p) for p in pred),
            "n_distinct_raw_surfaces": len(raw_labels[cond]),
            "top_raw": raw_labels[cond].most_common(12),
        }

    for tier in TIERS:
        canon = make_canon(ds, tier)
        tb = {"name": TIER_NAME[tier], "conditions": {}}
        for cond, pred in conds.items():
            name = score_per_doc_with(canon, pred, gt, type_aware=False)
            typed = score_per_doc_with(canon, pred, gt, type_aware=True)
            labels = {canon(t) for p in pred for _, t in p}
            tb["conditions"][cond] = {
                "name_only": name, "type_aware": typed,
                "n_distinct_canon_labels": len(labels),
                "conditional_type_accuracy": (typed["tp"] / name["tp"]
                                              if name["tp"] else None),
            }
        a = tb["conditions"]["schema_aligned"]
        g = tb["conditions"]["generic_ner"]
        tb["deltas"] = {
            "detection_name_only": a["name_only"]["f1"] - g["name_only"]["f1"],
            "conformance_type_aware": a["type_aware"]["f1"] - g["type_aware"]["f1"],
            "conditional_type_accuracy": (a["conditional_type_accuracy"]
                                          - g["conditional_type_accuracy"]),
        }
        block["tiers"][str(tier)] = tb
    return block


def main():
    out = {"scierc": run(load_scierc), "docred": run(load_docred)}

    print("=" * 92)
    print("F1 — conformance under dataset-aware canonicalisation (paper's own _match_block)")
    print("=" * 92)
    hdr = f"{'dataset':<9}{'tier':<26}{'generic':>9}{'aligned':>9}{'delta':>9}   {'detect delta':>12}"
    print(hdr)
    print("-" * 92)
    for ds in ("scierc", "docred"):
        for tier in TIERS:
            t = out[ds]["tiers"][str(tier)]
            g = t["conditions"]["generic_ner"]["type_aware"]["f1"]
            a = t["conditions"]["schema_aligned"]["type_aware"]["f1"]
            print(f"{ds:<9}{TIER_NAME[tier]:<26}{g:>9.4f}{a:>9.4f}"
                  f"{t['deltas']['conformance_type_aware']:>+9.4f}"
                  f"   {t['deltas']['detection_name_only']:>+12.4f}")
    print()
    print("conditional type accuracy = type_aware.tp / name_only.tp")
    print(f"{'dataset':<9}{'tier':<26}{'generic':>9}{'aligned':>9}{'delta':>9}")
    print("-" * 62)
    for ds in ("scierc", "docred"):
        for tier in TIERS:
            t = out[ds]["tiers"][str(tier)]
            g = t["conditions"]["generic_ner"]["conditional_type_accuracy"]
            a = t["conditions"]["schema_aligned"]["conditional_type_accuracy"]
            print(f"{ds:<9}{TIER_NAME[tier]:<26}{g:>9.4f}{a:>9.4f}"
                  f"{t['deltas']['conditional_type_accuracy']:>+9.4f}")

    print("\nF11 — inventory recomputed from CURRENT caches")
    for ds in ("scierc", "docred"):
        for cond, inv in out[ds]["inventory"].items():
            print(f"  {ds}/{cond}: {inv['n_spans']} spans, "
                  f"{inv['n_distinct_raw_surfaces']} raw surfaces, "
                  f"{out[ds]['tiers']['0']['conditions'][cond]['n_distinct_canon_labels']}"
                  f" canonical (tier0)")
    dg = dict(out["docred"]["inventory"]["generic_ner"]["top_raw"])
    print(f"  docred/generic raw 'concept'={dg.get('concept')} "
          f"'event'={dg.get('event')}")

    # sign test on the paper's "replicates and strengthens" claim
    print("\n'replicates and strengthens' (DocRED delta > SciERC delta)?")
    for tier in TIERS:
        s = out["scierc"]["tiers"][str(tier)]["deltas"]
        d = out["docred"]["tiers"][str(tier)]["deltas"]
        for key, lbl in (("conformance_type_aware", "type-aware F1 delta"),
                         ("conditional_type_accuracy", "cond. type accuracy")):
            verdict = "STRENGTHENS" if d[key] > s[key] else "REVERSES (SciERC larger)"
            print(f"  tier {tier} {lbl:<22} SciERC {s[key]:+.4f}  "
                  f"DocRED {d[key]:+.4f}  -> {verdict}")

    p = get_config().results_dir / "v7_f1_conformance_recompute.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()

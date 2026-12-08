"""
F9 — the detection-null interval `[-0.024,+0.023]` has no source.

The interval appears in the abstract, in contribution 1, in `sec:prompt_ablation` and
again in `sec:ablation_replication`, described as "a 95% paired-bootstrap interval".
`run_prompt_ablation_typed.py` -- the script that produces every ablation number the
paper reports -- performs no resampling of any kind, and no file under `data/results/`
contains -0.024 or +0.023 as a CI bound.

This computes the interval that sentence should cite: a paired document bootstrap on the
aligned-minus-generic difference, using the paper's own `_match_block` per document, with
the same procedure as `run_significance_tests.py:paired_test` (5,000 resamples,
`np.random.seed(42)`, both conditions scored on the same resample).

Computed for both datasets, for detection (name-only) and conformance (type-aware), and
for conformance at every canonicalisation tier from `fix_type_canonicalisation.py`, so
the DocRED conformance delta gets the error bar the paper never reports for it.

Writes `data/results/v7_f9_detection_ci.json`. Overwrites nothing.

Usage: python recompute_f9_detection_ci.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.getLogger().setLevel(logging.ERROR)

import run_prompt_ablation_typed as PAT
from config import get_config
from fix_type_canonicalisation import make_canon
from recompute_f1_conformance import load_docred, load_scierc

np.random.seed(42)
N_BOOT = 5000


def counts(canon, pred_by_doc, gt_by_doc, type_aware):
    old = PAT.canon_type
    PAT.canon_type = canon
    try:
        return [PAT._match_block(p, g, type_aware, False)
                for p, g in zip(pred_by_doc, gt_by_doc)]
    finally:
        PAT.canon_type = old


def f1_from(c, idx):
    tp = sum(c[i][0] for i in idx)
    fp = sum(c[i][1] for i in idx)
    fn = sum(c[i][2] for i in idx)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired(a, b, n_boot=N_BOOT):
    n = len(a)
    obs = f1_from(a, np.arange(n)) - f1_from(b, np.arange(n))
    d = np.empty(n_boot)
    for k in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        d[k] = f1_from(a, idx) - f1_from(b, idx)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return {"observed_diff": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(min(p, 1.0)), "significant": bool(lo > 0 or hi < 0),
            "n_boot": n_boot}


def main():
    out = {"n_boot": N_BOOT, "seed": 42, "datasets": {}}
    for name, loader in (("scierc", load_scierc), ("docred", load_docred)):
        ds, docs, gt, conds, _ = loader()
        blk = {"n_docs": len(docs), "detection": None, "conformance_by_tier": {}}
        canon0 = make_canon(ds, 0)
        a = counts(canon0, conds["schema_aligned"], gt, False)
        g = counts(canon0, conds["generic_ner"], gt, False)
        blk["detection"] = paired(a, g)
        for tier in (0, 1, 2):
            canon = make_canon(ds, tier)
            at = counts(canon, conds["schema_aligned"], gt, True)
            gtc = counts(canon, conds["generic_ner"], gt, True)
            blk["conformance_by_tier"][str(tier)] = paired(at, gtc)
        out["datasets"][ds] = blk
        d = blk["detection"]
        print(f"{ds}: detection (name-only) aligned - generic = {d['observed_diff']:+.4f} "
              f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] p={d['p_value']:.4f} "
              f"{'SIGNIFICANT' if d['significant'] else 'n.s.'}")
        for tier in (0, 1, 2):
            t = blk["conformance_by_tier"][str(tier)]
            print(f"   conformance tier{tier}: {t['observed_diff']:+.4f} "
                  f"CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] p={t['p_value']:.4f}")

    print("\npaper prints [-0.024, +0.023] for the SciERC detection null.")
    s = out["datasets"]["scierc"]["detection"]
    print(f"computed:    [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]  "
          f"(width {s['ci_high']-s['ci_low']:.4f} vs printed 0.0470)")
    d = out["datasets"]["docred"]["detection"]
    inside = s["ci_low"] <= d["observed_diff"] <= s["ci_high"]
    print(f"DocRED detection {d['observed_diff']:+.4f} lies "
          f"{'INSIDE' if inside else 'OUTSIDE'} the SciERC null interval "
          f"-- the paper's 'far outside' claim {'FAILS' if inside else 'holds'}.")

    p = get_config().results_dir / "v7_f9_detection_ci.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()

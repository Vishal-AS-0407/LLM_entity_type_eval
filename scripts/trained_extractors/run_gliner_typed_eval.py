"""
Score the trained baseline under the paper's type-aware protocol.

Two tables previously carried "n/a" in the type-aware column for GLiNER, with the
explanation that the figure had not been computed. That is a weak reason to omit the
paper's central metric for the system it is being compared against: GLiNER returns a
type with every span, and the cached prediction files simply discarded it. This script
re-runs the baseline keeping the types, and scores it with exactly the same
per-document typed matcher used for our own system in run_model_scale_eval.py.

GLiNER is given the same six SciERC type labels that appear in our prompt, so the
comparison is like for like.

CPU only (GLiNER runs locally). Usage: python run_gliner_typed_eval.py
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
from modules.data_loader import load_dataset_split
from run_model_scale_eval import typed_score

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test
    gt_by_doc = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]

    from baselines.gliner_baseline import GLiNERBaseline

    out = {}
    print(f"{'threshold':<12}{'#pred':>8}{'typed P':>10}{'typed R':>10}{'typed F1':>11}")
    print("-" * 51)
    best = (None, -1.0)
    for th in THRESHOLDS:
        cache = rd / f"preds_gliner_typed_scierc_th{th}.json"
        if cache.exists():
            pred_by_doc = [[tuple(x) for x in doc] for doc in
                           json.load(open(cache, encoding="utf-8"))]
        else:
            g = GLiNERBaseline(dataset="scierc", threshold=th)
            pred_by_doc = [[(n, t) for n, t in g.extract_entities(doc.text)] for doc in docs]
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(pred_by_doc, f, ensure_ascii=False)
        s = typed_score(pred_by_doc, gt_by_doc)
        n = sum(len(p) for p in pred_by_doc)
        out[str(th)] = {"n_pred": n, **s}
        print(f"{th:<12}{n:>8}{s['precision']:>10.4f}{s['recall']:>10.4f}{s['f1']:>11.4f}")
        if s["f1"] > best[1]:
            best = (th, s["f1"])

    out["best"] = {"threshold": best[0], "typed_f1": best[1]}
    print(f"\nbest typed F1 = {best[1]:.4f} at threshold {best[0]}")
    print("for reference, our main prompt scores 0.462 under the identical matcher")

    p = rd / "gliner_typed_eval.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"Saved -> {p.name}")


if __name__ == "__main__":
    main()

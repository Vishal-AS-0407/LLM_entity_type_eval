"""
Rescore the prompt/constraint 2x2 on documents where every cell actually produced output.

Two corrections are applied here, both of which change the reported conclusion.

First, the constrained runs were originally scored with all documents pooled into one
block, which lets a prediction from one document match gold in another and inflates the
result. Everything is now matched per document, as elsewhere in the paper.

Second, and more seriously: the aligned+constraint condition failed to return parseable
output for 15 of 100 documents, while the generic+constraint condition failed for none.
Those 15 documents were being scored as having produced nothing, so 242 gold entities
counted as pure false negatives against one cell of the 2x2 and not the others. That is a
serving/parse failure, not a property of constrained decoding, and attributing it to the
grammar overstates the constraint penalty by roughly a factor of three. This script
reports the failure count for every cell and scores the comparison on the intersection of
documents where all four cells succeeded, alongside the all-document figures so the size
of the correction is visible.

CPU only, reads cached predictions. Usage: python run_constrained_rescore.py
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
from run_prompt_ablation_typed import score_per_doc
from run_per_type_eval import canon_type

CONSTRAINED = {
    "generic + enum constraint": "constrained_generic.jsonl",
    "aligned + enum constraint": "constrained_schema_aligned.jsonl",
}
ABL_TAG = "gpt-oss-120b-medium"
UNCONSTRAINED = {
    "generic (unconstrained)": f"prompt_abl_generic_ner_{ABL_TAG}.jsonl",
    "aligned (unconstrained)": f"prompt_abl_schema_aligned_{ABL_TAG}.jsonl",
}


def load_constrained(path):
    """idx -> (entities or None if the call failed)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        idx = int(rec["key"].split(":")[1])
        res = rec["result"]
        out[idx] = None if res.get("__error__") else res.get("entities", [])
    return out


def load_unconstrained(path):
    """idx -> entities, from the per-condition ablation JSONL.

    Note: do NOT read prompt_ablation_cache.json here. That file is a stale 50-document
    partial from an earlier run; scoring against it silently halves the evaluation set.
    """
    return load_constrained(path)


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:100]
    n = len(docs)
    gt_by_doc = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]

    preds, failures = {}, {}
    for label, fname in CONSTRAINED.items():
        p = rd / fname
        if not p.exists():
            print(f"missing {fname}"); continue
        by_idx = load_constrained(p)
        failures[label] = sorted(i for i, v in by_idx.items() if v is None)
        preds[label] = by_idx

    for label, fname in UNCONSTRAINED.items():
        p = rd / fname
        if not p.exists():
            print(f"missing {fname}"); continue
        by_idx = load_unconstrained(p)
        failures[label] = sorted(i for i, v in by_idx.items() if v is None)
        preds[label] = by_idx

    print("Failures per condition (documents returning no parseable output):")
    for label in preds:
        f = failures[label]
        print(f"  {label:<28}{len(f):>3} / {n}")

    all_failed = set()
    for f in failures.values():
        all_failed |= set(f)
    keep = [i for i in range(n) if i not in all_failed]
    print(f"\n{len(all_failed)} documents failed in at least one condition; "
          f"scoring the matched comparison on the remaining {len(keep)}.")
    print(f"Those documents hold "
          f"{sum(len(gt_by_doc[i]) for i in sorted(all_failed))} gold entities.\n")

    def score(label, idxs):
        pd, labels = [], set()
        for i in idxs:
            ents = preds[label].get(i) or []
            pairs = [(str(x[0]), str(x[1])) if isinstance(x, (list, tuple))
                     else (str(x.get("name", "")), str(x.get("type", "")))
                     for x in ents]
            pd.append(pairs)
            for _, t in pairs:
                labels.add(canon_type(t))
        gt = [gt_by_doc[i] for i in idxs]
        return {
            "n_distinct_types": len(labels),
            "name_only": score_per_doc(pd, gt, type_aware=False),
            "type_aware": score_per_doc(pd, gt, type_aware=True),
            "type_aware_exact": score_per_doc(pd, gt, type_aware=True, exact=True),
        }

    out = {"n_docs_all": n, "n_docs_matched": len(keep),
           "failures": {k: v for k, v in failures.items()}, "all_documents": {}, "matched": {}}

    for title, idxs, key in [("ALL 100 DOCUMENTS (failed calls scored as empty)", list(range(n)), "all_documents"),
                             (f"MATCHED SUBSET ({len(keep)} documents, all cells succeeded)", keep, "matched")]:
        print(title)
        print(f"  {'condition':<28}{'types':>7}{'name-only':>11}{'type-aware':>12}{'typed exact':>13}")
        for label in ["generic (unconstrained)", "generic + enum constraint",
                      "aligned (unconstrained)", "aligned + enum constraint"]:
            if label not in preds:
                continue
            s = score(label, idxs)
            out[key][label] = s
            print(f"  {label:<28}{s['n_distinct_types']:>7}{s['name_only']['f1']:>11.3f}"
                  f"{s['type_aware']['f1']:>12.3f}{s['type_aware_exact']['f1']:>13.3f}")
        print()

    m = out["matched"]
    if "aligned (unconstrained)" in m and "aligned + enum constraint" in m:
        d_name = m["aligned + enum constraint"]["name_only"]["f1"] - m["aligned (unconstrained)"]["name_only"]["f1"]
        d_type = m["aligned + enum constraint"]["type_aware"]["f1"] - m["aligned (unconstrained)"]["type_aware"]["f1"]
        out["matched_constraint_penalty_on_aligned"] = {"name_only": d_name, "type_aware": d_type}
        print(f"Constraint penalty on the aligned prompt, matched documents: "
              f"name-only {d_name:+.3f}, type-aware {d_type:+.3f}")

    p = rd / "constrained_rescored_perdoc.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p.name}")


if __name__ == "__main__":
    main()

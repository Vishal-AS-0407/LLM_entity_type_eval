"""
Prompt ablation on the FULL 100-doc SciERC test set with gpt-oss (resumable), + bootstrap CIs.
Three conditions isolate how much extraction quality comes from ontology alignment vs
raw model capability: schema_aligned / minimal_schema / generic_ner.

Usage:
  python run_prompt_ablation_gptoss.py --model openai/gpt-oss-120b --max-docs 100
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
load_dotenv()

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached
from run_prompt_ablation import PROMPTS

np.random.seed(42)


def model_tag(model, effort):
    base = re.sub(r"[^a-zA-Z0-9._-]", "-", model.split("/")[-1])
    return f"{base}-{effort}" if effort else base


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def bootstrap_f1(nm, preds, gts, mode, n=2000):
    per = [nm.compute(p, g, match_mode=mode) for p, g in zip(preds, gts)]
    scores = [(r["tp"], r["fp"], r["fn"]) for r in per]
    nd = len(scores)
    f1s = []
    for _ in range(n):
        idx = np.random.randint(0, nd, size=nd)
        tp = sum(scores[i][0] for i in idx); fp = sum(scores[i][1] for i in idx); fn = sum(scores[i][2] for i in idx)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-docs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    client = build_client(settings)
    model = settings["model"]
    tag = model_tag(model, settings["effort"])

    config = get_config()
    results_dir = config.results_dir / "scierc"
    data = load_dataset_split("scierc", config.raw_dir, config.processed_dir)
    docs = data.test[:args.max_docs]
    gts = [[e.name for e in d.entities_gt] for d in docs]
    nm = NERMetrics()

    out = {"model": model, "effort": settings["effort"], "n_docs": len(docs), "conditions": {}}
    for cond, pc in PROMPTS.items():
        indexed = list(enumerate(docs))

        def work_fn(item, _pc=pc):
            idx, doc = item
            parsed = chat_json(client, model, _pc["system"], _pc["user_prefix"] + doc.text,
                               max_tokens=4096, temperature=0.1, effort=settings["effort"])
            if "__error__" in parsed:
                return {"entities": [], "__error__": parsed["__error__"]}
            ents = [[str(e["name"]).strip(), str(e.get("type", "")).strip()]
                    for e in parsed.get("entities", []) or []
                    if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()]
            return {"entities": ents}

        cache = results_dir / f"prompt_abl_{cond}_{tag}.jsonl"
        done = run_cached(indexed, key_fn=lambda it: f"{cond}:{it[0]}", work_fn=work_fn,
                          cache_path=cache, max_workers=args.workers, desc=f"ablation:{cond}")
        preds = [[e[0] for e in done.get(f"{cond}:{i}", {"entities": []}).get("entities", [])]
                 for i in range(len(docs))]
        ex = micro(nm, preds, gts, "exact")
        fz = micro(nm, preds, gts, "fuzzy")
        ln = micro(nm, preds, gts, "contains")
        bm, bs, blo, bhi = bootstrap_f1(nm, preds, gts, "exact")
        out["conditions"][cond] = {
            "exact": ex, "fuzzy": fz, "lenient": ln,
            "exact_f1_ci": {"mean": bm, "std": bs, "lo": blo, "hi": bhi},
        }
        print(f"{cond:16s} exactF1={ex['f1']:.3f} (CI[{blo:.3f},{bhi:.3f}]) fuzzyF1={fz['f1']:.3f} lenientF1={ln['f1']:.3f}")

    # deltas
    sa = out["conditions"]["schema_aligned"]["exact"]["f1"]
    mn = out["conditions"]["minimal_schema"]["exact"]["f1"]
    gn = out["conditions"]["generic_ner"]["exact"]["f1"]
    out["deltas"] = {"aligned_minus_generic": sa - gn, "minimal_minus_generic": mn - gn,
                     "aligned_minus_minimal": sa - mn}
    print(f"\nDelta aligned-generic = {sa-gn:+.3f} | minimal-generic = {mn-gn:+.3f} | aligned-minimal = {sa-mn:+.3f}")
    with open(results_dir / f"prompt_ablation_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved prompt_ablation_{tag}.json")


if __name__ == "__main__":
    main()

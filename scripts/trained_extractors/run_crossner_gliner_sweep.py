"""
GLiNER on CrossNER: cache per-sentence predictions and sweep the confidence threshold.

Two gaps this closes.

(1) The threshold-fairness correction was applied to SciERC only. GLiNER was pinned at
    0.4 on CrossNER, GENIA and DocRED. On SciERC, moving 0.4 -> 0.1 is worth +0.171 F1
    to the baseline, while the CrossNER margins we claim are only +0.052 to +0.087. So
    the correction was withheld exactly where it could overturn a result.

(2) No paired significance test was possible on CrossNER because GLiNER's per-sentence
    predictions were never cached. They are cached here, per domain and per threshold.

CPU only, no API calls. Resumable: per-domain/threshold prediction files are written
once and reused.

Usage: python run_crossner_gliner_sweep.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_crossner_multidomain import DOMAINS, load_crossner_domain, micro_ner

logging.getLogger().setLevel(logging.ERROR)

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


def main():
    c = get_config()
    rd = c.results_dir / "crossner_multidomain"
    rd.mkdir(parents=True, exist_ok=True)
    nm = NERMetrics()
    from baselines.gliner_baseline import GLiNERBaseline
    from tqdm import tqdm

    summary = {}
    for dom in DOMAINS:
        docs = load_crossner_domain(dom, None)
        gts = [[n for n, _ in d["entities"]] for d in docs]

        # our cached LLM predictions for the same sentences
        llm_cache = rd / f"llm_cache_{dom}_gpt-oss-120b.jsonl"
        llm = {}
        if llm_cache.exists():
            for line in open(llm_cache, encoding="utf-8"):
                rec = json.loads(line)
                llm[int(rec["key"].split(":")[1])] = [e[0] for e in rec["result"].get("entities", [])]
        ours = [llm.get(i, []) for i in range(len(docs))]
        ours_f1 = micro_ner(nm, ours, gts, "fuzzy")["f1"] if llm else None

        summary[dom] = {"n": len(docs), "ours_fuzzy_f1": ours_f1, "gliner_by_threshold": {}}
        best = (None, -1)
        for th in THRESHOLDS:
            pred_path = rd / f"preds_gliner_{dom}_th{th}.json"
            if pred_path.exists():
                preds = json.load(open(pred_path, encoding="utf-8"))
            else:
                g = GLiNERBaseline(dataset="scierc", threshold=th)
                g.entity_types = DOMAINS[dom]["entity_types_for_prompt"]
                preds = [[n for n, _ in g.extract_entities(d["text"])]
                         for d in tqdm(docs, desc=f"{dom} th={th}")]
                json.dump(preds, open(pred_path, "w", encoding="utf-8"), ensure_ascii=False)
            f1 = micro_ner(nm, preds, gts, "fuzzy")["f1"]
            summary[dom]["gliner_by_threshold"][str(th)] = f1
            if f1 > best[1]:
                best = (th, f1)
        summary[dom]["gliner_best_threshold"] = best[0]
        summary[dom]["gliner_best_f1"] = best[1]
        # canonical cache at the best threshold, for the paired significance test
        src = rd / f"preds_gliner_{dom}_th{best[0]}.json"
        json.dump(json.load(open(src, encoding="utf-8")),
                  open(rd / f"preds_gliner_{dom}.json", "w", encoding="utf-8"), ensure_ascii=False)

        margin = (ours_f1 - best[1]) if ours_f1 is not None else float("nan")
        summary[dom]["margin_vs_best"] = margin
        print(f"{dom:<12} ours={ours_f1:.3f}  GLiNER@0.4={summary[dom]['gliner_by_threshold']['0.4']:.3f}"
              f"  GLiNER_best={best[1]:.3f}(th={best[0]})  margin_vs_best={margin:+.3f}")

    json.dump(summary, open(rd / "gliner_threshold_sweep_crossner.json", "w", encoding="utf-8"), indent=2)
    print("\nSaved -> gliner_threshold_sweep_crossner.json")
    vals = [v["margin_vs_best"] for v in summary.values() if v["margin_vs_best"] == v["margin_vs_best"]]
    if vals:
        print(f"Average margin against GLiNER at its BEST threshold: {sum(vals)/len(vals):+.4f}")
        print(f"Domains still won at best threshold: {sum(1 for v in vals if v > 0)}/{len(vals)}")


if __name__ == "__main__":
    main()

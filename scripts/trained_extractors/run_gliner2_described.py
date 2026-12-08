"""GLiNER2 on SciERC with type descriptions (round 2, 2026-10-16).

Question: does the schema-prompted model's conformance advantage on SciERC come from the
type definitions it reads, which the trained extractors did not receive? GLiNER2 accepts a
description for each label (schema.entities({label: description})). Here every SciERC type
receives the definition and examples that the language model's SciERC prompt gives it
(modules/entity_extractor.py, USER_PROMPT_SCIERC), verbatim. Everything else is identical to
run_gliner2_typed.py: same checkpoint, label names, thresholds, text, truncation, CPU,
include_confidence=True, and highest-confidence label per span at scoring time.

Output (new files only):
  data/results/scierc/preds_gliner2_described_scierc_th{th}.json   [[name, label, conf], ...]
  data/results/gliner2_described_log.json
Usage: python run_gliner2_described.py [--limit N]
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from baselines.gliner_baseline import SCIERC_ENTITY_TYPES
from run_gliner2_baseline import MODEL_ID, MAX_CHARS
from run_gliner2_typed import parse_typed

# label (as given to every trained extractor) -> description from the LLM's SciERC prompt
DESCRIPTIONS = {
    "task": 'Research problems/goals (e.g., "named entity recognition", "machine translation", "morphological analysis")',
    "method": 'Techniques, algorithms, models, systems (e.g., "BiLSTM-CRF", "attention mechanism", "random forest")',
    "metric": 'Evaluation measures (e.g., "F1", "BLEU", "accuracy", "precision", "recall")',
    "material": 'Datasets, corpora, benchmarks (e.g., "CoNLL-2003", "Penn Treebank", "ImageNet")',
    "other scientific term": 'Scientific concepts not fitting above (e.g., "embedding", "regularization")',
    "generic term": 'General reference terms (e.g., "model", "system", "approach", "framework")',
}
assert list(DESCRIPTIONS) == list(SCIERC_ENTITY_TYPES), SCIERC_ENTITY_TYPES
TH = ["0.1", "0.2", "0.3", "0.4", "0.5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    c = get_config()
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    texts = [(doc.text or "")[:MAX_CHARS] for doc in d.test]
    n = min(args.limit, len(texts)) if args.limit else len(texts)
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(MODEL_ID)
    log = {"model": MODEL_ID, "descriptions": DESCRIPTIONS, "device": "cpu", "thresholds": {}}
    for th in TH:
        out, t0 = [], time.time()
        for text in texts[:n]:
            try:
                res = model.extract_entities(text, DESCRIPTIONS, threshold=float(th),
                                             include_confidence=True)
                out.append(parse_typed(res))
            except Exception as e:
                out.append([])
                log.setdefault("errors", []).append(str(e)[:200])
        log["thresholds"][th] = {"docs": n, "n_entries": sum(len(x) for x in out),
                                 "seconds": round(time.time() - t0, 1)}
        print(f"th={th}: {n} docs, {sum(len(x) for x in out)} entries, {time.time()-t0:.0f}s", flush=True)
        if not args.limit:
            p = c.results_dir / "scierc" / f"preds_gliner2_described_scierc_th{th}.json"
            json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        else:
            print("  sample:", out[0][:6])
    if not args.limit:
        json.dump(log, open(c.results_dir / "gliner2_described_log.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

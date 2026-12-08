"""Re-run GLiNER2 with its type labels retained (round 2, 2026-10-15).

The original GLiNER2 runs (run_gliner2_baseline.py, run_gliner2_crossner.py) called
model.extract_entities(...) and kept only the span strings, discarding the label under
which GLiNER2 returns each span ({"entities": {label: [span, ...]}}). This script makes
the identical call (same checkpoint, same label list, same thresholds, same text, same
truncation, CPU) with include_confidence=True, and keeps the label and its confidence, so
GLiNER2 can enter the conformance comparison. GLiNER2 may return one span under several
labels; the scorer assigns each span its highest-confidence label (single-label decoding).

Validity control: for every document and threshold the recovered name list must equal
the stored name list (preds_gliner2_*_th*.json) exactly, in order. Mismatches are
counted and written to the log; a threshold whose names do not reproduce on >= 99% of
units is flagged and must not be used.

New files only (originals untouched):
  data/results/scierc/preds_gliner2_typed_scierc_th{th}.json
  data/results/crossner_multidomain/preds_gliner2_typed_{dom}_th{th}.json
  data/results/gliner2_typed_rerun_log.json

Usage: python run_gliner2_typed.py [--only scierc|crossner] [--limit N]
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # CPU, as the original runs
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from config import get_config
from modules.data_loader import load_dataset_split
from baselines.gliner_baseline import SCIERC_ENTITY_TYPES
from run_crossner_multidomain import load_crossner_domain, DOMAINS
from run_gliner2_baseline import MODEL_ID, MAX_CHARS, parse_result

CROSSNER = ["ai", "literature", "music", "politics", "science"]
TH_SCIERC = ["0.1", "0.2", "0.3", "0.4", "0.5"]
TH_CROSSNER = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def parse_typed(res):
    """Same traversal order as run_gliner2_baseline.parse_result, keeping the label."""
    if not isinstance(res, dict):
        return []
    block = res.get("entities", res)
    out = []
    if isinstance(block, dict):
        for label, spans in block.items():
            if isinstance(spans, list):
                for x in spans:
                    if isinstance(x, str):
                        name, conf = x, None
                    else:
                        name, conf = x.get("text", ""), x.get("confidence")
                    if name:
                        out.append([name, label, conf])
    return out


def bar(i, n, t0, label):
    el = time.time() - t0
    eta = el / max(i, 1) * (n - i)
    w = int(30 * i / n)
    print(f"\r  {label} [{'#' * w}{'.' * (30 - w)}] {i}/{n}  {el/60:.1f}m  eta {eta/60:.1f}m",
          end="", flush=True)


def run_set(model_box, label, texts, labels, th, stored_path, out_path, log, limit):
    if out_path.exists():
        typed = json.load(open(out_path, encoding="utf-8"))
        if len(typed) == len(texts):
            print(f"  {label} th={th}: cached", flush=True)
        else:
            typed = None
    else:
        typed = None
    if typed is None:
        if model_box[0] is None:
            from gliner2 import GLiNER2
            print(f"loading {MODEL_ID} (CPU) ...", flush=True)
            model_box[0] = GLiNER2.from_pretrained(MODEL_ID)
        model = model_box[0]
        typed, t0 = [], time.time()
        n = len(texts) if not limit else min(limit, len(texts))
        for i, text in enumerate(texts[:n]):
            try:
                res = model.extract_entities(text, labels, threshold=float(th),
                                             include_confidence=True)
                typed.append(parse_typed(res))
            except Exception:
                typed.append([])
            if (i + 1) % 10 == 0 or i + 1 == n:
                bar(i + 1, n, t0, f"{label} th={th}")
        print(flush=True)
        if not limit:
            json.dump(typed, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    stored = json.load(open(stored_path, encoding="utf-8"))
    n = len(typed)
    same = sum(1 for a, b in zip(stored[:n], typed) if list(a) == [x[0] for x in b])
    rate = same / n if n else 0.0
    log[f"{label}@{th}"] = {"units": n, "units_identical": same, "rate": rate,
                            "n_typed": sum(len(x) for x in typed),
                            "n_stored": sum(len(x) for x in stored[:n]),
                            "usable": rate >= 0.99}
    print(f"  {label} th={th}: names identical on {same}/{n} units ({rate:.3%})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke test on N units, nothing saved")
    args = ap.parse_args()
    c = get_config()
    res = c.results_dir
    log_path = res / "gliner2_typed_rerun_log.json"
    log = json.load(open(log_path, encoding="utf-8")) if log_path.exists() and not args.limit else {}
    model_box = [None]

    if args.only in ("", "scierc"):
        d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
        texts = [(doc.text or "")[:MAX_CHARS] for doc in d.test]
        for th in TH_SCIERC:
            run_set(model_box, "scierc", texts, SCIERC_ENTITY_TYPES, th,
                    res / "scierc" / f"preds_gliner2_scierc_th{th}.json",
                    res / "scierc" / f"preds_gliner2_typed_scierc_th{th}.json", log, args.limit)
            if not args.limit:
                json.dump(log, open(log_path, "w", encoding="utf-8"), indent=1)
    if args.only in ("", "crossner"):
        for dom in CROSSNER:
            docs = load_crossner_domain(dom, None)
            texts = [x["text"] for x in docs]
            labels = DOMAINS[dom]["entity_types_for_prompt"]
            for th in TH_CROSSNER:
                run_set(model_box, f"crossner_{dom}", texts, labels, th,
                        res / "crossner_multidomain" / f"preds_gliner2_{dom}_th{th}.json",
                        res / "crossner_multidomain" / f"preds_gliner2_typed_{dom}_th{th}.json",
                        log, args.limit)
                if not args.limit:
                    json.dump(log, open(log_path, "w", encoding="utf-8"), indent=1)
    print("\nlog ->", log_path)


if __name__ == "__main__":
    main()

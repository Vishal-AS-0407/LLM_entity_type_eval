"""Extend the SciERC threshold grids downward (round 2, 2026-10-16).

GLiNER-large peaked at 0.1, the lowest value of its SciERC grid, on every metric, and
GLiNER2 with type definitions peaked at 0.1 for detection. To confirm that each is reported
at its true best threshold, this runs lower thresholds with the identical settings:

  GLiNER-large  GLiNERBaseline(dataset="scierc"), thresholds 0.05, 0.03, 0.02, 0.01
                (typed output, same chunking as the original runs)
  GLiNER2       names and definitions (run_gliner2_described.DESCRIPTIONS), one pass at
                0.01 with confidences; any threshold >= 0.01 follows by filtering

--check-ref first compares GLiNER-large at 0.1 on --gpu with the stored typed file
(names and types per document) to show the device does not change the output.

Output: data/results/scierc/preds_gliner_typed_scierc_th{t}.json   (new t only)
        data/results/scierc/preds_gliner2_{names,described}_scierc_conf001.json
        data/results/scierc_low_thresholds_log.json
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--check-ref", action="store_true")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.gpu else ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from baselines.gliner_baseline import GLiNERBaseline, SCIERC_ENTITY_TYPES
from run_gliner2_baseline import MODEL_ID, MAX_CHARS
from run_gliner2_typed import parse_typed
from run_gliner2_described import DESCRIPTIONS

c = get_config()
RES = c.results_dir / "scierc"
docs = load_dataset_split("scierc", c.raw_dir, c.processed_dir).test


def gliner_large(th):
    g = GLiNERBaseline(dataset="scierc", threshold=th)
    g._load_model()
    if args.gpu:
        g._model = g._model.to("cuda")
    return [[list(x) for x in g.extract_entities(d.text)] for d in docs]


log = {"gpu": args.gpu}
if args.check_ref:
    ref = json.load(open(RES / "preds_gliner_typed_scierc_th0.1.json", encoding="utf-8"))
    got = gliner_large(0.1)
    same = sum([tuple(x) for x in a] == [tuple(x) for x in b] for a, b in zip(got, ref))
    print(f"check-ref GLiNER-large@0.1 gpu={args.gpu}: names+types identical {same}/{len(ref)}")
    sys.exit(0)

for th in ["0.05", "0.03", "0.02", "0.01"]:
    t0 = time.time()
    out = gliner_large(float(th))
    json.dump(out, open(RES / f"preds_gliner_typed_scierc_th{th}.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    log[f"gliner_large@{th}"] = {"entries": sum(len(x) for x in out), "seconds": round(time.time() - t0, 1)}
    print("GLiNER-large", th, log[f"gliner_large@{th}"], flush=True)

from gliner2 import GLiNER2
model = GLiNER2.from_pretrained(MODEL_ID)
if args.gpu:
    model = model.to("cuda")
for mode, labels in (("names", SCIERC_ENTITY_TYPES), ("described", DESCRIPTIONS)):
    t0 = time.time()
    out = [parse_typed(model.extract_entities((d.text or "")[:MAX_CHARS], labels, threshold=0.01,
                                              include_confidence=True)) for d in docs]
    json.dump(out, open(RES / f"preds_gliner2_{mode}_scierc_conf001.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    log[f"gliner2_{mode}@0.01"] = {"entries": sum(len(x) for x in out), "seconds": round(time.time() - t0, 1)}
    print("GLiNER2", mode, log[f"gliner2_{mode}@0.01"], flush=True)
json.dump(log, open(c.results_dir / "scierc_low_thresholds_log.json", "w", encoding="utf-8"), indent=1)

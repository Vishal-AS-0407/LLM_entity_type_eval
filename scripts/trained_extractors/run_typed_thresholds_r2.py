"""Typed baseline outputs at every threshold of the sweep (round 2, 2026-10-15).

The paper reports each trained extractor at the threshold that maximizes its own score,
per metric. For detection the untyped caches cover the whole sweep, but typed output
(needed for conformance) was cached at one threshold only for three cases:
  GLiNER-large on DocRED (0.3), GLiNER-large on GENIA (0.4), NuNER Zero on SciERC (0.01).
This script re-runs those extractors with run_r2_typed_baselines.py's own job settings
(same extractor factory, entity types, chunking and NuNER span merge) at the remaining
thresholds, keeping the type.

Validity control: for every threshold the recovered name list must match the stored
untyped cache (preds_*_th{t}.json) on >= 99% of units; results are written to
data/results/typed_thresholds_r2_log.json with the flag "usable".

--gpu moves the model to CUDA (the original runs used the CPU); the validity control
decides whether the GPU output is the same system. --check-ref compares the first
--limit units against the existing typed cache at the reference threshold, names AND types.

New files only:  data/results/<dir>/r2b_preds_typed_<system>_<dataset>_th{t}.jsonl
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True, choices=["gliner_docred", "gliner_genia", "nuner_scierc"])
ap.add_argument("--th", nargs="+", required=True)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--check-ref", action="store_true")
args = ap.parse_args()
if args.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, str(Path(__file__).parent))
import run_r2_typed_baselines as R2  # noqa: E402  (sets HF offline, CPU default)
import analysis_common as ac  # noqa: E402

RES = R2.RESULTS
SPEC = {
    "gliner_docred": ("docred", "gliner_docred", "preds_gliner_docred_th{t}.json",
                      "v7_preds_typed_gliner_docred_th0.3.jsonl", "0.3"),
    "gliner_genia": ("genia", "gliner_genia", "preds_gliner_genia_th{t}.json",
                     "v7_preds_typed_gliner_genia_th0.4.jsonl", "0.4"),
    "nuner_scierc": ("scierc", "nuner_scierc", "preds_nuner_scierc_th{t}.json",
                     "v7_preds_typed_nuner_scierc_th0.01.jsonl", "0.01"),
}
folder, stem, shipped_pat, ref_file, ref_th = SPEC[args.job]
ids, texts, gold = R2.JOBS[args.job]["docs"]()


def make(th):
    th = float(th)
    if args.job == "gliner_docred":
        from baselines.gliner_baseline import GLiNERBaseline
        g = GLiNERBaseline(dataset="docred", threshold=th)
        g._load_model()
        if args.gpu:
            g._model = g._model.to("cuda")
        return lambda text: [[n, t] for n, t in g.extract_entities(text)]
    if args.job == "gliner_genia":
        from baselines.gliner_baseline import GLiNERBaseline
        g = GLiNERBaseline(dataset="scierc", threshold=th)
        g.entity_types = ["DNA", "RNA", "protein", "cell line", "cell type"]
        g._load_model()
        if args.gpu:
            g._model = g._model.to("cuda")
        return lambda text: [[n, t] for n, t in g.extract_entities(text)]
    from gliner import GLiNER
    from run_nuner_baseline import merge_entities, MODEL_ID
    from baselines.gliner_baseline import SCIERC_ENTITY_TYPES
    model = GLiNER.from_pretrained(MODEL_ID)
    if args.gpu:
        model = model.to("cuda")

    def run(text):
        raw = sorted(model.predict_entities(text, SCIERC_ENTITY_TYPES, threshold=th),
                     key=lambda e: e["start"])
        return [[e["text"], e["label"]] for e in merge_entities(raw, text)]
    return run


def names(doc):
    return [ac.norm(x[0] if isinstance(x, (list, tuple)) else x) for x in doc]


log_path = RES / "typed_thresholds_r2_log.json"
log = json.load(open(log_path, encoding="utf-8")) if log_path.exists() and not args.limit else {}
n = min(args.limit, len(texts)) if args.limit else len(texts)

if args.check_ref:
    ref = {}
    for line in open(RES / folder / ref_file, encoding="utf-8"):
        r = json.loads(line)
        ref[int(r["key"])] = [(str(e[0]), str(e[1])) for e in r["result"]["entities"]]
    fn = make(ref_th)
    same_names = same_types = 0
    t0 = time.time()
    for i in range(n):
        got = [(str(a), str(b)) for a, b in fn(texts[i])]
        same_names += [ac.norm(a) for a, _ in got] == [ac.norm(a) for a, _ in ref[i]]
        same_types += got == ref[i]
    print(f"check-ref {args.job}@{ref_th} gpu={args.gpu}: names identical {same_names}/{n}, "
          f"names+types identical {same_types}/{n}, {time.time()-t0:.0f}s")
    sys.exit(0)

for th in args.th:
    out = RES / folder / f"r2b_preds_typed_{stem}_th{th}.jsonl"
    done = {}
    if out.exists() and not args.limit:
        for line in open(out, encoding="utf-8"):
            r = json.loads(line)
            done[int(r["key"])] = r["result"]["entities"]
    fn = None
    t0 = time.time()
    with open(out, "a", encoding="utf-8") if not args.limit else open(os.devnull, "w") as f:
        for i in range(n):
            if i in done:
                continue
            if fn is None:
                fn = make(th)
            ents = fn(texts[i])
            done[i] = ents
            f.write(json.dumps({"key": str(i), "result": {"entities": ents}}, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {args.job}@{th} {i+1}/{n} {el/60:.1f}m", flush=True)
    sp = RES / folder / shipped_pat.format(t=th)
    if args.job == "gliner_docred" and th == "0.4":
        sp = RES / folder / "preds_gliner_docred.json"     # the 0.4 file has no suffix
    shipped = json.load(open(sp, encoding="utf-8"))
    same = sum(names(shipped[i]) == names(done[i]) for i in range(n))
    rate = same / n
    print(f"{args.job}@{th}: names identical on {same}/{n} units ({rate:.3%})", flush=True)
    if not args.limit:
        # re-read: several jobs may run in parallel and share the log
        log = json.load(open(log_path, encoding="utf-8")) if log_path.exists() else {}
        log[f"{args.job}@{th}"] = {"units": n, "units_identical": same, "rate": rate,
                                   "gpu": args.gpu, "usable": rate >= 0.99,
                                   "file": out.name}
        json.dump(log, open(log_path, "w", encoding="utf-8"), indent=1)

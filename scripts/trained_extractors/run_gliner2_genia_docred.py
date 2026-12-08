"""GLiNER2 on GENIA and DocRED, with and without type descriptions (round 2, 2026-10-16).

Extends GLiNER2 (fastino/gliner2-base-v1) to the two benchmarks where it had not been run,
on the full evaluation data (GENIA test, 3,856 sentences; DocRED dev, 998 documents).

  names        the type labels given to GLiNER-large on that benchmark
  described    the same labels, each with the definition the language model's prompt
               gives for that type (verbatim from run_genia_gptoss.py and
               modules/entity_extractor.py)

One pass per (benchmark, mode) at threshold 0.1 with include_confidence=True. Output at a
higher threshold t equals this output filtered to confidence >= t: verified on all 100
SciERC documents at t = 0.2, 0.3, 0.4, 0.5 (identical lists). DocRED documents longer than
1,800 characters are split with the same chunking as the GLiNER-large baseline
(GLiNERBaseline._chunk_text, 1,800 characters, 200 overlap).

Output: data/results/{genia,docred}/preds_gliner2_{names,described}_{genia,docred}_conf.json
        each document: [[name, label, confidence], ...]
Usage:  python run_gliner2_genia_docred.py [--gpu] [--limit N] [--only genia|docred]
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
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--only", default="")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.gpu else ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from run_gliner2_baseline import MODEL_ID
from run_gliner2_typed import parse_typed
from baselines.gliner_baseline import GLiNERBaseline, DOCRED_ENTITY_TYPES

GENIA_NAMES = ["DNA", "RNA", "protein", "cell line", "cell type"]
GENIA_DESC = {
    "DNA": "gene sequences, gene regions, promoters, regulatory elements, DNA constructs",
    "RNA": "mRNA, tRNA, rRNA, snRNA, viral RNA, RNA transcripts",
    "protein": "proteins, protein complexes, receptors, enzymes, antibodies, cytokines",
    "cell line": "established laboratory cell lines (e.g., HeLa, Jurkat, NIH 3T3)",
    "cell type": "naturally occurring cell types (e.g., T cell, macrophage, fibroblast)",
}
DOCRED_DESC = {
    "person": 'people, individually named persons (e.g., "Albert Einstein", "Merkel")',
    "organization": "organizations, companies, institutions, bands, teams, agencies",
    "location": "locations, countries, cities, regions, geographic and political places",
    "time": 'dates, years, periods, temporal expressions (e.g., "1994", "3 March 2001")',
    "number": "numeric quantities, counts, measurements, ordinals",
    "miscellaneous": "named entities that fit none of the above (e.g., events, works, nationalities, products)",
}
assert list(GENIA_DESC) == GENIA_NAMES and list(DOCRED_DESC) == list(DOCRED_ENTITY_TYPES)


def texts_for(bench):
    if bench == "genia":
        from run_genia_eval import load_genia_docs
        return [d["text"] for d in load_genia_docs(10 ** 9)]
    from modules.data_loader import load_dataset_split
    c = get_config()
    return [doc.text for doc in load_dataset_split("docred", c.raw_dir, c.processed_dir).test]


def main():
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(MODEL_ID)
    if args.gpu:
        model = model.to("cuda")
    chunker = GLiNERBaseline(dataset="docred")
    res_dir = get_config().results_dir
    log_p = res_dir / "gliner2_genia_docred_log.json"
    log = json.load(open(log_p, encoding="utf-8")) if log_p.exists() and not args.limit else {}
    for bench, names, desc in (("genia", GENIA_NAMES, GENIA_DESC), ("docred", list(DOCRED_ENTITY_TYPES), DOCRED_DESC)):
        if args.only and args.only != bench:
            continue
        texts = texts_for(bench)
        n = min(args.limit, len(texts)) if args.limit else len(texts)
        for mode, labels in (("names", names), ("described", desc)):
            out, t0 = [], time.time()
            for i, text in enumerate(texts[:n]):
                chunks = chunker._chunk_text(text, 1800, 200) if len(text) > 1800 else [text]
                ents = []
                for ch in chunks:
                    r = model.extract_entities(ch, labels, threshold=0.1, include_confidence=True)
                    ents.extend(parse_typed(r))
                out.append(ents)
                if (i + 1) % 500 == 0:
                    print(f"  {bench}/{mode} {i+1}/{n} {time.time()-t0:.0f}s", flush=True)
            secs = time.time() - t0
            print(f"{bench}/{mode}: {n} units, {sum(len(x) for x in out)} entries, {secs:.0f}s", flush=True)
            if args.limit:
                print("  sample:", out[0][:5])
                continue
            p = res_dir / bench / f"preds_gliner2_{mode}_{bench}_conf.json"
            json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
            log[f"{bench}/{mode}"] = {"units": n, "entries": sum(len(x) for x in out),
                                      "seconds": round(secs, 1), "gpu": args.gpu, "file": p.name,
                                      "labels": labels}
            json.dump(log, open(log_p, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

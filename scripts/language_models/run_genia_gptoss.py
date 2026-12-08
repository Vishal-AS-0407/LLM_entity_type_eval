"""
Resumable gpt-oss LLM arm for GENIA (JNLPBA) biomedical NER, full 3856-sentence test set.
Reuses load_genia_docs + NERMetrics; GLiNER numbers pulled from the backup (no GPU).

Usage:
  python run_genia_gptoss.py --model openai/gpt-oss-120b            # full test set
  python run_genia_gptoss.py --model openai/gpt-oss-120b --max-docs 200
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
load_dotenv()

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_genia_eval import load_genia_docs
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached

SYSTEM_PROMPT = (
    "You are an expert biomedical named entity recognition system. "
    "Extract named entities from biomedical text using EXACTLY these entity types:\n"
    "- DNA: gene sequences, gene regions, promoters, regulatory elements, DNA constructs\n"
    "- RNA: mRNA, tRNA, rRNA, snRNA, viral RNA, RNA transcripts\n"
    "- protein: proteins, protein complexes, receptors, enzymes, antibodies, cytokines\n"
    "- cell_line: established laboratory cell lines (e.g., HeLa, Jurkat, NIH 3T3)\n"
    "- cell_type: naturally occurring cell types (e.g., T cell, macrophage, fibroblast)\n\n"
    "Return ONLY valid JSON: "
    "{\"entities\": [{\"name\": \"verbatim_span\", \"type\": \"entity_type\"}]}\n"
    "If no entities found: {\"entities\": []}"
)


def model_tag(model, effort):
    base = re.sub(r"[^a-zA-Z0-9._-]", "-", model.split("/")[-1])
    return f"{base}-{effort}" if effort else base


def micro(ner_metrics, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = ner_metrics.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-docs", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    client = build_client(settings)
    model = settings["model"]
    tag = model_tag(model, settings["effort"])
    print(f"Provider={settings['provider']} model={model} effort={settings['effort']}")

    config = get_config()
    results_dir = config.results_dir / "genia"
    results_dir.mkdir(parents=True, exist_ok=True)
    backup = config.base_dir / "data" / "results_backup_gpt4o" / "genia" / "genia_eval.json"

    docs = load_genia_docs(args.max_docs)
    gts = [[n for n, _ in d["entities"]] for d in docs]
    indexed = list(enumerate(docs))

    def work_fn(item):
        idx, doc = item
        parsed = chat_json(client, model, SYSTEM_PROMPT,
                           f"Extract biomedical entities from:\n\n{doc['text']}",
                           max_tokens=2048, temperature=0.1, effort=settings["effort"])
        if "__error__" in parsed:
            return {"entities": [], "__error__": parsed["__error__"]}
        ents = [[str(e["name"]).strip(), str(e.get("type", "")).strip()]
                for e in parsed.get("entities", []) or []
                if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()]
        return {"entities": ents}

    cache_path = results_dir / f"llm_cache_{tag}.jsonl"
    t0 = time.time()
    done = run_cached(indexed, key_fn=lambda it: str(it[0]), work_fn=work_fn,
                      cache_path=cache_path, max_workers=args.workers, desc=f"genia:{tag}")
    elapsed = time.time() - t0

    preds = [[e[0] for e in done.get(str(i), {"entities": []}).get("entities", [])]
             for i in range(len(docs))]

    ner_metrics = NERMetrics()
    exact = micro(ner_metrics, preds, gts, "exact")
    lenient = micro(ner_metrics, preds, gts, "contains")
    fuzzy = micro(ner_metrics, preds, gts, "fuzzy")

    gliner = None
    if backup.exists():
        with open(backup) as f:
            gliner = json.load(f)

    out = {
        "dataset": "genia_jnlpba",
        "n_sentences": len(docs),
        "n_gt_entities": sum(len(g) for g in gts),
        "model": model, "effort": settings["effort"],
        "llm": {"exact": exact, "lenient": lenient, "fuzzy": fuzzy,
                "inference_seconds": elapsed},
        "gliner_backup": gliner,
    }
    with open(results_dir / f"genia_eval_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nGENIA {tag}: exact F1={exact['f1']:.3f} (P={exact['precision']:.3f} "
          f"R={exact['recall']:.3f}) | lenient F1={lenient['f1']:.3f} | n={len(docs)}")


if __name__ == "__main__":
    main()

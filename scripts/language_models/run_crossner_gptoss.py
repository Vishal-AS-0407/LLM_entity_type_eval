"""
Resumable gpt-oss (open-weight) LLM arm for CrossNER 5-domain evaluation.
Reuses the domain configs / loaders / metrics from run_crossner_multidomain and the
cached GLiNER numbers from the backup (no GPU needed). Only the LLM extraction is
regenerated, with per-sentence checkpointing.

Usage:
  python run_crossner_gptoss.py --model openai/gpt-oss-120b
  python run_crossner_gptoss.py --model openai/gpt-oss-120b --domains ai politics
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
from run_crossner_multidomain import DOMAINS, load_crossner_domain, micro_ner
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached


def model_tag(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "-", model.split("/")[-1])


def build_prompt(domain_name, entity_types):
    type_list = "\n".join(f"- {t}" for t in entity_types)
    system = (
        f"You are an expert named entity recognition system for {domain_name} domain text. "
        f"Extract named entities using EXACTLY these entity types:\n{type_list}\n\n"
        "Return ONLY valid JSON: "
        "{\"entities\": [{\"name\": \"verbatim_span\", \"type\": \"entity_type\"}]}\n"
        "If no entities: {\"entities\": []}"
    )
    return system


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS.keys()))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    client = build_client(settings)
    model = settings["model"]
    tag = model_tag(model)
    print(f"Provider={settings['provider']} model={model} effort={settings['effort']}")

    config = get_config()
    results_dir = config.results_dir / "crossner_multidomain"
    results_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = config.base_dir / "data" / "results_backup_gpt4o" / "crossner_multidomain"
    ner_metrics = NERMetrics()

    combined = {}
    for domain in args.domains:
        cfg = DOMAINS[domain]
        docs = load_crossner_domain(domain, args.max_docs)
        gt_entities = [[name for name, _ in d["entities"]] for d in docs]
        total_gt = sum(len(g) for g in gt_entities)
        system = build_prompt(domain, cfg["entity_types_for_prompt"])

        # index docs for stable keys
        indexed = list(enumerate(docs))

        def work_fn(item):
            idx, doc = item
            parsed = chat_json(client, model, system,
                               f"Extract entities from:\n\n{doc['text']}",
                               max_tokens=2048, temperature=0.1, effort=settings["effort"])
            if "__error__" in parsed:
                return {"entities": [], "__error__": parsed["__error__"]}
            ents = [[str(e["name"]).strip(), str(e.get("type", "")).strip()]
                    for e in parsed.get("entities", []) or []
                    if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()]
            return {"entities": ents}

        cache_path = results_dir / f"llm_cache_{domain}_{tag}.jsonl"
        t0 = time.time()
        done = run_cached(indexed, key_fn=lambda it: f"{domain}:{it[0]}", work_fn=work_fn,
                          cache_path=cache_path, max_workers=args.workers,
                          desc=f"crossner:{domain}:{tag}")
        elapsed = time.time() - t0

        llm_preds = []
        for idx, _ in indexed:
            r = done.get(f"{domain}:{idx}", {"entities": []})
            llm_preds.append([e[0] for e in r.get("entities", [])])

        strict = micro_ner(ner_metrics, llm_preds, gt_entities, "fuzzy")
        lenient = micro_ner(ner_metrics, llm_preds, gt_entities, "contains")

        # pull cached GLiNER from backup
        gliner_res = None
        bpath = backup_dir / f"{domain}_eval.json"
        if bpath.exists():
            with open(bpath) as f:
                bk = json.load(f)
            gliner_res = bk.get("results", {}).get("gliner")

        domain_out = {
            "domain": domain,
            "n_docs": len(docs),
            "n_gt_entities": total_gt,
            "n_domain_specific_types": len(cfg["domain_specific_tags"]),
            "n_standard_types": len(cfg["standard_tags"]),
            "results": {
                "gliner": gliner_res,
                f"llm_{tag}": {"strict": strict, "lenient": lenient,
                               "inference_seconds": elapsed, "model": model},
            },
        }
        with open(results_dir / f"{domain}_eval_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(domain_out, f, indent=2)
        combined[domain] = domain_out
        gl_f1 = gliner_res["strict"]["f1"] if gliner_res else float("nan")
        print(f"  [{domain}] GLiNER F1={gl_f1:.3f}  {tag} F1={strict['f1']:.3f} "
              f"(P={strict['precision']:.3f} R={strict['recall']:.3f})  n={len(docs)}")

    with open(results_dir / f"all_domains_eval_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    # summary
    print("\n=== CrossNER summary (%s) ===" % tag)
    tot_gl = tot_llm = n = 0.0
    for d, r in combined.items():
        gl = r["results"]["gliner"]["strict"]["f1"] if r["results"]["gliner"] else 0
        llm = r["results"][f"llm_{tag}"]["strict"]["f1"]
        tot_gl += gl; tot_llm += llm; n += 1
        print(f"  {d:12s} GLiNER={gl:.3f}  LLM={llm:.3f}  margin={llm-gl:+.3f}")
    if n:
        print(f"  {'AVERAGE':12s} GLiNER={tot_gl/n:.3f}  LLM={tot_llm/n:.3f}  margin={(tot_llm-tot_gl)/n:+.3f}")


if __name__ == "__main__":
    main()

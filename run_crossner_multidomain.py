"""
CrossNER multi-domain evaluation — all 5 domains: AI, Literature, Music, Politics, Science.

Dataset: extraordinarylab/cross-ner (HuggingFace) — string BIO tags, 350–541 val sentences per domain.

Tests the boundary condition: GPT-4o ontology-aligned wins on specialized domains
(non-standard entity types absent from NER training), GLiNER wins on standard domains.

Prediction:
  Specialized (AI, Literature, Music, Science) → GPT-4o should win
  Standard (Politics) → GLiNER should win

Usage:
    python run_crossner_multidomain.py --skip-llm       # GLiNER only (free, ~10 min)
    python run_crossner_multidomain.py                  # GLiNER + GPT-4o (~$5-8 API)
    python run_crossner_multidomain.py --domains science literature   # subset
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from evaluation.ner_metrics import NERMetrics
from baselines.gliner_baseline import GLiNERBaseline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("crossner_multidomain")


# ── Domain configurations ────────────────────────────────────────────────────
# Source: extraordinarylab/cross-ner (HuggingFace)
# Tags are strings: "O", "B-TYPE", "I-TYPE"

DOMAINS = {
    "ai": {
        "hf_dataset": "extraordinarylab/cross-ner",
        "hf_config": "ai",
        "entity_types_for_prompt": [
            "algorithm", "research field", "metric", "task", "product",
            "programming language", "researcher", "university", "country",
            "location", "organization", "conference", "miscellaneous", "person",
        ],
        "tag_to_type": {
            "ALGORITHM": "algorithm", "FIELD": "research field", "METRICS": "metric",
            "TASK": "task", "PRODUCT": "product", "PROGRAMLANGUAGE": "programming language",
            "RESEARCHER": "researcher", "UNIVERSITY": "university", "COUNTRY": "country",
            "LOCATION": "location", "ORGANISATION": "organization",
            "CONFERENCE": "conference", "MISC": "miscellaneous", "PERSON": "person",
        },
        "domain_specific_tags": {"ALGORITHM", "FIELD", "METRICS", "TASK", "PRODUCT",
                                  "PROGRAMLANGUAGE", "RESEARCHER"},
        "standard_tags": {"COUNTRY", "LOCATION", "ORGANISATION", "PERSON", "MISC",
                          "UNIVERSITY", "CONFERENCE"},
    },
    "literature": {
        "hf_dataset": "extraordinarylab/cross-ner",
        "hf_config": "literature",
        "entity_types_for_prompt": [
            "book", "writer", "award", "poem", "event", "magazine",
            "literary genre", "country", "location", "organization",
            "person", "miscellaneous",
        ],
        "tag_to_type": {
            "BOOK": "book", "WRITER": "writer", "AWARD": "award", "POEM": "poem",
            "EVENT": "event", "MAGAZINE": "magazine", "LITERARYGENRE": "literary genre",
            "COUNTRY": "country", "LOCATION": "location", "ORGANISATION": "organization",
            "PERSON": "person", "MISC": "miscellaneous",
        },
        "domain_specific_tags": {"BOOK", "WRITER", "POEM", "LITERARYGENRE", "MAGAZINE"},
        "standard_tags": {"COUNTRY", "LOCATION", "ORGANISATION", "PERSON", "EVENT",
                          "AWARD", "MISC"},
    },
    "music": {
        "hf_dataset": "extraordinarylab/cross-ner",
        "hf_config": "music",
        "entity_types_for_prompt": [
            "music artist", "song", "band", "album", "musical instrument", "award",
            "event", "country", "location", "organization", "person",
            "music genre", "miscellaneous",
        ],
        "tag_to_type": {
            "MUSICALARTIST": "music artist", "SONG": "song", "BAND": "band",
            "ALBUM": "album", "MUSICALINSTRUMENT": "musical instrument",
            "MUSICGENRE": "music genre", "AWARD": "award", "EVENT": "event",
            "COUNTRY": "country", "LOCATION": "location", "ORGANISATION": "organization",
            "PERSON": "person", "MISC": "miscellaneous",
        },
        "domain_specific_tags": {"MUSICALARTIST", "SONG", "BAND", "ALBUM",
                                  "MUSICALINSTRUMENT", "MUSICGENRE"},
        "standard_tags": {"COUNTRY", "LOCATION", "ORGANISATION", "PERSON", "EVENT",
                          "AWARD", "MISC"},
    },
    "politics": {
        "hf_dataset": "extraordinarylab/cross-ner",
        "hf_config": "politics",
        "entity_types_for_prompt": [
            "politician", "election", "political party", "event", "country",
            "location", "organization", "person", "miscellaneous",
        ],
        "tag_to_type": {
            "POLITICIAN": "politician", "ELECTION": "election", "PARTY": "political party",
            "EVENT": "event", "COUNTRY": "country", "LOCATION": "location",
            "ORGANISATION": "organization", "PERSON": "person", "MISC": "miscellaneous",
        },
        "domain_specific_tags": {"POLITICIAN", "ELECTION", "PARTY"},
        "standard_tags": {"COUNTRY", "LOCATION", "ORGANISATION", "PERSON", "EVENT", "MISC"},
    },
    "science": {
        "hf_dataset": "extraordinarylab/cross-ner",
        "hf_config": "science",
        "entity_types_for_prompt": [
            "scientist", "university", "discipline", "enzyme", "protein",
            "chemical element", "chemical compound", "astronomical object",
            "academic journal", "event", "theory", "award",
            "country", "location", "organization", "person", "miscellaneous",
        ],
        "tag_to_type": {
            "SCIENTIST": "scientist", "UNIVERSITY": "university",
            "DISCIPLINE": "discipline", "ENZYME": "enzyme", "PROTEIN": "protein",
            "CHEMICALELEMENT": "chemical element", "CHEMICALCOMPOUND": "chemical compound",
            "ASTRONOMICALOBJECT": "astronomical object", "ACADEMICJOURNAL": "academic journal",
            "EVENT": "event", "THEORY": "theory", "AWARD": "award",
            "COUNTRY": "country", "LOCATION": "location", "ORGANISATION": "organization",
            "PERSON": "person", "MISC": "miscellaneous",
        },
        "domain_specific_tags": {"SCIENTIST", "DISCIPLINE", "ENZYME", "PROTEIN",
                                  "CHEMICALELEMENT", "CHEMICALCOMPOUND",
                                  "ASTRONOMICALOBJECT", "ACADEMICJOURNAL", "THEORY"},
        "standard_tags": {"COUNTRY", "LOCATION", "ORGANISATION", "PERSON",
                          "UNIVERSITY", "EVENT", "AWARD", "MISC"},
    },
}


def _tag_key(tag):
    """Fold a BIO tag surface to a form that survives punctuation and spelling drift.

    The maps above were written against tag surfaces with no underscores
    (MUSICALARTIST, CHEMICALELEMENT) while the HuggingFace copy actually loaded,
    extraordinarylab/cross-ner, writes MUSICAL_ARTIST and CHEMICAL_ELEMENT. A plain
    dict lookup misses every one of those and silently falls through to
    raw_type.lower(), which yields "musical_artist" where the prompt says
    "music artist" -- a type the scorer can never credit.
    """
    return "".join(ch for ch in tag.upper() if ch.isalnum())


# Differences a character fold cannot reconcile: British/American spelling and an
# abbreviation. Written as normalised key -> normalised key so both surfaces resolve.
_TAG_SYNONYMS = {
    "ORGANIZATION": "ORGANISATION",
    "PROGRAMMINGLANGUAGE": "PROGRAMLANGUAGE",
}


def resolve_tag(raw_type, tag_to_type):
    """Map a raw BIO tag to the prompt's natural-language type name.

    Returns (mapped_type, matched) so callers can assert that nothing fell through
    rather than discovering it later as a phantom type error.
    """
    folded = {_tag_key(k): v for k, v in tag_to_type.items()}
    key = _tag_key(raw_type)
    key = _TAG_SYNONYMS.get(key, key)
    if key in folded:
        return folded[key], True
    return raw_type.lower().replace("_", " "), False


def load_crossner_domain(domain_name: str, max_docs: int = None):
    """Load CrossNER domain from HuggingFace. Returns list of {text, entities} dicts."""
    cfg = DOMAINS[domain_name]
    tag_to_type = cfg["tag_to_type"]
    unmapped = set()

    logger.info(f"Loading CrossNER '{domain_name}' from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset(cfg["hf_dataset"], cfg["hf_config"])
    split = "validation" if "validation" in ds else list(ds.keys())[0]
    data = list(ds[split])
    if max_docs:
        data = data[:max_docs]

    docs = []
    for item in data:
        tokens = item["tokens"]
        tags = item["ner_tags"]
        text = " ".join(tokens)

        entities = []
        i = 0
        while i < len(tags):
            tag = tags[i] if isinstance(tags[i], str) else str(tags[i])
            if tag.startswith("B-"):
                raw_type = tag[2:]  # remove "B-"
                mapped_type, matched = resolve_tag(raw_type, tag_to_type)
                if not matched:
                    unmapped.add(raw_type)
                span_tokens = [tokens[i]]
                j = i + 1
                i_prefix = "I-" + raw_type
                while j < len(tags):
                    next_tag = tags[j] if isinstance(tags[j], str) else str(tags[j])
                    if next_tag == i_prefix:
                        span_tokens.append(tokens[j])
                        j += 1
                    else:
                        break
                name = " ".join(span_tokens)
                if len(name) > 1:
                    entities.append((name, mapped_type))
                i = j
            else:
                i += 1

        docs.append({"text": text, "tokens": tokens, "entities": entities})

    total_ents = sum(len(d["entities"]) for d in docs)
    logger.info(f"  Loaded {len(docs)} sentences, {total_ents} GT entities")
    if unmapped:
        logger.warning(
            "  %s: %d gold tag(s) not in tag_to_type, using a fallback name: %s. "
            "Any type-aware score on this domain will count these as errors.",
            domain_name, len(unmapped), sorted(unmapped))
    return docs


def extract_gpt4o(docs, domain_name: str, entity_types: list, api_key: str,
                  model: str = "gpt-4o"):
    """Run ontology-aligned GPT-4o extraction."""
    import openai
    client = openai.OpenAI(api_key=api_key)

    type_list = "\n".join(f"- {t}" for t in entity_types)
    system_prompt = (
        f"You are an expert named entity recognition system for {domain_name} domain text. "
        f"Extract named entities using EXACTLY these entity types:\n{type_list}\n\n"
        "Return ONLY valid JSON: "
        "{\"entities\": [{\"name\": \"verbatim_span\", \"type\": \"entity_type\"}]}\n"
        "If no entities: {\"entities\": []}"
    )

    results = []
    from tqdm import tqdm
    for doc in tqdm(docs, desc=f"GPT-4o {domain_name}"):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",
                     "content": f"Extract entities from:\n\n{doc['text']}"},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = json.loads(resp.choices[0].message.content)
            ents = [
                (e["name"].strip(), e.get("type", ""))
                for e in raw.get("entities", [])
                if isinstance(e.get("name"), str) and e["name"].strip()
            ]
        except Exception as ex:
            logger.warning(f"GPT-4o error: {ex}")
            ents = []
        results.append(ents)
    return results


def micro_ner(ner_metrics, pred_docs, gt_docs, match_mode):
    total_tp = total_fp = total_fn = 0
    for pred, gt in zip(pred_docs, gt_docs):
        r = ner_metrics.compute(pred, gt, match_mode=match_mode)
        total_tp += r["tp"]
        total_fp += r["fp"]
        total_fn += r["fn"]
    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": total_tp, "fp": total_fp, "fn": total_fn}


def evaluate_domain(domain_name: str, skip_llm: bool = False, max_docs=None):
    config = get_config()
    cfg = DOMAINS[domain_name]
    ner_metrics = NERMetrics()

    docs = load_crossner_domain(domain_name, max_docs)
    gt_entities = [[name for name, _ in d["entities"]] for d in docs]
    total_gt = sum(len(g) for g in gt_entities)
    logger.info(f"{domain_name}: {len(docs)} docs, {total_gt} GT entities, "
                f"{len(cfg['domain_specific_tags'])} specialized types, "
                f"{len(cfg['standard_tags'])} standard types")

    domain_results = {
        "domain": domain_name,
        "n_docs": len(docs),
        "n_gt_entities": total_gt,
        "n_domain_specific_types": len(cfg["domain_specific_tags"]),
        "n_standard_types": len(cfg["standard_tags"]),
        "results": {},
    }

    # ── GLiNER ────────────────────────────────────────────────────────────
    logger.info(f"  Running GLiNER on {domain_name}...")
    gliner = GLiNERBaseline(dataset="scierc", threshold=0.4)
    gliner.entity_types = cfg["entity_types_for_prompt"]

    gliner_preds = []
    t0 = time.time()
    from tqdm import tqdm
    for doc in tqdm(docs, desc=f"GLiNER {domain_name}"):
        ents = gliner.extract_entities(doc["text"])
        gliner_preds.append([name for name, _ in ents])
    gliner_time = time.time() - t0

    g_strict = micro_ner(ner_metrics, gliner_preds, gt_entities, "fuzzy")
    g_lenient = micro_ner(ner_metrics, gliner_preds, gt_entities, "contains")
    domain_results["results"]["gliner"] = {
        "strict": g_strict, "lenient": g_lenient,
        "inference_seconds": gliner_time,
    }
    logger.info(f"  GLiNER: P={g_strict['precision']:.3f} R={g_strict['recall']:.3f} "
                f"F1={g_strict['f1']:.3f} (strict) | lenient F1={g_lenient['f1']:.3f}")

    # ── GPT-4o ────────────────────────────────────────────────────────────
    if not skip_llm:
        if not config.openai_api_key:
            logger.warning("  OPENAI_API_KEY not set — skipping GPT-4o")
        else:
            logger.info(f"  Running GPT-4o on {domain_name}...")
            t0 = time.time()
            llm_raw = extract_gpt4o(docs, domain_name, cfg["entity_types_for_prompt"],
                                     config.openai_api_key, config.openai_model)
            llm_time = time.time() - t0
            llm_preds = [[e[0] for e in d] for d in llm_raw]

            l_strict = micro_ner(ner_metrics, llm_preds, gt_entities, "fuzzy")
            l_lenient = micro_ner(ner_metrics, llm_preds, gt_entities, "contains")
            domain_results["results"]["gpt4o"] = {
                "strict": l_strict, "lenient": l_lenient,
                "inference_seconds": llm_time,
            }
            logger.info(f"  GPT-4o: P={l_strict['precision']:.3f} R={l_strict['recall']:.3f} "
                        f"F1={l_strict['f1']:.3f} (strict) | lenient F1={l_lenient['f1']:.3f}")

    return domain_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true",
                        help="Run GLiNER only (free, no API cost)")
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS.keys()),
                        choices=list(DOMAINS.keys()),
                        help="Domains to evaluate (default: all 5)")
    parser.add_argument("--max-docs", type=int, default=None,
                        help="Max docs per domain (default: use full validation set)")
    args = parser.parse_args()

    config = get_config()
    results_dir = config.results_dir / "crossner_multidomain"
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("CrossNER Multi-Domain Boundary Condition Evaluation")
    logger.info(f"Domains: {args.domains}  |  Skip LLM: {args.skip_llm}")
    logger.info("=" * 70)

    all_results = {}

    for domain in args.domains:
        logger.info(f"\n{'='*55}")
        logger.info(f"  DOMAIN: {domain.upper()}")
        logger.info(f"{'='*55}")

        result = evaluate_domain(domain, skip_llm=args.skip_llm, max_docs=args.max_docs)
        all_results[domain] = result

        domain_path = results_dir / f"{domain}_eval.json"
        with open(domain_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        logger.info(f"  Saved → {domain_path}")

    # Save combined
    combined_path = results_dir / "all_domains_eval.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # ── Summary table ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 80)
    logger.info("BOUNDARY CONDITION SUMMARY — All 5 CrossNER Domains")
    logger.info("=" * 80)
    logger.info(f"{'Domain':<14} {'N_docs':>7} {'GLiNER F1':>10} {'GPT-4o F1':>10} "
                f"{'Winner':>16}  {'Spec/Total types'}")
    logger.info("-" * 80)

    boundary_holds = 0
    total_tested = 0

    for domain, res in all_results.items():
        cfg = DOMAINS[domain]
        gliner_f1 = res["results"].get("gliner", {}).get("strict", {}).get("f1", 0.0)
        gpt4o_f1 = res["results"].get("gpt4o", {}).get("strict", {}).get("f1", 0.0)
        n_spec = len(cfg["domain_specific_tags"])
        n_total = len(cfg["entity_types_for_prompt"])
        mostly_specialized = n_spec >= n_total * 0.4

        if gpt4o_f1 > 0:
            total_tested += 1
            winner = "GPT-4o" if gpt4o_f1 > gliner_f1 else "GLiNER"
            margin = abs(gpt4o_f1 - gliner_f1)
            winner_str = f"{winner} +{margin:.3f}"
            predicted = "GPT-4o" if mostly_specialized else "GLiNER"
            correct = "✓" if predicted == winner else "✗"
            if correct == "✓":
                boundary_holds += 1
        else:
            winner_str = f"GLiNER only"
            correct = ""

        logger.info(f"{domain:<14} {res['n_docs']:>7} {gliner_f1:>10.3f} {gpt4o_f1:>10.3f} "
                    f"{winner_str:>16}  {n_spec}/{n_total} {correct}")

    logger.info("=" * 80)
    if total_tested > 0:
        logger.info(f"Boundary condition holds: {boundary_holds}/{total_tested} domains")
    logger.info(f"Combined results → {combined_path}")

    return all_results


if __name__ == "__main__":
    main()

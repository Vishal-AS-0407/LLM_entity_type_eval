"""GoLLIE-7B as a compute-matched instruction-tuned baseline.

This is the baseline every review round has asked for. It is run locally in
4-bit on a 6 GB GPU, so it must be resumable and chunkable: pass --max-new to
process only N uncached items and stop, then rerun to continue.

Prompt format follows the official GoLLIE notebooks verbatim:

    # The following lines describe the task definition
    @dataclass
    class Method(Entity):
        \"\"\"<guideline>\"\"\"
        span: str # Such as: "BiLSTM-CRF", "attention mechanism"

    # This is the text to analyze
    text = "..."

    # The annotation instances that take place in the text above are listed here
    result = [

The model completes the list. Greedy decoding, no sampling, per the reference
implementation.

IMPORTANT: run --smoke first. Three baseline-fabricating bugs in this project
were caught by small-set testing before a full run.

Usage:
  python run_gollie_baseline.py --dataset scierc --smoke
  python run_gollie_baseline.py --dataset scierc --max-new 40
  python run_gollie_baseline.py --dataset scierc --score-only
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf_cache")
# analysis_common sets CUDA_VISIBLE_DEVICES="" and *_OFFLINE=1 via setdefault at
# import time, which would silently put this run on the CPU. Claim them first.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Once the snapshot is on disk this must run with no network at all: the weights
# are 13.5 GB and were fetched once. Forcing offline mode stops transformers from
# reaching out to check for revisions, which otherwise hangs on a dead link.
_SNAP = Path(os.environ["HF_HOME"]) / "hub" / "models--HiTZ--GoLLIE-7B" / "snapshots"
OFFLINE = _SNAP.exists() and any(_SNAP.iterdir())
os.environ["HF_HUB_OFFLINE"] = "1" if OFFLINE else "0"
os.environ["TRANSFORMERS_OFFLINE"] = "1" if OFFLINE else "0"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = Path("data/results")
MODEL_ID = "HiTZ/GoLLIE-7B"

# --------------------------------------------------------------------------
# Guidelines. Wording is taken from each corpus's own type descriptions, the
# same text our own prompt uses, so the two systems receive the same schema
# information and the comparison stays like-for-like.
# --------------------------------------------------------------------------
SCIERC_TYPES = [
    ("Task", "Applications, problems to solve, systems to construct.",
     ['"named entity recognition"', '"machine translation"']),
    ("Method", "Methods, models, systems to use, or tools, components of a system.",
     ['"BiLSTM-CRF"', '"attention mechanism"']),
    ("Metric", "Metrics, measures, or entities that can express the quality of a system.",
     ['"F1"', '"BLEU"', '"accuracy"']),
    ("Material", "Data, datasets, resources, corpora, knowledge bases.",
     ['"CoNLL-2003"', '"Penn Treebank"']),
    ("OtherScientificTerm",
     "Phrases that are scientific terms but do not fall into any of the above classes.",
     ['"embedding"', '"syntactic structure"']),
    ("Generic", "General terms or pronouns that may refer to an entity but are not themselves informative.",
     ['"model"', '"system"', '"approach"']),
]

CROSSNER_GUIDELINE = "Entities of type {t} as annotated in this domain."

# Condition B. GoLLIE's published claim is that annotation guidelines improve
# zero-shot extraction, so scoring it on the one-line descriptions above tests it
# below its intended use. These guidelines paraphrase the SciERC annotation
# scheme's own definitions, including the inclusion/exclusion rules that the
# terse condition omits. This is the same courtesy the paper extends to every
# other baseline by sweeping it to its best operating point.
SCIERC_TYPES_RICH = [
    ("Task",
     "A problem to solve, an application, or an objective a system pursues. "
     "Annotate the problem itself, not the method that solves it. Includes "
     "downstream applications and evaluation objectives. Do not annotate a "
     "system name here even when the system is named after its task.",
     ['"named entity recognition"', '"machine translation"',
      '"dependency parsing"', '"question answering"']),
    ("Method",
     "A model, algorithm, architecture, technique, tool, or component of a "
     "system. Includes named systems, learning procedures, and architectural "
     "parts. Annotate the shortest span naming the method, not the surrounding "
     "description of what it does.",
     ['"BiLSTM-CRF"', '"attention mechanism"', '"conditional random field"',
      '"beam search"']),
    ("Metric",
     "A measure used to report or evaluate quality, error, or cost, including "
     "the names of scores and the quantities they measure. Annotate the measure "
     "itself, not the number it takes.",
     ['"F1"', '"BLEU"', '"word error rate"', '"perplexity"']),
    ("Material",
     "Data used or produced: datasets, corpora, treebanks, lexicons, knowledge "
     "bases, benchmarks, and language resources. Includes both named resources "
     "and unnamed descriptions of data.",
     ['"CoNLL-2003"', '"Penn Treebank"', '"WordNet"',
      '"annotated training corpus"']),
    ("OtherScientificTerm",
     "A scientific or technical term that is none of the above: linguistic and "
     "mathematical concepts, properties, representations, phenomena and "
     "features. This is a broad residual category and it is common. Annotate "
     "such terms even when they are ordinary noun phrases rather than named "
     "entities.",
     ['"embedding"', '"syntactic structure"', '"semantic similarity"',
      '"part-of-speech tag"', '"latent variable"']),
    ("Generic",
     "An uninformative or anaphoric noun phrase standing in for an entity, "
     "where the phrase itself carries no specific content. Annotate these even "
     "though they are vague; they are annotated in this corpus.",
     ['"model"', '"system"', '"approach"', '"method"', '"our framework"',
      '"it"']),
]


def build_prompt(types, text):
    """types: list of (ClassName, guideline, [examples])."""
    q = chr(34)
    tq = q * 3
    lines = ["# The following lines describe the task definition", ""]
    for name, doc, examples in types:
        lines.append("@dataclass")
        lines.append(f"class {name}(Entity):")
        lines.append(f"    {tq}{doc}{tq}")
        ex = ", ".join(examples)
        lines.append(f"    span: str # Such as: {ex}")
        lines.append("")
    lines.append("# This is the text to analyze")
    lines.append(f"text = {json.dumps(text)}")
    lines.append("")
    lines.append("# The annotation instances that take place in the text above are listed here")
    lines.append("result = [")
    return "\n".join(lines)


# Entity(span="...") -- tolerate single or double quotes and whitespace.
_ENT = re.compile(r'(\w+)\s*\(\s*span\s*=\s*(["\'])(.*?)\2\s*\)', re.S)


def parse_result(completion, valid_types):
    """Return [(type, span)]. Stops at the closing bracket of the list."""
    body = completion
    depth = 1
    end = None
    for i, ch in enumerate(completion):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is not None:
        body = completion[:end]
    out = []
    seen = set()
    for m in _ENT.finditer(body):
        t, span = m.group(1), m.group(3).strip()
        if not span:
            continue
        if t not in valid_types:
            continue
        k = (t.lower(), span.lower())
        if k in seen:
            continue
        seen.add(k)
        out.append({"type": t, "name": span})
    return out


def purge_errors(path):
    """Error entries in a JSONL cache count as done on resume. Drop them."""
    path = Path(path)
    if not path.exists():
        return 0
    keep, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                dropped += 1
                continue
            if r.get("error"):
                dropped += 1
                continue
            keep.append(r)
    if dropped:
        with open(path, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[purge] dropped {dropped} error entries")
    return dropped


def load_cache(path):
    got = {}
    if not Path(path).exists():
        return got
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("error"):
                got[r["key"]] = r
    return got


def load_scierc_bench():
    """The same 100 documents and the same gold the headline tables score."""
    import analysis_common as ac
    return ac.load_scierc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scierc", choices=["scierc"])
    ap.add_argument("--smoke", action="store_true", help="5 documents, print prompts and raw output")
    ap.add_argument("--max-new", type=int, default=10**9, help="process at most N uncached items then stop")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--guidelines", default="matched", choices=["matched", "rich"],
                    help="matched = the same one-line descriptions our prompt uses; "
                         "rich = paraphrased SciERC annotation scheme, GoLLIE's intended use")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.tag is None:
        args.tag = "gollie7b" if args.guidelines == "matched" else "gollie7b_rich"

    outdir = RESULTS / args.dataset
    outdir.mkdir(parents=True, exist_ok=True)
    cache_path = outdir / f"v7_preds_{args.tag}_{args.dataset}.jsonl"

    types = SCIERC_TYPES if args.guidelines == "matched" else SCIERC_TYPES_RICH
    valid = {t[0] for t in types}
    print(f"[cond] guidelines={args.guidelines}  tag={args.tag}")

    bench = load_scierc_bench()
    docs = bench.docs
    print(f"[data] {len(docs)} documents, {sum(len(d.gold) for d in docs)} gold entities")

    if args.smoke:
        docs = docs[:5]

    purge_errors(cache_path)
    cached = load_cache(cache_path)
    todo = [d for d in docs if d.doc_id not in cached]
    print(f"[cache] {len(cached)} cached, {len(todo)} to run")

    if args.score_only or not todo:
        if not todo:
            print("[done] nothing left to run")
        return

    todo = todo[: args.max_new]
    print(f"[run] this chunk: {len(todo)}")

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    t0 = time.time()
    print("[model] loading 4-bit ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    # trust_remote_code=False on purpose: the repo's custom module wants flash
    # attention, which is not installed here. config.json declares
    # LlamaForCausalLM, so the stock implementation is the same architecture.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="cuda:0",
        torch_dtype=torch.bfloat16, trust_remote_code=False,
    )
    model.eval()
    print(f"[model] ready in {time.time() - t0:.0f}s", flush=True)

    n_ok = 0
    with open(cache_path, "a", encoding="utf-8") as fout:
        for i, d in enumerate(todo, 1):
            prompt = build_prompt(types, d.text)
            try:
                ids = tok(prompt, return_tensors="pt", add_special_tokens=True)
                # reference implementation strips the trailing EOS
                if ids["input_ids"][0, -1].item() == tok.eos_token_id:
                    ids = {k: v[:, :-1] for k, v in ids.items()}
                ids = {k: v.to("cuda:0") for k, v in ids.items()}
                with torch.no_grad():
                    out = model.generate(
                        **ids, max_new_tokens=args.max_new_tokens,
                        do_sample=False, num_beams=1, min_new_tokens=0,
                        pad_token_id=tok.eos_token_id,
                    )
                completion = tok.decode(
                    out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
                ents = parse_result(completion, valid)
                rec = {"key": d.doc_id, "entities": ents, "raw": completion[:4000]}
                n_ok += 1
            except Exception as e:
                rec = {"key": d.doc_id, "error": f"{type(e).__name__}: {e}"}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if args.smoke:
                print("\n" + "=" * 70)
                print(f"DOC {d.doc_id}   gold={len(d.gold)}")
                print("--- prompt tail ---")
                print(prompt[-500:])
                print("--- raw completion ---")
                print(rec.get("raw", rec.get("error"))[:900])
                print("--- parsed ---", rec.get("entities"))
            elif i % 5 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el:.0f}s  {el / i:.1f}s/doc", flush=True)

    print(f"[chunk done] {n_ok}/{len(todo)} ok -> {cache_path}")
    remaining = len(docs) - len(load_cache(cache_path))
    print(f"[remaining] {remaining} documents; rerun to continue")


if __name__ == "__main__":
    main()

"""
Empirical cost + time estimator for a planned extraction run.

The token-based estimator in check_usage.py was wrong by ~16x on DocRED because it
ignored reasoning tokens (billed as output) and assumed abstract-length input. This
script does not guess: it runs a small probe of REAL calls with the REAL prompt against
the REAL dataset, measures the OpenRouter balance before and after, and extrapolates.

Probe calls are written to the run's own cache, so they are not wasted -- they become
the first k documents of the real run.

Usage:
  python estimate_run_cost.py --dataset genia --n 3856 --probe 12
  python estimate_run_cost.py --dataset scierc --n 100 --probe 8 --workers 4
  python estimate_run_cost.py --dataset genia --n 3856 --probe 0     # dry, no spend
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv

load_dotenv()

import requests

from config import get_config
from modules.llm_client import get_llm_settings, build_client, chat_json

KEY = os.getenv("OPEN_ROUTER_API", "")
BAL_URL = "https://openrouter.ai/api/v1/auth/key"


def read_balance():
    """Return (spent, limit, remaining) or (None, None, None) on failure."""
    if not KEY:
        return None, None, None
    try:
        r = requests.get(BAL_URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
        if r.status_code != 200:
            return None, None, None
        d = r.json().get("data", {})
        spent, limit = d.get("usage"), d.get("limit")
        rem = d.get("limit_remaining")
        if rem is None and limit is not None and spent is not None:
            rem = limit - spent
        return spent, limit, rem
    except Exception:
        return None, None, None


def load_docs(dataset, n):
    """Return [(id, text)] for the first n items, using each runner's own loader."""
    if dataset == "genia":
        from run_genia_eval import load_genia_docs
        return [(str(i), d["text"]) for i, d in enumerate(load_genia_docs(n))]
    if dataset == "scierc":
        from run_prompt_ablation import load_scierc_docs
        docs = load_scierc_docs(n) if callable(globals().get("load_scierc_docs", None)) else None
        if docs is None:
            from run_protocol_fair_eval import load_docs as _ld
            docs = _ld(n)
        out = []
        for i, d in enumerate(docs):
            t = d.get("text") if isinstance(d, dict) else str(d)
            out.append((str(d.get("doc_id", i)) if isinstance(d, dict) else str(i), t))
        return out
    raise SystemExit(f"loader not wired for dataset={dataset}")


SYSTEM_PROMPTS = {
    "genia": (
        "You are an expert biomedical named entity recognition system. "
        "Extract named entities from biomedical text using EXACTLY these entity types:\n"
        "- DNA: gene sequences, gene regions, promoters, regulatory elements, DNA constructs\n"
        "- RNA: mRNA, tRNA, rRNA, snRNA, viral RNA, RNA transcripts\n"
        "- protein: proteins, protein complexes, receptors, enzymes, antibodies, cytokines\n"
        "- cell_line: established laboratory cell lines (e.g., HeLa, Jurkat, NIH 3T3)\n"
        "- cell_type: naturally occurring cell types (e.g., T cell, macrophage, fibroblast)\n\n"
        "Return ONLY valid JSON: "
        '{"entities": [{"name": "verbatim_span", "type": "entity_type"}]}\n'
        'If no entities found: {"entities": []}'
    ),
    "scierc": (
        "You are a scientific named entity recognition system. Extract entities from "
        "scientific text. Use these entity types: task, method, metric, material, "
        "other scientific term, generic term.\n"
        'Return ONLY valid JSON: {"entities": [{"name": "span", "type": "entity_type"}]} '
        "Extract verbatim minimal spans."
    ),
}
USER_TMPL = {
    "genia": "Extract biomedical entities from:\n\n{t}",
    "scierc": "Extract scientific entities from this text:\n\n{t}",
}


def fmt(x, d=4):
    return "n/a" if x is None else f"${x:,.{d}f}"


def hms(sec):
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["genia", "scierc"])
    ap.add_argument("--n", type=int, required=True, help="total items in the planned run")
    ap.add_argument("--probe", type=int, default=12, help="real calls to measure (0 = dry)")
    ap.add_argument("--workers", type=int, default=4, help="workers the real run will use")
    ap.add_argument("--budget", type=float, default=None, help="warn if projection exceeds")
    args = ap.parse_args()

    settings = get_llm_settings()
    model, effort = settings["model"], settings["effort"]
    print(f"model={model}  effort={effort}  dataset={args.dataset}  planned n={args.n:,}")

    docs = load_docs(args.dataset, max(args.n, args.probe))
    chars = [len(t) for _, t in docs[: args.n]]
    mean_ch = sum(chars) / max(1, len(chars))
    print(f"input size: mean {mean_ch:,.0f} chars (~{mean_ch/4:,.0f} tok), "
          f"max {max(chars):,} chars, n={len(chars):,}")

    spent0, limit, rem0 = read_balance()
    print(f"balance before: spent {fmt(spent0)} / limit {fmt(limit)} -> remaining {fmt(rem0)}")

    if args.probe <= 0:
        print("\nDry run (--probe 0): no calls made, no empirical rate available.")
        return

    client = build_client(settings)
    sysmsg = SYSTEM_PROMPTS[args.dataset]
    tmpl = USER_TMPL[args.dataset]
    probe = docs[: args.probe]

    print(f"\nprobing {len(probe)} real calls ...")
    t0 = time.time()
    ok = err = 0
    out_chars = 0
    for i, (did, text) in enumerate(probe, 1):
        r = chat_json(client, model, sysmsg, tmpl.format(t=text),
                      max_tokens=2048, temperature=0.1, effort=effort)
        if "__error__" in r:
            err += 1
        else:
            ok += 1
            out_chars += len(json.dumps(r))
        if i % 5 == 0 or i == len(probe):
            print(f"  {i}/{len(probe)}  ok={ok} err={err}  {time.time()-t0:.1f}s")
    wall = time.time() - t0

    # OpenRouter usage accounting can lag a moment behind the last completion.
    time.sleep(8)
    spent1, _, rem1 = read_balance()

    print(f"\nprobe wall time {wall:.1f}s for {len(probe)} calls "
          f"({wall/len(probe):.2f}s/call sequential)")
    print(f"balance after : spent {fmt(spent1)} -> remaining {fmt(rem1)}")

    if spent0 is None or spent1 is None:
        print("!! could not read balance; no empirical cost available")
        return
    delta = spent1 - spent0
    if delta <= 0:
        print("!! measured spend is zero or negative -- accounting is lagging.")
        print("   Re-run this script in a minute; do NOT size the run from this.")
        return

    per_call = delta / len(probe)
    total = per_call * args.n
    # Throughput scales sub-linearly with workers; 0.8 is a deliberately pessimistic factor.
    eff_workers = max(1.0, args.workers * 0.8)
    eta = (wall / len(probe)) * args.n / eff_workers

    print("\n=== MEASURED PROJECTION ===")
    print(f"  measured cost/call : {fmt(per_call, 6)}   (probe spend {fmt(delta, 6)})")
    print(f"  projected total    : {fmt(total)}  for {args.n:,} calls")
    print(f"  already spent here : {fmt(delta)} ({len(probe)} probe calls, kept)")
    print(f"  still to spend     : {fmt(max(0.0, total - delta))}")
    print(f"  remaining balance  : {fmt(rem1)}")
    if rem1 is not None:
        print(f"  balance after run  : {fmt(rem1 - (total - delta))}")
        print(f"  AFFORDABLE         : {'YES' if (total - delta) < rem1 else 'NO'}")
    print(f"  projected wall time: {hms(eta)} at {args.workers} workers")
    if err:
        print(f"  !! {err}/{len(probe)} probe calls errored -- rate may be understated")
    if args.budget is not None and total > args.budget:
        print(f"  !! projection {fmt(total)} EXCEEDS stated budget {fmt(args.budget)}")

    cfg = get_config()
    outp = cfg.results_dir / f"cost_probe_{args.dataset}.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": args.dataset, "model": model, "effort": effort,
            "planned_n": args.n, "probe_calls": len(probe),
            "probe_ok": ok, "probe_err": err,
            "probe_spend_usd": delta, "cost_per_call_usd": per_call,
            "projected_total_usd": total,
            "probe_wall_s": wall, "sec_per_call_sequential": wall / len(probe),
            "projected_eta_s": eta, "workers": args.workers,
            "remaining_after_probe_usd": rem1,
            "mean_input_chars": mean_ch,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, f, indent=2)
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()

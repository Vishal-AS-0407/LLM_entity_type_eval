"""Contamination probe: is the extraction score explained by reading the input,
or by recall of memorised benchmark annotations?

The logic. If the four benchmarks sit in the backbone's pretraining data and the
model is reciting their annotations, it should sometimes emit a gold entity that
is *not present in the document it was shown* -- recall cannot be explained by
extraction. If instead the model is reading, essentially every correct prediction
must be grounded in the source text.

So we measure, per corpus:

  grounded            predicted string occurs verbatim in the source document
  ungrounded          it does not
  ungrounded_correct  it does not, yet it matches a gold annotation
                      <- this is the memorisation signal

A near-zero ungrounded_correct rate is evidence against contamination driving the
result. It is not proof of no contamination: a memorising model could still
prefer strings that happen to appear. We state that bound in the paper.

Runs entirely from cached predictions. No inference, no API calls.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import json
import sys
import time

from analysis_common import (RESULTS, load_crossner, load_docred, load_genia,
                             load_scierc, norm)

CROSSNER_DOMAINS = ["ai", "literature", "music", "politics", "science"]


def bar(i, n, width=38):
    filled = int(width * i / n) if n else width
    return f"[{'#' * filled}{'.' * (width - filled)}] {i}/{n} {100 * i / max(n, 1):5.1f}%"


def probe(bench, label, t0, idx, total_benches):
    """Grounding statistics for one benchmark."""
    gr = ung = ung_correct = 0
    gold_ungrounded = 0
    n_pred = n_gold = 0
    examples = []
    docs = bench.docs
    for j, d in enumerate(docs, 1):
        text_l = d.text.lower()
        gold_norm = {norm(g[0]) for g in d.gold}
        n_gold += len(d.gold)
        for g in d.gold:
            if g[0].lower() not in text_l:
                gold_ungrounded += 1
        for p in d.ours:
            name = p[0] if isinstance(p, (tuple, list)) else p
            n_pred += 1
            if name.lower() in text_l:
                gr += 1
            else:
                ung += 1
                if norm(name) in gold_norm:
                    ung_correct += 1
                    if len(examples) < 8:
                        examples.append({"doc": d.doc_id, "pred": name})
        if j % 25 == 0 or j == len(docs):
            el = time.time() - t0
            sys.stdout.write(
                f"\r  {label:<22} {bar(j, len(docs))}  "
                f"bench {idx}/{total_benches}  {el:5.1f}s")
            sys.stdout.flush()
    print()
    return {
        "benchmark": label,
        "n_docs": len(docs),
        "n_gold_mentions": n_gold,
        "n_predictions": n_pred,
        "grounded": gr,
        "ungrounded": ung,
        "grounded_rate": round(gr / n_pred, 6) if n_pred else None,
        "ungrounded_correct": ung_correct,
        "ungrounded_correct_rate": round(ung_correct / n_pred, 6) if n_pred else None,
        "gold_not_in_source": gold_ungrounded,
        "gold_not_in_source_rate": round(gold_ungrounded / n_gold, 6) if n_gold else None,
        "examples": examples,
    }


def main():
    loaders = [("SciERC", load_scierc), ("DocRED", load_docred), ("GENIA", load_genia)]
    loaders += [(f"CrossNER-{d}", (lambda d=d: load_crossner(d)))
                for d in CROSSNER_DOMAINS]

    print(f"Contamination probe over {len(loaders)} label sets "
          f"(cached predictions only, no inference)\n")
    rows, t0 = [], time.time()
    for i, (label, fn) in enumerate(loaders, 1):
        try:
            b = fn()
        except Exception as e:
            print(f"  {label:<22} SKIPPED ({type(e).__name__}: {str(e)[:60]})")
            continue
        rows.append(probe(b, label, t0, i, len(loaders)))

    print("\n" + "=" * 78)
    print(f"{'label set':<18}{'preds':>8}{'grounded':>10}{'ungrnd':>8}"
          f"{'UNGR+CORRECT':>14}{'gold not in src':>17}")
    print("-" * 78)
    tot_p = tot_uc = 0
    for r in rows:
        tot_p += r["n_predictions"]
        tot_uc += r["ungrounded_correct"]
        print(f"{r['benchmark']:<18}{r['n_predictions']:>8}"
              f"{r['grounded_rate']:>9.1%}{r['ungrounded']:>8}"
              f"{r['ungrounded_correct']:>8} ({r['ungrounded_correct_rate']:>5.2%})"
              f"{r['gold_not_in_source_rate']:>16.1%}")
    print("-" * 78)
    print(f"{'TOTAL':<18}{tot_p:>8}{'':>9}{'':>8}{tot_uc:>8} "
          f"({tot_uc / tot_p if tot_p else 0:>5.2%})")
    print("=" * 78)
    print("\nReading: a high grounded rate and a near-zero ungrounded-correct count")
    print("mean the score is explained by reading the document, not by reciting")
    print("memorised annotations. This bounds, but does not eliminate, contamination.")

    out = RESULTS / "v8_contamination_probe.json"
    out.write_text(json.dumps({"rows": rows,
                               "total_predictions": tot_p,
                               "total_ungrounded_correct": tot_uc},
                              indent=1), encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()

"""numbers.json -> NUMBERS.md: every number the paper may print, at printed precision.

    python3 paper/analysis/make_numbers_md.py
F1 values and differences to 3 decimals; P values to 3 decimals, or "< 0.001".
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = json.loads((HERE / "numbers.json").read_text())
NAME = {"qwen": "Qwen3.8-27B", "gptoss": "gpt-oss-120b"}
MODES = ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy")
ML = {"det_exact": "detection exact", "det_fuzzy": "detection fuzzy", "det_lenient": "detection lenient",
      "conf_exact": "conformance exact", "conf_fuzzy": "conformance fuzzy"}
L = []


def p(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def d(x):
    return f"{x['diff']:+.3f} [{x['ci_low']:+.3f}, {x['ci_high']:+.3f}], P {p(x['p_value'])}"


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def table(head, rows):
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for r in rows:
        L.append("| " + " | ".join(str(c) for c in r) + " |")
    L.append("")


L += ["# Numbers for the paper", "",
      f"Built by `paper_numbers.py` (bootstrap {N['nboot']} paired resamples, seed 42) and `make_numbers_md.py`.",
      f"Checks against earlier score files: {'ALL PASS' if not N['check_failures'] else 'FAILURES: ' + '; '.join(N['check_failures'])}.",
      "Units with no reply, scored as empty: " + ("; ".join(N["issues"]) or "none") + ".", ""]

A = N["A"]
L += ["## A. SciERC: the five prompts and the allowed-label runs", "",
      f"{A['n_docs']} documents, {A['n_gold_raw']} gold mentions ({A['n_gold_collapsed']} after repeats are collapsed; "
      f"{A['n_gold_retained']} of the three retained types).", ""]
for m in ("qwen", "gptoss"):
    rows = []
    for c, v in A[m]["conditions"].items():
        rows.append([c, v["n_pred"], v["distinct_labels"], f3(v["inside_schema"]), f3(v.get("inside_six_literal")),
                     *(f"{v[k]['precision']:.3f} / {v[k]['recall']:.3f} / {v[k]['f1']:.3f}" for k in ("det_exact", "det_fuzzy", "det_lenient")),
                     f"{v['conf_exact']['f1']:.3f}", f"{v['conf_fuzzy']['f1']:.3f}", f3(v["type_acc_given_det"])])
    L.append(f"### {NAME[m]}")
    table(["Prompt", "Mentions", "Distinct labels", "Share in schema (tier 1)", "Share written as list string", "Det exact P/R/F1", "Det fuzzy P/R/F1",
           "Det lenient P/R/F1", "Conf exact F1", "Conf fuzzy F1", "Type acc. given det."], rows)

L += ["## B. Schema contrasts on SciERC (difference in F1, 95% interval, P)", ""]
rows = []
for k in ("full_schema-no_schema", "names_only-no_schema", "full_schema-names_only", "main-full_schema"):
    for mm in MODES:
        rows.append([k, ML[mm], d(A["qwen"]["contrasts"][k][mm]), d(A["gptoss"]["contrasts"][k][mm])])
rows.append(["full_schema-no_schema", "Δconformance − Δdetection (fuzzy)",
             d(A["qwen"]["contrasts"]["full_schema-no_schema"]["conf_minus_det_fuzzy"]),
             d(A["gptoss"]["contrasts"]["full_schema-no_schema"]["conf_minus_det_fuzzy"])])
table(["Contrast", "Score", NAME["qwen"], NAME["gptoss"]], rows)

L += ["## C. Where the extra correctly typed mentions come from (full schema minus no schema, fuzzy, by gold type)", ""]
rows = []
for m in ("qwen", "gptoss"):
    e = A[m]["extra_type_correct_full_minus_none"]
    rows.append([NAME[m], e["total"], e["retained_types"], e["other_types"],
                 ", ".join(f"{t} {v:+d}" for t, v in sorted(e["by_type"].items())),
                 f"{A[m]['type_acc_by_group']['retained']['no_schema']:.3f} → {A[m]['type_acc_by_group']['retained']['full_schema']:.3f}",
                 f"{A[m]['type_acc_by_group']['other']['no_schema']:.3f} → {A[m]['type_acc_by_group']['other']['full_schema']:.3f}"])
table(["Model", "Extra total", "Task, Method, Metric", "Other three types", "By type",
       "Type acc. (Task, Method, Metric): none → full", "Type acc. (other three): none → full"], rows)

L += ["## D. The three type prompt (scored on Task, Method and Metric gold only)", ""]
for m in ("qwen", "gptoss"):
    R = A[m]["three_types"]
    rows = [[c, R[c]["n_pred"], *(f"{R[c][k]['precision']:.3f} / {R[c][k]['recall']:.3f} / {R[c][k]['f1']:.3f}" for k in ("det_exact", "det_fuzzy", "det_lenient")),
             ", ".join(f"{t} {v:.3f}" for t, v in sorted(R[c]["recall_by_type"].items()))]
            for c in ("no_schema", "full_schema", "restricted", "full_schema_type_filtered")]
    L.append(f"### {NAME[m]}")
    table(["Prompt", "Mentions", "Det exact P/R/F1", "Det fuzzy P/R/F1", "Det lenient P/R/F1", "Recall by type (fuzzy)"], rows)
    rows = [[k, *(d(R[k][mm]) for mm in ("det_exact", "det_fuzzy", "det_lenient")),
             f"{R[k]['delta_precision_fuzzy']:+.3f} / {R[k]['delta_recall_fuzzy']:+.3f}"]
            for k in ("restricted-full_schema", "restricted-no_schema", "restricted-full_schema_type_filtered")]
    table(["Contrast", "Det exact", "Det fuzzy", "Det lenient", "ΔP / ΔR (fuzzy)"], rows)
    dr = R["recall_drop"]
    L.append(f"Relative recall drop (fuzzy, all gold): against the full schema, retained types {dr['vs_full_schema_retained']:.3f}, "
             f"deleted types {dr['vs_full_schema_deleted']:.3f} (ratio {dr['vs_full_schema_deleted'] / dr['vs_full_schema_retained']:.1f}); "
             f"against no schema, retained {dr['vs_no_schema_retained']:.3f}, deleted {dr['vs_no_schema_deleted']:.3f}. "
             "By type against the full schema: " + ", ".join(f"{t} {v:.3f}" for t, v in sorted(dr["vs_full_schema_by_type"].items())) + ".")
    _pt = A[m]["per_type"]
    _dl = {c: sum(v.get("aligned", 0) for t, v in _pt[c].items() if t.lower() not in ("task", "method", "metric"))
           for c in ("full_schema", "restricted")}
    L.append(f"Deleted-type gold mentions found (fuzzy, aligned against all gold, the basis of the drop above): "
             f"full schema {_dl['full_schema']}, three type {_dl['restricted']}.")
    L.append("")

L += ["## E. Allowed labels (a strict list of the six types on the type field)", ""]
rows = []
for k in A["qwen"]["allowed_labels"]:
    for mm in ("det_fuzzy", "conf_fuzzy"):
        rows.append([k, ML[mm], d(A["qwen"]["allowed_labels"][k][mm]), d(A["gptoss"]["allowed_labels"][k][mm])])
table(["Contrast", "Score", NAME["qwen"], NAME["gptoss"]], rows)

F = N["F"]
L += ["## F. DocRED, all dev documents: no schema vs full schema", "",
      f"{F['n_docs']} documents, {F['n_gold_collapsed']} gold mentions after collapse, mean gold length {F['gold_mean_tokens']:.2f} words.", ""]
rows = []
for m in ("qwen", "gptoss"):
    for c in ("no_schema", "full_schema"):
        v = F[m][c]
        rows.append([NAME[m], c, v["n_pred"], v["distinct_labels"], f3(v["inside_schema"]), v["concept_labels"], f"{v['mean_tokens_per_pred']:.2f}",
                     *(f"{v[k]['precision']:.3f} / {v[k]['recall']:.3f} / {v[k]['f1']:.3f}" for k in ("det_exact", "det_fuzzy", "det_lenient")),
                     f"{v['conf_fuzzy']['f1']:.3f}", f3(v["type_acc_given_det"])])
table(["Model", "Prompt", "Mentions", "Distinct labels", "Share in schema (tier 1)", "Labelled 'concept'", "Mean words", "Det exact P/R/F1",
       "Det fuzzy P/R/F1", "Det lenient P/R/F1", "Conf fuzzy F1", "Type acc."], rows)
rows = [[ML.get(mm, mm), d(F["qwen"]["full_schema-no_schema"][mm]), d(F["gptoss"]["full_schema-no_schema"][mm])]
        for mm in list(MODES) + ["conf_minus_det_fuzzy"]]
table(["Full minus none", NAME["qwen"], NAME["gptoss"]], rows)

G = N["G"]
L += ["## G. Main prompt against the strongest trained extractor, eight label sets", ""]
rows = []
for ls, b in G.items():
    for m in ("qwen", "gptoss"):
        e = b[m]
        rows.append([ls, NAME[m], e["n_missing_scored_empty"], *(f"{e['ours'][mm]['f1']:.3f}" for mm in ("det_fuzzy", "conf_fuzzy")),
                     *(f"{e['margins'][mm]['diff']:+.3f} [{e['margins'][mm]['ci_low']:+.3f}, {e['margins'][mm]['ci_high']:+.3f}] P {p(e['margins'][mm]['p_value'])}"
                       for mm in MODES)])
table(["Label set", "Model", "Empty units", "Det fuzzy F1", "Conf fuzzy F1", *(f"Margin {ML[mm]}" for mm in MODES)], rows)
rows = [[ls, f"{b['n_units']}", b["n_gold_collapsed"], *(f"{b['strongest'][mm]['system']} @ {b['strongest'][mm]['threshold']} ({b['strongest'][mm]['f1']:.3f})"
                                                         for mm in ("det_fuzzy", "conf_fuzzy"))] for ls, b in G.items()]
table(["Label set", "Units", "Gold (collapsed)", "Strongest, det fuzzy", "Strongest, conf fuzzy"], rows)

L += ["## H. SciERC: every system at its best threshold (best by detection fuzzy), plus token-offset F1", ""]
S = G["scierc"]
H = N["H_offsets"]
rows = []
for m in ("qwen", "gptoss"):
    e = S[m]["ours"]
    rows.append([NAME[m] + " (main prompt)", "-", S[m]["n_pred"], *(f"{e[mm]['f1']:.3f}" for mm in MODES),
                 f"{H['first'][m]['f1']:.3f}", f"{H['all'][m]['f1']:.3f}"])
for s, by in S["systems"].items():
    th = max(by, key=lambda t: by[t]["det_fuzzy"]["f1"])
    e = by[th]
    rows.append([s, th, e["n_pred"], *(f"{e[mm]['f1']:.3f}" if mm in e else "-" for mm in MODES),
                 f"{H['first'][s]['f1']:.3f} (@{H['first'][s]['best_threshold']})", f"{H['all'][s]['f1']:.3f}"])
for s, e in S["gptoss"]["llm_extra"].items():
    rows.append([s, "-", e.get("n_pred", ""), *(f"{e[mm]['f1']:.3f}" for mm in MODES), f"{H['first'][s]['f1']:.3f}", f"{H['all'][s]['f1']:.3f}"])
table(["System", "Threshold", "Mentions", *(ML[mm] for mm in MODES), "Offsets, first occurrence", "Offsets, every occurrence"], rows)
rows = [[s, *(d(v[mm]) for mm in ("det_exact", "det_lenient", "conf_fuzzy"))] for s, v in S["gptoss"]["llm_extra_margins"].items()]
L.append("Smaller and cheaper settings against the strongest extractor (SciERC):")
table(["System", "Margin det exact", "Margin det lenient", "Margin conf fuzzy"], rows)

L += ["## I. Matched inputs on SciERC (margins over the best extractor given the same information)", ""]
rows = []
for k in N["I"]["qwen"]:
    for mm in ("det_exact", "det_fuzzy", "conf_fuzzy"):
        a, b = N["I"]["qwen"][k][mm], N["I"]["gptoss"][k][mm]
        rows.append([k, ML[mm], f"{a['baseline']} @ {a['threshold']} ({a['baseline_f1']:.3f})", f"{a['ours_f1']:.3f}: {d(a)}", f"{b['ours_f1']:.3f}: {d(b)}"])
table(["Comparison", "Score", "Extractor", NAME["qwen"], NAME["gptoss"]], rows)
rows = [[ls, f"{v['GLiNER2']['conf_fuzzy']:.3f} @ {v['GLiNER2']['threshold']}",
         f"{v['GLiNER2 (descriptions)']['conf_fuzzy']:.3f} @ {v['GLiNER2 (descriptions)']['threshold']}", f"{v['gain']:+.3f}"]
        for ls, v in N["I_definitions_gain"].items()]
table(["Label set", "GLiNER2 names, best conf fuzzy", "GLiNER2 with definitions", "Gain"], rows)

L += ["## J. Type accuracy given detection, by gold type (fuzzy)", ""]
for ls in ("scierc", "docred"):
    b = G[ls]
    best = b["strongest"]["conf_fuzzy"]
    others = {"scierc": [("GLiNER2 (descriptions)", None), ("NuNER Zero", None), ("GLiNER-large", None)],
              "docred": [("GLiNER2 (descriptions)", None), ("GLiNER-large", None), ("spaCy", "-")]}[ls]
    cols = []
    for s, _ in others:
        by = b["systems"][s]
        th = max((t for t in by if "conf_fuzzy" in by[t]), key=lambda t: by[t]["conf_fuzzy"]["f1"])
        cols.append((f"{s} @ {th}", by[th]["per_type"]))
    types = sorted(b["qwen"]["per_type"])
    rows = []
    for t in types:
        def acc(pt):
            v = pt.get(t, {})
            return f"{v['type_correct'] / v['aligned']:.3f} ({v['aligned']})" if v.get("aligned") else "-"
        rows.append([t, b["qwen"]["per_type"][t]["gold"], acc(b["qwen"]["per_type"]), acc(b["gptoss"]["per_type"]), *(acc(pt) for _, pt in cols)])
    L.append(f"### {ls} (strongest by conformance: {best['system']} @ {best['threshold']})")
    table(["Gold type", "Gold", NAME["qwen"], NAME["gptoss"], *(c for c, _ in cols)], rows)

K = N["K"]
L += ["## K. GENIA: recall by type (fuzzy detection), with and without the cell line paragraph", "",
      f"{K['n_sentences']} sentences, {K['n_empty_gold']} with no gold mention. Gold by type: {K['gold_by_type']}.", ""]
rows = []
for m in ("qwen", "gptoss"):
    for run in ("original", "with_paragraph"):
        if run in K[m]:
            v = K[m][run]
            rows.append([NAME[m], run, f"{v['det_fuzzy']['f1']:.3f}", f"{v['conf_fuzzy']['f1']:.3f}",
                         ", ".join(f"{t} {x:.3f}" for t, x in sorted(v["recall_by_type"].items())),
                         ", ".join(f"{t} {x:.3f}" for t, x in sorted(v["type_acc_by_type"].items())),
                         "; ".join(f"{g}: {x['recovered']}/{x['gold']}" for g, x in v["cell_line_split_new_names"].items())])
        else:
            rows.append([NAME[m], run, K[m].get("status", "missing"), "", "", "", ""])
table(["Model", "Prompt", "Det fuzzy F1", "Conf fuzzy F1", "Recall by type", "Type acc. by type", "cell_line recall (newly named lines / other)"], rows)
for m in ("qwen", "gptoss"):
    if "with_paragraph-original" in K[m]:
        L.append(f"{NAME[m]} paragraph minus original: detection fuzzy {d(K[m]['with_paragraph-original']['det_fuzzy'])}; "
                 f"conformance fuzzy {d(K[m]['with_paragraph-original']['conf_fuzzy'])}.")
L.append("")

Lc = N["L"]
L += ["## L. Scoring choices", "", "Schema effect (full minus none, conformance fuzzy) under four label maps:", ""]
rows = [[k, *(f"{Lc[m]['label_map_schema_effect_conf_fuzzy'][k][ls]['diff']:+.3f}" for m in ("qwen", "gptoss") for ls in ("scierc", "docred"))]
        for k in ("tier1", "tier0", "tier2", "raw")]
table(["Label map", f"{NAME['qwen']} SciERC", f"{NAME['qwen']} DocRED", f"{NAME['gptoss']} SciERC", f"{NAME['gptoss']} DocRED"], rows)
L.append(f"SciERC exact detection margin under four conventions for repeated mentions (gold has {Lc['n_gold_every_occurrence']} occurrences):")
L.append("")
rows = [[k, *(f"{Lc[m]['repeat_conventions_exact'][k]['margin']:+.3f} over {Lc[m]['repeat_conventions_exact'][k]['baseline']} @ {Lc[m]['repeat_conventions_exact'][k]['threshold']}"
              for m in ("qwen", "gptoss"))] for k in Lc["qwen"]["repeat_conventions_exact"]]
table(["Convention", NAME["qwen"], NAME["gptoss"]], rows)
rows = [[NAME[m], f"{Lc[m]['gliner_default_0.5_exact']['gliner_f1']:.3f}", d(Lc[m]["gliner_default_0.5_exact"])] for m in ("qwen", "gptoss")]
L.append("GLiNER-large at its library default threshold (0.5), SciERC exact detection:")
table(["Model", "GLiNER-large F1", "Margin"], rows)
L.append(f"DocRED with every surface form of each entity as gold ({Lc['docred_n_gold_every_form']} gold strings after collapse):")
rows = [[ML[mm], *(f"{Lc[m]['docred_every_surface_form'][mm]['baseline']} @ {Lc[m]['docred_every_surface_form'][mm]['threshold']}: {d(Lc[m]['docred_every_surface_form'][mm])}" for m in ("qwen", "gptoss"))]
        for mm in ("det_exact", "det_fuzzy", "conf_fuzzy")]
table(["Score", NAME["qwen"], NAME["gptoss"]], rows)

M = N["M"]
L += ["## M. Grounding: predicted strings found verbatim in the text", ""]
rows = [[ls, f"{v['n_gold']}", f"{v['gold_not_in_source'] / v['n_gold']:.3f}",
         *(f"{v[m]['n_pred']}: {v[m]['grounded_rate']:.3f}, {v[m]['ungrounded_correct']} correct but not in text" for m in ("qwen", "gptoss"))]
        for ls, v in M.items() if not ls.endswith("_total")]
rows.append(["total", "", "", *(f"{M[m + '_total']['n_pred']}: {M[m + '_total']['grounded_rate_min']:.3f} to {M[m + '_total']['grounded_rate_max']:.3f}, "
                                f"{M[m + '_total']['ungrounded_correct']}" for m in ("qwen", "gptoss"))])
table(["Label set", "Gold strings", "Gold share not in text", NAME["qwen"], NAME["gptoss"]], rows)

Nn = N["N"]
L += ["## N. SciERC margins without the documents that contain the span-rule illustration", "",
      f"Documents left out: {Nn['excluded_docs']}; {Nn['n_docs']} kept.", ""]
rows = [[ML[mm], d(Nn["qwen"][mm]), d(Nn["gptoss"][mm])] for mm in MODES]
table(["Margin", NAME["qwen"], NAME["gptoss"]], rows)

L += ["## O. Decoding variance: three runs of the SciERC main prompt (sample SD of F1)", ""]
rows = []
for m in ("qwen", "gptoss"):
    V = A[m]["decoding_variance"]
    if "status" in V:
        rows.append([NAME[m], V["status"], "", ""])
    else:
        for mm in MODES:
            rows.append([NAME[m], ML[mm], ", ".join(f"{x:.3f}" for x in V[mm]["values"]), f"{V[mm]['sd']:.4f} (range {V[mm]['range']:.3f})"])
table(["Model", "Score", "Three runs", "SD"], rows)

# P: multiple comparisons over the contrasts the main text reports

if "Q" in N:
    Q = N["Q"]
    L += ["## Q. Proper names, threshold grid edges, DocRED main prompt labels", "",
          "Share of gold mentions written as proper names (all alphabetic tokens capitalised; mentions at a sentence start left out):", ""]
    table(["Label set", "Proper name share", "Mentions counted", "Gold spans"],
          [[ls, f"{v['proper_name_share']:.3f}", v["denominator_not_sentence_initial"], v["n_gold_spans"]] for ls, v in Q["proper_names"].items()])
    rows = [[ls, s, m, e["best"], f"{e['grid_min']} to {e['grid_max']}", e["n_grid"]]
            for ls, d in Q["threshold_edges"].items() for s, mm in d.items() for m, e in mm.items() if e["at_top"] or e["at_bottom"]]
    L += ["Best thresholds that fall at an edge of their grid (all others fall inside):", ""]
    table(["Label set", "Extractor", "Score", "Best", "Grid", "Values"], rows)
    grids = sorted({(s, e["n_grid"]) for d in Q["threshold_edges"].values() for s, mm in d.items() for e in mm.values()})
    L += ["Grid sizes: " + ", ".join(f"{s} {n}" for s, n in grids) + ".", ""]
    rows = [[NAME[m], v["distinct_labels"], f3(v["inside_schema"]), ", ".join(f"{a} {b}" for a, b in v["top_labels"][:8])]
            for m, v in Q["docred_main_labels"].items()]
    L += ["DocRED main prompt labels:", ""]
    table(["Model", "Distinct labels", "Share in schema (tier 1)", "Top labels"], rows)

if "R" in N:
    R = N["R"]
    L += ["## R. Review round 1 checks (all from stored replies)", "",
          "Oracle label map: each no schema label mapped to the gold type it most often aligns with (fuzzy). "
          "In sample = map fitted on all units; cross fitted = each unit scored with a map fitted on the other units. "
          "Conformance fuzzy F1.", ""]
    rows = []
    for m in ("qwen", "gptoss"):
        for ls in ("scierc", "docred"):
            o = R[m][f"oracle_{ls}"]
            rows.append([NAME[m], ls, f3(o["full_conf"]), f3(o["none_conf_tier1"]), f3(o["none_conf_oracle"]),
                         f3(o["none_conf_oracle_crossfit"]), f3(o["none_type_acc_oracle"]), f3(o["full_type_acc"]),
                         d(o["full-none_oracle"]), d(o["full-none_oracle_crossfit"]),
                         f3(o.get("names_only_conf")) if o.get("names_only_conf") is not None else "-"])
    table(["Model", "Set", "Full", "None, tier 1", "None, oracle", "None, oracle cross fitted", "Type acc none oracle",
           "Type acc full", "Full minus none oracle", "Full minus none cross fitted", "Names only"], rows)
    for m in ("qwen", "gptoss"):
        M = R[m]
        L.append(f"{NAME[m]}: no schema distinct labels {M['labels_no_schema']}; top oracle map (SciERC) "
                 + ", ".join(f"{a}->{b} ({c})" for a, b, c in M['oracle_scierc']['top_map'][:8]) + ".")
        h = M["deleted_type_hits"]
        L.append(f"{NAME[m]}: predictions aligned with deleted-type gold ({h['full_schema']['n_deleted_gold']} mentions): "
                 f"full schema {h['full_schema']['aligned_with_deleted_gold']} of {h['full_schema']['pred']} predictions, "
                 f"three type {h['restricted']['aligned_with_deleted_gold']} of {h['restricted']['pred']}.")
        g = M["genia_without_new_names"]
        L.append(f"{NAME[m]}: GENIA paragraph effect without the {R['genia_n_gold_removed']} gold strings naming U937, THP-1, K562 or HL-60 "
                 f"(and predictions naming them): detection {d(g['det_fuzzy'])}; conformance {d(g['conf_fuzzy'])}.")
        e = M["docred_every_form_schema_effect"]
        L.append(f"{NAME[m]}: DocRED schema effect with every name as gold: det exact {d(e['det_exact'])}; det fuzzy {d(e['det_fuzzy'])}; "
                 f"det lenient {d(e['det_lenient'])}; conf fuzzy {d(e['conf_fuzzy'])}; precision {f3(e['none_det_fuzzy']['precision'])} -> "
                 f"{f3(e['full_det_fuzzy']['precision'])}, recall {f3(e['none_det_fuzzy']['recall'])} -> {f3(e['full_det_fuzzy']['recall'])}.")
        b = M["gliner_large_best_exact"]
        L.append(f"{NAME[m]}: SciERC exact detection margin over GLiNER-large at its best threshold {b['threshold']} "
                 f"(F1 {f3(b['gliner_f1'])}): {d(b)}.")
        L.append("")
    rows = [[k, v["units"], v["model_side_retry"], v["cut_off"], f"{100 * v['share']:.1f}%"] for k, v in R["qwen_retries"].items()]
    L += ["Main model, units whose first usable reply needed a new request for a reason on the model side "
          "(cut off at the token limit, empty, or no JSON); server errors are not counted:", ""]
    table(["Run", "Units", "Requested again", "Of these cut off", "Share"], rows)
    t = R["qwen_retries_total"]
    L += [f"Total: {t['model_side_retry']} of {t['units']} units ({100 * t['model_side_retry'] / t['units']:.1f}%).", ""]

L += ["## P. Multiple comparisons (Bonferroni over the main text family)", ""]
for m in ("qwen", "gptoss"):
    fam = []
    for k in ("full_schema-no_schema", "names_only-no_schema", "full_schema-names_only"):
        fam += [A[m]["contrasts"][k][mm] for mm in ("det_fuzzy", "conf_fuzzy")]
    for k in ("restricted-full_schema", "restricted-full_schema_type_filtered"):
        fam.append(A[m]["three_types"][k]["det_fuzzy"])
    for k in ("enum_full_schema-full_schema", "enum_no_schema-no_schema", "names_only-enum_no_schema"):
        fam.append(A[m]["allowed_labels"][k]["conf_fuzzy"])
    fam += [F[m]["full_schema-no_schema"][mm] for mm in ("det_fuzzy", "conf_fuzzy")]
    for ls in G:
        fam += [G[ls][m]["margins"][mm] for mm in ("det_fuzzy", "conf_fuzzy")]
    n = len(fam)
    sig = [x for x in fam if x["ci_low"] > 0 or x["ci_high"] < 0]
    L.append(f"{NAME[m]}: {n} tests; Bonferroni level 0.05/{n} = {0.05 / n:.5f}. "
             f"{len(sig)} intervals exclude zero; the largest P among them is {max(x['p_value'] for x in sig):.4f}; "
             f"{sum(x['p_value'] < 0.05 / n for x in sig)} of them also pass the Bonferroni level.")
L.append("")

# S: review round 2 checks
if "S" in N:
    S = N["S"]
    L += ["## S. Review round 2 checks", ""]
    for ls in ("scierc", "docred"):
        E = S["example_overlap"][ls]
        L.append(f"### Prompt strings removed, {ls}: {E['n_gold_before'] - E['n_gold_after']} of {E['n_gold_before']} gold removed "
                 f"({', '.join(E['example_strings_in_gold'])})")
        rows = []
        for m in ("qwen", "gptoss"):
            for k, v in E[m].items():
                if "diff" in v:
                    rows.append([NAME[m], k, f"{v['baseline']} at {v['threshold']}", f3(v["ours_f1"]), f3(v["baseline_f1"]), d(v)])
                else:
                    for mm, x in v.items():
                        rows.append([NAME[m], f"{k} {mm}", "", "", "", d(x)])
        table(["Model", "Comparison", "Extractor", "Ours", "Extractor F1", "Difference"], rows)
    G2 = S["genia_without_all_new_names"]
    L.append(f"### GENIA paragraph gain without all new names ({G2['n_gold_removed']} gold removed)")
    rows = []
    for m in ("qwen", "gptoss"):
        for mm, x in G2[m]["effect"].items():
            rows.append([NAME[m], mm, d(x)])
        rows.append([NAME[m], "extra found by type", str(G2[m]["extra_found_by_type"])])
        rows.append([NAME[m], "extra typed by type", str(G2[m]["extra_typed_by_type"])])
    table(["Model", "Score", "Value"], rows)
    L.append("### No schema labels that are words of the no schema prompt")
    rows = []
    for m in ("qwen", "gptoss"):
        for ls, v in S["no_schema_label_sources"][m].items():
            rows.append([NAME[m], ls, v["n_labels"], f"{100 * v['share_prompt_words']:.1f}%", str(v["by_prompt_word"]),
                         f"{v['conf_all_to_most_frequent']:.3f} (all to {v['most_frequent_gold_type']})"])
    table(["Model", "Label set", "Labels", "Prompt words", "By word", "Trivial floor"], rows)
    L.append("### Qwen3.8-27B: contrasts on units with no second request under either prompt")
    rows = []
    for k, v in S["retries"].items():
        if k == "gptoss_resent":
            continue
        rows.append([k, v["n_units"], d(v["det_fuzzy"]), d(v["conf_fuzzy"])])
    table(["Contrast", "Units", "Detection fuzzy", "Conformance fuzzy"], rows)
    GR = S["retries"]["gptoss_resent"]
    L.append(f"gpt-oss-120b replies with no entities sent once more: {GR['total']} ({GR['by_file']}); empty again: {GR['empty_again']}.")
    L.append("")

(HERE / "NUMBERS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", HERE / "NUMBERS.md", len(L), "lines")

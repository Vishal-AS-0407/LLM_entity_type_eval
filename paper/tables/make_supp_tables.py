"""Build Supplementary Tables S1 to S8 from analysis/numbers.json. No number is typed by hand.

    python3 sci_reports_v2/tex/make_supp_tables.py     # writes tex/tables/supp_S1.tex ... supp_S8.tex (numbered in the order the main text first cites them)

Plan: plan/sections/08_si_plan.md. Same format rules as make_tables.py. Runs that are not finished yet
(Qwen repeats, Qwen GENIA paragraph) print a line saying so instead of numbers, and the script reports it.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = json.loads((HERE.parent / "analysis" / "numbers.json").read_text())
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
MODEL = {"qwen": "Qwen3.8-27B", "gptoss": "gpt-oss-120b"}
SETS = {"scierc": "SciERC", "docred": "DocRED", "genia": "GENIA", "crossner_ai": "CrossNER AI",
        "crossner_literature": "CrossNER Literature", "crossner_music": "CrossNER Music",
        "crossner_politics": "CrossNER Politics", "crossner_science": "CrossNER Science"}
MODES = {"det_exact": "Detection, exact", "det_fuzzy": "Detection, fuzzy", "det_lenient": "Detection, lenient",
         "conf_exact": "Conformance, exact", "conf_fuzzy": "Conformance, fuzzy"}
SYS = {"GLiNER2 (descriptions)": "GLiNER2 with definitions", "GoLLIE-7B (matched)": "GoLLIE-7B with definitions",
       "GoLLIE-7B (rich)": "GoLLIE-7B with guidelines"}
PMIN = 2 / N["nboot"] if isinstance(N.get("nboot"), int) else 2 / 5000
PENDING = []


def n(x):
    x = int(x)
    return f"{x:,}".replace(",", "{,}") if x >= 10000 else str(x)


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def sgn(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.3f}"


def ci(d):
    return f"{sgn(d['diff'])} [{sgn(d['ci_low'])}, {sgn(d['ci_high'])}]"


def p(d):
    return "$<$0.001" if d["p_value"] < 0.001 else f"{d['p_value']:.3f}"


def sysname(s):
    return SYS.get(s, s)


def th(t):
    return "" if t in ("-", None) else f" at {t}"


def write(name, caption, label, colspec, header, rows, legend, size=r"\footnotesize"):
    body = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
            r"\setlength{\tabcolsep}{3.5pt}", rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule",
            ] + ([" & ".join(header) + r" \\"] if header else []) + ([] if (not header) or (rows and str(rows[0]).startswith(r"\midrule")) else [r"\midrule"])
    if not header and rows and str(rows[0]).startswith(r"\midrule"):
        rows = [rows[0][len(r"\midrule"):]] + rows[1:]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(str(c) for c in r) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",  r"\par\smallskip",
             rf"\noindent\parbox{{\linewidth}}{{\footnotesize {legend}}}", r"\end{table}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(body), encoding="utf-8")


def head(text, ncol):
    return rf"\midrule\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


# S6: margins over the strongest trained extractor, every label set and score
rows = []
for ls, name in SETS.items():
    for i, (m, mname) in enumerate(MODES.items()):
        q, g = N["G"][ls]["qwen"]["margins"][m], N["G"][ls]["gptoss"]["margins"][m]
        rows.append([name if i == 0 else "", mname, f"{sysname(q['baseline_system'])}{th(q['baseline_threshold'])}",
                     f3(q["baseline"]), ci(q), p(q), ci(g), p(g)])
    if ls != list(SETS)[-1]:
        rows.append(r"\midrule")
write("supp_S6", "Margins of both models over the strongest trained extractor on each label set, in all five scores",
      "tab:S6", "l l l r l r l r",
      ["Label set", "Score", "Strongest extractor", "F1", "Qwen3.8-27B margin [95\\% CI]", "P",
       "gpt-oss-120b margin [95\\% CI]", "P"], rows,
      "For each label set and score, the strongest extractor is the trained extractor with the highest F1 at its best "
      "threshold on the full label set (the threshold follows the name). F1 is its score. A margin is the F1 of the model "
      "minus the F1 of that extractor, with a paired bootstrap 95\\% confidence interval (CI) over documents or "
      f"sentences ({N['nboot']} resamples), and P is the two sided bootstrap P value. Exact, fuzzy and lenient are the three matching rules (Methods).", size=r"\scriptsize")

# S7: type accuracy given detection by type, SciERC and DocRED
EXTRA = ["GLiNER-large", "NuNER Zero", "GLiNER2", "GLiNER2 (descriptions)"]   # NuNER Zero was run on SciERC only


def best_conf(by):
    return max(by, key=lambda t: by[t]["conf_fuzzy"]["f1"] if "conf_fuzzy" in by[t] else -1)


rows = []
for ls in ("scierc", "docred"):
    G = N["G"][ls]
    cols = [("qwen", G["qwen"]["per_type"]), ("gptoss", G["gptoss"]["per_type"])]
    for s in EXTRA:
        by = G["systems"].get(s)
        cols.append((s, by[best_conf(by)]["per_type"] if by else {}))
    rows.append(head(SETS[ls], 8))
    for t in G["qwen"]["per_type"]:
        cells = []
        for _, pt in cols:
            v = pt.get(t, {})
            cells.append(f"{v['type_correct'] / v['aligned']:.3f} ({v['aligned']})" if v.get("aligned") else "n/a")
        rows.append([t, n(G["qwen"]["per_type"][t]["gold"]), *cells,
                     ])
write("supp_S7", "Type accuracy given detection, by type, on SciERC and DocRED", "tab:S7", "l r r r r r r r",
      ["Type", "Gold", "Qwen3.8-27B", "gpt-oss-120b", "GLiNER-large", "NuNER Zero", "GLiNER2, names only", "GLiNER2 with definitions"], rows,
      "Each cell gives the share of the gold mentions found (fuzzy matching) that also carry the right type, with the "
      "number found in brackets. Gold is the number of gold mentions of the type. Both models use the main prompt. Each "
      "trained extractor is shown at its threshold with the highest conformance F1. NuNER Zero was run on SciERC only "
      "(n/a, not run).", size=r"\scriptsize")

# S8: GENIA by type, with and without the cell line paragraph
K = N["K"]
runs = []
for m in ("qwen", "gptoss"):
    for r, lab in (("original", ""), ("with_paragraph", ", with paragraph")):
        if r in K[m]:
            runs.append((f"{MODEL[m]}{lab}", K[m][r]))
        else:
            PENDING.append(f"S8: {MODEL[m]} {r} ({K[m].get('status', 'missing')})")
rows = []
for t, g in sorted(K["gold_by_type"].items(), key=lambda kv: -kv[1]):
    rows.append([t.replace("_", " "), n(g), *(f"{v['recall_by_type'][t]:.3f} / {v['type_acc_by_type'][t]:.3f}" for _, v in runs)])
rows.append(r"\midrule")
rows.append(["All types", n(sum(K["gold_by_type"].values())),
             *(f"{v['det_fuzzy']['recall']:.3f} / {v['type_acc_given_det']:.3f}" for _, v in runs)])
R = N.get("R", {})
if len(runs) == 4 and R:
    rows.append(["Conformance F1", "", *(f"{v['conf_fuzzy']['f1']:.3f}" for _, v in runs)])
    rows.append(head("Paragraph minus original, F1 [95\\% CI]", 2 + len(runs)))
    for lab, key, src in (("Detection", "det_fuzzy", "all"), ("Conformance", "conf_fuzzy", "all"),
                          ("Detection, new names removed", "det_fuzzy", "new"),
                          ("Conformance, new names removed", "conf_fuzzy", "new")):
        dq, dg = ((K[m]["with_paragraph-original"][key] if src == "all"
                   else N["S"]["genia_without_all_new_names"][m]["effect"][key]) for m in ("qwen", "gptoss"))
        rows.append(rf"\multicolumn{{3}}{{@{{}}l}}{{{lab}}} & {ci(dq)} & & {ci(dg)} \\")
write("supp_S8", "Recall and type accuracy by type on GENIA, with and without a paragraph on cell lines", "tab:S8",
      "l r " + "r " * len(runs), ["Type", "Gold", *(lab for lab, _ in runs)], rows,
      "Each cell gives recall under fuzzy matching, with the type ignored, then type accuracy given detection. With "
      "paragraph: the main prompt plus one paragraph that restates the GENIA rule for cell lines (Methods). "
      f"{n(K['n_sentences'])} sentences. New names removed: the {N['S']['genia_without_all_new_names']['n_gold_removed']} gold mentions "
      "that contain a name the paragraph adds to those of the main prompt, the line names U937, THP-1, K562 and HL-60 "
      "and the cell type names T lymphocyte, monocyte, B cell, neutrophil and erythroid progenitor, are removed, "
      "together with every predicted string that contains one of them.", size=r"\scriptsize")

# S3: scoring choices
L = N["L"]
rows = [head("a. Label map: conformance F1 under fuzzy matching, full schema against no schema", 6)]
TIER = {"raw": "Spelling only", "tier0": "Prompt forms", "tier1": "Plurals and tags (used)", "tier2": "Definition nouns"}
for m in ("qwen", "gptoss"):
    for k, lab in TIER.items():
        for ls in ("scierc", "docred"):
            d = L[m]["label_map_schema_effect_conf_fuzzy"][k][ls]
            rows.append([MODEL[m] if k == "raw" and ls == "scierc" else "", lab if ls == "scierc" else "", SETS[ls],
                         f3(d["full"]), f3(d["none"]), ci(d)])
rows.append(head("b. Repeats: exact detection F1 on SciERC, main prompt against the strongest extractor", 6))
for m in ("qwen", "gptoss"):
    for k, v in L[m]["repeat_conventions_exact"].items():
        rows.append([MODEL[m] if k == "both collapsed" else "", k.capitalize(), f"{sysname(v['baseline'])}{th(v['threshold'])}",
                     f3(v["ours"]), f3(v["baseline_f1"]), sgn(v["margin"])])
rows.append(head("c. GLiNER-large at its default threshold of 0.5: exact detection on SciERC", 6))
for m in ("qwen", "gptoss"):
    d = L[m]["gliner_default_0.5_exact"]
    rows.append([MODEL[m], "Default threshold", "GLiNER-large at 0.5", f3(d["gliner_f1"] + d["diff"]), f3(d["gliner_f1"]), ci(d)])
rows.append(head(f"d. DocRED with every name of each entity as gold ({n(L['docred_n_gold_every_form'])} gold strings)", 6))
for m in ("qwen", "gptoss"):
    for k, v in L[m]["docred_every_surface_form"].items():
        rows.append([MODEL[m] if k == "det_exact" else "", MODES[k], f"{sysname(v['baseline'])}{th(v['threshold'])}",
                     f3(v["ours_f1"]), f3(v["baseline_f1"]), ci(v)])
rows.append(head("e. Learned label map (an analysis, not a scoring choice): conformance F1, full schema against no schema", 6))
for m in ("qwen", "gptoss"):
    for k, lab in (("none_conf_oracle_crossfit", "Learned map, other units"), ("none_conf_oracle", "Learned map, all units")):
        for ls in ("scierc", "docred"):
            o = N["R"][m][f"oracle_{ls}"]
            d = o["full-none_oracle_crossfit" if k.endswith("crossfit") else "full-none_oracle"]
            rows.append([MODEL[m] if k.endswith("crossfit") and ls == "scierc" else "", lab if ls == "scierc" else "",
                         SETS[ls], f3(o["full_conf"]), f3(o[k]), ci(d)])
    for i, (ls, v) in enumerate(N["S"]["no_schema_label_sources"][m].items()):
        rows.append(["", "Most frequent type" if i == 0 else "", SETS[ls], f3(N["R"][m][f"oracle_{ls}"]["full_conf"]),
                     f3(v["conf_all_to_most_frequent"]), ""])
write("supp_S3", "How common scoring choices change the results, and the learned label map", "tab:S3", "l l l r r l",
      ["Model", "Choice", "Label set or extractor", "Model F1", "Other F1", "Difference [95\\% CI]"], rows,
      "a, The four label maps, each adding to the one before (Methods). Spelling only lowercases a label and removes spaces, "
      "hyphens and underscores. Prompt forms also maps the forms our SciERC prompts used, generic term and other "
      "scientific term or OtherSciTerm, to Generic and OtherScientificTerm. Plurals and tags, the map used throughout, "
      "also accepts plurals and, for DocRED, the English words for the tags: person or people for PER, organization or the British "
      "spelling organisation for ORG, location for LOC, time for TIME, number, numeric or numerical for NUM, miscellaneous for "
      "MISC. Definition nouns also accepts nouns from the type definitions, for example approach and framework for "
      "Generic, dataset and corpus for Material, algorithm and technique for Method, measure for Metric, problem and "
      "goal for Task, concept for OtherScientificTerm, country and city for LOC, company and team for ORG, date and "
      "year for TIME. Model F1 is the full schema, Other F1 is no schema. b, Whether "
      "repeated strings are collapsed in the gold mentions, the predictions, both (used throughout) or neither; the "
      "strongest extractor is chosen again under each choice, so it can change. c, GLiNER-large at the threshold its "
      "authors suggest instead of its best threshold. d, Every name an entity has in the document counts as a gold "
      f"mention, instead of one name per entity. e, The no schema output only, with each of its labels mapped to the gold type "
      "it most often matches, the map being learned either from the other documents (other units) or from all of them "
      "(all units, which also sees the document it scores and so overstates what a map can do); most frequent type maps "
      "every label to the commonest gold type, a floor for any map; the full schema keeps the "
      "map used throughout. Because the map is learned from the gold annotation, it measures what the labels already say "
      "about the types; it is not a way of scoring. Differences are the model minus the other system, with paired bootstrap "
      f"95\\% confidence intervals.", size=r"\scriptsize")

# S5: checks on the main results
rows = [head("a. Grounding: share of predicted mentions found in the source text", 5),
        ['Label set', '', 'Qwen3.8-27B', 'gpt-oss-120b', 'Correct but not in text']]
for ls, name in SETS.items():
    M = N["M"][ls]
    rows.append([name, "", *(f"{M[m]['grounded_rate'] * 100:.1f}\\% of {n(M[m]['n_pred'])}" for m in ("qwen", "gptoss")),
                 str(M["qwen"]["ungrounded_correct"] + M["gptoss"]["ungrounded_correct"])])
excl = " and ".join(str(x) for x in N["N"]["excluded_docs"])
rows.append(head(f"b. SciERC margins over the strongest extractor without the two documents that contain a phrase from the span rules "
                 f"({N['N']['n_docs']} documents)", 5))
rows.append(['Score', 'Strongest extractor', 'Qwen3.8-27B', 'gpt-oss-120b', ''])
for k, lab in MODES.items():
    rows.append([lab, f"{sysname(N['N']['qwen'][k]['baseline'])}{th(N['N']['qwen'][k]['threshold'])}",
                 *(f"{ci(N['N'][m][k])}" for m in ("qwen", "gptoss")), ""])
rows.append(head("c. Run to run variation: three runs of the main prompt on SciERC, F1 mean (SD)", 5))
rows.append(['Score', '', 'Qwen3.8-27B', 'gpt-oss-120b', ''])
for k, lab in MODES.items():
    cells = []
    for m in ("qwen", "gptoss"):
        dv = N["A"][m]["decoding_variance"]
        if k in dv:
            cells.append(f"{dv[k]['mean']:.3f} ({dv[k]['sd']:.3f}), range {dv[k]['range']:.3f}")
        else:
            cells.append("pending")
            if k == "det_exact":
                PENDING.append(f"S5c: {MODEL[m]} ({dv.get('status')})")
    rows.append([lab, "", *cells, ""])
rows.append(head("d. Closer inputs on SciERC: type names against type names, definitions against definitions", 5))
rows.append(['Comparison', 'Score', 'Qwen3.8-27B', 'gpt-oss-120b', 'Extractor'])
MATCH = {"names_only_vs_names_extractors": "Names only against extractors given names",
         "full_schema_vs_gliner2_definitions": "Full schema against GLiNER2 with definitions",
         "names_only_vs_gliner2_definitions": "Names only against GLiNER2 with definitions"}
for k, lab in MATCH.items():
    for mm in ("det_fuzzy", "conf_fuzzy"):
        q = N["I"]["qwen"][k][mm]
        rows.append([lab if mm == "det_fuzzy" else "", MODES[mm], *(ci(N["I"][m][k][mm]) for m in ("qwen", "gptoss")),
                     f"{sysname(q['baseline'])}{th(q['threshold'])}"])
rows.append(head("e. What definitions add to GLiNER2: best conformance F1 under fuzzy matching", 5))
rows.append(['Label set', 'Type names', 'With definitions', 'Gain', ''])
for ls in ("scierc", "docred", "genia"):
    d = N["I_definitions_gain"].get(ls)
    if d:
        rows.append([SETS[ls], f"{f3(d['GLiNER2']['conf_fuzzy'])}{th(d['GLiNER2']['threshold'])}",
                     f"{f3(d['GLiNER2 (descriptions)']['conf_fuzzy'])}{th(d['GLiNER2 (descriptions)']['threshold'])}",
                     f"{sgn(d['gain'])}", ""])
write("supp_S5", "Checks on the main results", "tab:S5", "l l l l l",
      None, rows,
      "a, A predicted mention is grounded when its text occurs in the source text; each cell gives the grounded share "
      "of all predicted mentions, and the last column counts predictions that are not grounded yet match a gold mention. "
      "Predicted mentions are counted here before repeated strings in a unit are collapsed, so the DocRED counts are slightly "
      "higher than in Table 2. b, Documents "
      f"{excl} of the SciERC test split contain a phrase used in the span rules of the main prompt; margins are recomputed "
      "without them, with the strongest extractor named in the second column. c, SD, standard deviation; range, highest "
      "minus lowest of the three runs. d, Margins with 95\\% confidence intervals; the last column names the extractor. GLiNER2 received the definitions "
      "of the main prompt, which are worded differently from those of the full schema prompt. "
      "e, GLiNER2 given the type names only, and given the definitions of the main prompt.",
      size=r"\scriptsize")

# S2: threshold grids and checkpoints
E = N["Q"]["threshold_edges"]
CKPT = {"GLiNER-large": "urchade/gliner\\_large-v2.1", "GLiNER2": "fastino/gliner2-base-v1",
        "GLiNER2 (descriptions)": "fastino/gliner2-base-v1", "NuNER Zero": "numind/NuNER\\_Zero"}
rows = []
for ls, name in SETS.items():
    for i, (s, by) in enumerate(E.get(ls, {}).items()):
        any_mode = next(iter(by.values()))
        edge = [MODES[k].replace("Detection", "Det.").replace("Conformance", "Conf.") for k, v in by.items()
                if v["at_top"] or v["at_bottom"]]
        rows.append([name if i == 0 else "", sysname(s), CKPT.get(s, ""), f"{any_mode['grid_min']:g} to {any_mode['grid_max']:g}",
                     any_mode["n_grid"], ", ".join(f"{by[k]['best']:g}" for k in MODES if k in by),
                     "; ".join(edge) if edge else "none"])
write("supp_S2", "Threshold grids of the trained extractors and the best threshold for each score", "tab:S2",
      "l l l l r l l",
      ["Label set", "Extractor", "Checkpoint", "Grid", "Points", "Best thresholds", "Best at a grid edge"], rows,
      "Each extractor was scored at every threshold of its grid, and the paper reports it at the best threshold for each "
      "score. Best thresholds are given in the order detection exact, fuzzy and lenient, then conformance exact and fuzzy. "
      "The last column lists the scores whose best threshold is the lowest or highest point of the grid. Checkpoints are "
      "Hugging Face model names. GoLLIE-7B and spaCy have no threshold.", size=r"\scriptsize")

# S4: the family of tests held to the Bonferroni level
A, F, G = N["A"], N["F"], N["G"]
CN = {"full_schema": "full schema", "no_schema": "no schema", "names_only": "names only", "restricted": "reduced schema",
      "full_schema_type_filtered": "full schema, filtered", "enum_full_schema": "full schema with allowed labels",
      "enum_no_schema": "allowed labels only"}


def fam(m):
    out = []
    for k in ("full_schema-no_schema", "names_only-no_schema", "full_schema-names_only"):
        a, b = k.split("-")
        for mm in ("det_fuzzy", "conf_fuzzy"):
            out.append(("SciERC", f"{CN[a]} minus {CN[b]}", MODES[mm], A[m]["contrasts"][k][mm]))
    for k in ("restricted-full_schema", "restricted-full_schema_type_filtered"):
        a, b = k.split("-")
        out.append(("SciERC, kept types", f"{CN[a]} minus {CN[b]}", MODES["det_fuzzy"], A[m]["three_types"][k]["det_fuzzy"]))
    for k in ("enum_full_schema-full_schema", "enum_no_schema-no_schema", "names_only-enum_no_schema"):
        a, b = k.split("-")
        out.append(("SciERC", f"{CN[a]} minus {CN[b]}", MODES["conf_fuzzy"], A[m]["allowed_labels"][k]["conf_fuzzy"]))
    for mm in ("det_fuzzy", "conf_fuzzy"):
        out.append(("DocRED", "full schema minus no schema", MODES[mm], F[m]["full_schema-no_schema"][mm]))
    for ls in SETS:
        for mm in ("det_fuzzy", "conf_fuzzy"):
            out.append((SETS[ls], "main prompt minus strongest extractor", MODES[mm], G[ls][m]["margins"][mm]))
    return out


fq, fg = fam("qwen"), fam("gptoss")
assert len(fq) == len(fg) == 29
lev = 0.05 / 29
rows = [[a, b, c.replace(", fuzzy", ""), ci(x), p(x) + ("" if x["p_value"] < lev else "$^{\\dagger}$"),
         ci(y), p(y) + ("" if y["p_value"] < lev else "$^{\\dagger}$")] for (a, b, c, x), (_, _, _, y) in zip(fq, fg)]
write("supp_S4", "The 29 tests per model held to the corrected level", "tab:S4", "l l l l l l l",
      ["Label set", "Comparison", "Score", "Qwen3.8-27B [95\\% CI]", "P", "gpt-oss-120b [95\\% CI]", "P"], rows,
      "Differences in F1 under fuzzy matching, with paired bootstrap 95\\% intervals (not corrected) and two sided P "
      "values from 5000 resamples. The corrected level is 0.05/29, about 0.0017. A dagger marks a P value above it. "
      "Kept types: scored on the gold mentions of Task, Method and Metric only. Other comparisons in the text support "
      "these and are not part of the family. The GENIA detection margins treat sentences as independent; when blocks of "
      "5 to 20 consecutive sentences are resampled instead, the P value of gpt-oss-120b rises to between 0.002 and 0.005 "
      "and no longer passes the corrected level (Methods).", size=r"\scriptsize")

# S1: second requests and prompt overlap
S = N["S"]
QR = N["R"]["qwen_retries"]
PRN = {"main": "main prompt", "main_rep1": "main prompt, run 2", "main_rep2": "main prompt, run 3",
       "full_schema": "full schema", "names_only": "names only", "restricted": "reduced schema", "no_schema": "no schema",
       "enum_full_schema": "full schema with allowed labels", "enum_no_schema": "allowed labels only",
       "cellline": "main prompt with paragraph"}
rows = [head("a. Qwen3.8-27B: units that needed a second request, by label set and prompt", 5),
        ["Label set", "Prompt", "Units", "Second request", "Of these, cut off"]]
PO = list(PRN)
order = sorted(QR, key=lambda k: (["scierc", "docred", "genia", "crossner"].index(k.split("/")[0]),
                                   PO.index(k.split("/")[1]) if k.split("/")[1] in PO else 99, k))
for k in order:
    ls, pr = k.split("/")
    v = QR[k]
    lab = {"scierc": "SciERC", "docred": "DocRED", "genia": "GENIA"}.get(ls, "CrossNER " + ("AI" if pr == "ai" else pr.capitalize()))
    rows.append([lab, PRN.get(pr, "main prompt") if ls != "crossner" else "main prompt", str(v["units"]),
                 f"{v['model_side_retry']} ({100 * v['share']:.1f}\\%)", str(v["cut_off"])])
T = N["R"]["qwen_retries_total"]
rows.append(["All", "", n(T["units"]), f"{T['model_side_retry']} ({100 * T['model_side_retry'] / T['units']:.1f}\\%)",
             str(sum(v["cut_off"] for v in QR.values()))])
rows.append(head("b. Qwen3.8-27B: effects of the schema on the units that needed no second request under either prompt", 5))
rows.append(["Label set", "Comparison", "Units", "Detection [95\\% CI]", "Conformance [95\\% CI]"])
for k, v in S["retries"].items():
    if k == "gptoss_resent":
        continue
    ls, c = k.split(" ")
    a_, b_ = c.split("-")
    rows.append([SETS[ls], f"{CN[a_]} minus {CN[b_]}", str(v["n_units"]), ci(v["det_fuzzy"]), ci(v["conf_fuzzy"])])
for ls in ("scierc", "docred"):
    E_ = S["example_overlap"][ls]
    rows.append(head(f"{'c' if ls == 'scierc' else 'd'}. {SETS[ls]} without the strings that also occur in the prompts "
                     f"({n(E_['n_gold_before'] - E_['n_gold_after'])} of {n(E_['n_gold_before'])} gold mentions removed)", 5))
    rows.append(["Comparison", "Score", "Qwen3.8-27B", "gpt-oss-120b", "Extractor"])
    for mm in ("det_fuzzy", "conf_fuzzy"):
        q = E_["qwen"][f"margin_{mm}"]
        rows.append(["main prompt minus strongest extractor" if mm == "det_fuzzy" else "", MODES[mm],
                     *(ci(E_[m][f"margin_{mm}"]) for m in ("qwen", "gptoss")), f"{sysname(q['baseline'])}{th(q['threshold'])}"])
    for c in [k for k in E_["qwen"] if not k.startswith("margin")]:
        a_, b_ = c.split("-")
        for mm in ("det_fuzzy", "conf_fuzzy"):
            rows.append([f"{CN[a_]} minus {CN[b_]}" if mm == "det_fuzzy" else "", MODES[mm],
                         *(ci(E_[m][c][mm]) for m in ("qwen", "gptoss")), ""])
GR = S["retries"]["gptoss_resent"]
_RS = {"main": 0, "other": 0}
for _k, _v in GR["by_file"].items():
    _RS["main" if _k.endswith(("_main", "crossner_ai", "crossner_science")) else "other"] += _v
RESENT = f"{_RS['main']} from the main runs and {_RS['other']} from the other runs"
write("supp_S1", "Second requests and strings shared with the prompts", "tab:S1", "l l l l l", None, rows,
      "a, A unit needed a second request when the first reply was cut off at the token limit, empty or not readable "
      "as JSON (Methods); every unit ended with a usable reply. In the All row, a unit is counted once for each prompt. For gpt-oss-120b, "
      + str(GR["total"]) + " replies with no entities on SciERC, DocRED and CrossNER were sent once more (" + RESENT + "), and "
      + str(GR["empty_again"]) + " came back empty again. b, Paired bootstrap 95\\% intervals under fuzzy "
      "matching, on the units with no second request under both prompts of the comparison. c and d, Every gold mention and "
      "every prediction equal to a string that also occurs in the prompt, or to its plural, is removed: on SciERC "
      + ", ".join(S["example_overlap"]["scierc"]["example_strings_in_gold"]) + "; on DocRED "
      + ", ".join(S["example_overlap"]["docred"]["example_strings_in_gold"]) + ". The strongest extractor is chosen "
      "again on the reduced data.",
      size=r"\scriptsize")

print("wrote", *sorted(p.name for p in OUT.glob("supp_*.tex")))
print("PENDING:" if PENDING else "nothing pending", *PENDING, sep="\n  ")

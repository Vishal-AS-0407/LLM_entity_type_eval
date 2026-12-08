"""Build the five main-text tables from analysis/numbers.json. No number is typed by hand.

    python3 sci_reports_v2/tex/make_tables.py      # writes tex/tables/table1.tex ... table5.tex

Format rules (journal and authors):
- three decimals for scores;
- a thousands comma only for numbers with five or more digits (written {,});
- booktabs rules, no colour, no footnotes (notes go in the legend).
The legends here are drafts. The final wording is checked with tools/scan.py, like the text.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = json.loads((HERE.parent / "analysis" / "numbers.json").read_text())
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
MODEL = {"qwen": "Qwen3.8-27B", "gptoss": "gpt-oss-120b"}
SETS = [("scierc", "SciERC", "AI abstracts", "test", "documents"), ("docred", "DocRED", "Wikipedia", "dev", "documents"),
        ("genia", "GENIA", "Biomedicine", "test", "sentences"), ("crossner_ai", "CrossNER", "AI", "dev", "sentences"),
        ("crossner_literature", "", "Literature", "dev", "sentences"), ("crossner_music", "", "Music", "dev", "sentences"),
        ("crossner_politics", "", "Politics", "dev", "sentences"), ("crossner_science", "", "Science", "dev", "sentences")]
CITE = {"scierc": "luan2018scierc", "docred": "yao2019docred", "genia": "kim2004jnlpba", "crossner_ai": "liu2021crossner"}
COND = {"no_schema": "No schema", "names_only": "Names only", "full_schema": "Full schema", "main": "Main prompt",
        "restricted": "Reduced schema", "full_schema_type_filtered": "Full schema, filtered"}


def n(x):
    x = int(x)
    return f"{x:,}".replace(",", "{,}") if x >= 10000 else str(x)


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}"


def write(name, caption, label, colspec, header, rows, legend):
    body = [r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        body.append(r"\midrule" if r == "MID" else " & ".join(str(c) for c in r) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",  r"\par\smallskip",
             rf"\noindent\parbox{{\linewidth}}{{\footnotesize {legend}}}", r"\end{table}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(body), encoding="utf-8")


def systems_of(ls):
    s = list(N["G"][ls]["systems"])
    return ", ".join(x.replace(" (descriptions)", " with definitions").replace(" (matched)", "").replace(" (rich)", "")
                     for x in dict.fromkeys(s if "GoLLIE-7B (matched)" not in s else
                                            [y for y in s if not y.startswith("GoLLIE")] + ["GoLLIE-7B (matched)"]))


# Table 1: benchmarks
rows = []
for ls, bench, dom, split, unit in SETS:
    G, Q = N["G"][ls], N["Q"]["proper_names"][ls]
    b = rf"{bench}~\cite{{{CITE[ls]}}}" if ls in CITE else ""
    rows.append([b, dom, split, f"{n(G['n_units'])} {unit}", len(G["qwen"]["per_type"]), n(G["n_gold_collapsed"]),
                 pct(Q["proper_name_share"]), systems_of(ls)])
write("table1", "The four benchmarks and eight label sets used in this study", "tab:benchmarks",
      r"l l l r r r r >{\raggedright\arraybackslash}p{3.1cm}",
      ["Benchmark", "Domain", "Split", "Units", "Types", "Gold", "Proper (\\%)", "Trained extractors compared"],
      rows,
      "Gold is the number of distinct gold mentions after each unit is reduced to distinct lowercased strings (Methods); "
      "for DocRED, one name per entity, the first one the annotators listed. Proper is the percentage of gold mentions, "
      "not counting those at the start of a sentence, in which every word starts with a capital letter, ignoring short "
      "words such as \\emph{of} and \\emph{the}. dev, development split.")

# Table 2: schema conditions
rows = []
for m in ("qwen", "gptoss"):
    A = N["A"][m]["conditions"]
    for c in ("no_schema", "names_only", "full_schema", "main"):
        v = A[c]
        rows.append(["SciERC" if not rows or rows[-1] == "MID" else "", MODEL[m] if c == "no_schema" else "", COND[c],
                     n(v["n_pred"]), f3(v["det_fuzzy"]["f1"]), f3(v["conf_fuzzy"]["f1"]), f3(v["type_acc_given_det"]),
                     v["distinct_labels"], pct(v["inside_schema"])])
rows.append("MID")
for m in ("qwen", "gptoss"):
    F = N["F"][m]
    for c in ("no_schema", "full_schema"):
        v = F[c]
        rows.append(["DocRED" if rows[-1] == "MID" else "", MODEL[m] if c == "no_schema" else "", COND[c],
                     n(v["n_pred"]), f3(v["det_fuzzy"]["f1"]), f3(v["conf_fuzzy"]["f1"]), f3(v["type_acc_given_det"]),
                     v["distinct_labels"], pct(v["inside_schema"])])
    g, q = N["G"]["docred"][m], N["Q"]["docred_main_labels"][m]
    rows.append(["", "", COND["main"], n(g["n_pred"]), f3(g["ours"]["det_fuzzy"]["f1"]), f3(g["ours"]["conf_fuzzy"]["f1"]),
                 f3(g["type_acc_given_det"]), q["distinct_labels"], pct(q["inside_schema"])])
write("table2", "Detection and conformance of both models under each way of giving the schema", "tab:conditions",
      "l l l r r r r r r",
      ["", "Model", "Prompt", "Mentions", "Detection", "Conformance", "\\shortstack[r]{Type\\\\accuracy}", "Labels", "\\shortstack[r]{In\\\\schema (\\%)}"], rows,
      "Mentions is the number of predicted mentions, with repeated strings in a document counted once. "
      "Detection and conformance are F1 under fuzzy matching. Type accuracy is the type accuracy given detection: of the "
      "gold mentions found, the share that also has the right type. Labels is the number of distinct labels the model "
      "wrote, ignoring case. In schema is the percentage of predicted mentions whose label maps to one of the schema "
      "types. The main prompt words the definitions differently and adds "
      "span rules and one worked example (Methods). SciERC, 100 documents; DocRED, 998 documents.")

# Table 3: three type prompt
rows = []
for m in ("qwen", "gptoss"):
    T = N["A"][m]["three_types"]
    for c in ("no_schema", "full_schema", "restricted", "full_schema_type_filtered"):
        v = T[c]
        d = v["det_fuzzy"]
        rows.append([MODEL[m] if c == "no_schema" else "", COND[c], n(d["tp"] + d["fp"]), f3(d["precision"]),
                     f3(d["recall"]), f3(d["f1"]), f3(v["det_exact"]["f1"]), f3(v["det_lenient"]["f1"]),
                     f3(v["conf_fuzzy"]["f1"])])
    if m == "qwen":
        rows.append("MID")
write("table3", "Detection on the three kept SciERC types when the other three types are removed from the schema",
      "tab:three_types", "l l r r r r r r r",
      ["Model", "Prompt", "Mentions", "Precision", "Recall", "F1", "\\shortstack[r]{Exact\\\\F1}", "\\shortstack[r]{Lenient\\\\F1}", "\\shortstack[r]{Conformance\\\\F1}"], rows,
      f"Mentions is the number of predicted mentions scored. All prompts are scored against the {N['A']['n_gold_retained']} gold mentions of Task, Method and Metric only, "
      "with the type ignored except in the last column. Precision, recall and F1 use fuzzy matching, as does conformance F1. Reduced schema: the full schema prompt with the "
      "lines for Material, OtherScientificTerm and Generic removed. Full schema, filtered: the full schema output with "
      "only the mentions typed Task, Method or Metric kept. In the other rows all predicted mentions are "
      "scored, so a mention of a removed type counts as a false positive.")

# Table 4: allowed labels 2x2
rows = []
for m in ("qwen", "gptoss"):
    A = N["A"][m]["conditions"]
    cell = lambda c: f"{A[c]['conf_fuzzy']['f1']:.3f} ({pct(A[c]['inside_schema'])})"  # noqa: E731
    rows.append([MODEL[m], "No schema", cell("no_schema"), cell("enum_no_schema")])
    rows.append(["", "Names only", cell("names_only"), "not run"])
    rows.append(["", "Full schema", cell("full_schema"), cell("enum_full_schema")])
    if m == "qwen":
        rows.append("MID")
write("table4", "Conformance on SciERC with and without a list of allowed labels in the output format", "tab:allowed",
      "l l r r", ["Model", "Schema in the prompt", "Free output", "Allowed labels only"], rows,
      "Each cell gives conformance F1 under fuzzy matching, with the percentage of predicted mentions whose label is "
      "inside the schema in brackets. Allowed labels only: a JSON schema sent as the response format of each request "
      "limits the type field to the six SciERC type names. 100 documents.")

# Table 5: every system on SciERC
G = N["G"]["scierc"]
H = N["H_offsets"]["first"]
MODES = ["det_exact", "det_fuzzy", "det_lenient", "conf_fuzzy"]
rows = []
for m in ("qwen", "gptoss"):
    o = G[m]["ours"]
    rows.append([MODEL[m], "main prompt", n(G[m]["n_pred"]), *(f3(o[k]["f1"]) for k in MODES), f3(H[m]["f1"])])
for k, label in (("Llama-3.1-8B", "Llama-3.1-8B-Instruct"), ("gpt-oss-120b, low effort", "gpt-oss-120b, low effort")):
    e = G["gptoss"]["llm_extra"][k]
    rows.append([label, "main prompt", n(e["det_exact"]["tp"] + e["det_exact"]["fp"]), *(f3(e[kk]["f1"]) for kk in MODES),
                 f3(H[k]["f1"])])
rows.append("MID")
NAMES = {"GLiNER-large": "GLiNER-large", "GLiNER2": "GLiNER2", "GLiNER2 (descriptions)": "GLiNER2", "NuNER Zero": "NuNER Zero",
         "spaCy": "spaCy", "GoLLIE-7B (matched)": "GoLLIE-7B", "GoLLIE-7B (rich)": "GoLLIE-7B"}
INPUT = {"GLiNER-large": "type names", "GLiNER2": "type names", "GLiNER2 (descriptions)": "names and definitions",
         "NuNER Zero": "type names", "spaCy": "own labels", "GoLLIE-7B (matched)": "definitions",
         "GoLLIE-7B (rich)": "guidelines"}
for s, by in G["systems"].items():
    best = {k: max((e[k]["f1"] for e in by.values() if k in e), default=None) for k in MODES}
    th_det = max(by, key=lambda th: by[th]["det_fuzzy"]["f1"])
    conf = best["conf_fuzzy"] if s != "spaCy" else None
    rows.append([NAMES[s], INPUT[s], n(by[th_det]["n_pred"]), *(f3(best[k]) for k in MODES[:3]), f3(conf),
                 f3(H[s]["f1"]) if s in H else "n/a"])
write("table5", "All systems on SciERC, scored in the same way", "tab:scierc",
      "l l r r r r r r",
      ["System", "Input", "Mentions", "Exact", "Fuzzy", "Lenient", "Conformance", "\\shortstack[r]{Token\\\\positions}"], rows,
      "Exact, Fuzzy and Lenient are detection F1 under the three matching rules; Conformance is F1 under fuzzy matching. "
      "Token positions is detection F1 when each predicted string is placed at its first occurrence in the tokenized text "
      "and must match the first and last token of a gold mention. Each trained extractor is shown at its best threshold "
      "for each score; Mentions is the number of predictions at its best threshold for fuzzy detection. spaCy returns "
      "OntoNotes labels, which have no SciERC counterpart, so it has no conformance score (n/a). GoLLIE-7B reads "
      "Python class definitions: with definitions, the same one line definitions as our prompt; with guidelines, a "
      "paraphrase of the SciERC annotation guidelines. 100 documents, "
      f"{n(G['n_gold_collapsed'])} gold mentions.")
print("wrote", *sorted(p.name for p in OUT.glob("*.tex")))

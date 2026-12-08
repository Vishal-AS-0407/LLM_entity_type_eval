"""Numbers ledger for the IEEE Access paper.

    python analysis/tools/ledger.py            # writes planning/11_NUMBERS_LEDGER.md
    python analysis/tools/ledger.py --check    # also checks tex/main.tex (later phases)

Every number the paper may print is defined here once, read from a file in
analysis/data/, with the JSON path it came from. Drafting takes numbers
from the generated ledger, never from memory or from v8.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER / "data"
OUT_MD = PAPER / "planning" / "11_NUMBERS_LEDGER.md"
TEX = PAPER / "tex" / "main.tex"

_cache = {}


def J(rel):
    if rel not in _cache:
        with open(DATA / rel, encoding="utf-8") as f:
            _cache[rel] = json.load(f)
    return _cache[rel]


def get(rel, path):
    """Walk a '|'-separated path. Some source files use '|' inside their own key
    names (e.g. 'restricted_TaskMethodMetric|generic_ner'), so when a part is not a
    key, the next part is joined to it and tried again."""
    x = J(rel)
    parts = path.split("|")
    i = 0
    while i < len(parts):
        if isinstance(x, list):
            x = x[int(parts[i])]
            i += 1
            continue
        key, j = parts[i], i
        while key not in x and j + 1 < len(parts):
            j += 1
            key = key + "|" + parts[j]
        x = x[key]
        i = j + 1
    return x


ROWS = []   # (group, key, description, value, fmt, source)


def add(group, key, desc, value, source, fmt="%.3f"):
    ROWS.append((group, key, desc, value, fmt, source))


def fromj(group, key, desc, rel, path, fmt="%.3f"):
    add(group, key, desc, get(rel, path), "%s : %s" % (rel, path.replace("|", ".")), fmt)


C = "consolidated.json"
SETS = ["scierc", "docred", "genia", "crossner_ai", "crossner_literature",
        "crossner_music", "crossner_politics", "crossner_science"]
SET_NAME = {"scierc": "SciERC", "docred": "DocRED", "genia": "GENIA",
            "crossner_ai": "CrossNER AI", "crossner_literature": "CrossNER Literature",
            "crossner_music": "CrossNER Music", "crossner_politics": "CrossNER Politics",
            "crossner_science": "CrossNER Science"}


def build():
    # ── A. data description ─────────────────────────────────────────────────
    g = "A. Data"
    for s in SETS:
        fromj(g, f"{s}.units", f"{SET_NAME[s]}: evaluation units", C, f"{s}|n_units", "%d")
        fromj(g, f"{s}.gold_raw", f"{SET_NAME[s]}: gold mentions as annotated/loaded", C, f"{s}|n_gold_raw", "%d")
        fromj(g, f"{s}.gold", f"{SET_NAME[s]}: gold after symmetric collapse", C, f"{s}|n_gold_collapsed", "%d")
    lg = "v7_label_geometry.json"
    for s in SETS:
        fromj(g, f"{s}.proper_rate", f"{SET_NAME[s]}: proper-name rate of gold (S1)", lg,
              f"per_benchmark|{s}|S1_proper_name_rate")

    # ── B. what the schema contributes (prompt ablation) ────────────────────
    # Round 2: every ablation number is re-scored with the article's scorer
    # (tools/ablations_unified.py -> data/ablations_unified.json).
    g = "B. Schema ablation"
    U = "ablations_unified.json"
    for ds, sec in [("scierc", "scierc_ablation"), ("docred", "docred_ablation")]:
        conds = ["no_schema", "names_only", "full_schema"] if ds == "scierc" else ["no_schema", "full_schema"]
        fromj(g, f"abl.{ds}.n_docs", f"{ds} ablation documents", U, f"{sec}|n_docs", "%d")
        for cond in conds:
            base = f"{sec}|conditions|{cond}"
            for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
                fromj(g, f"abl.{ds}.{cond}.{m}", f"{ds} ablation {cond}: {m} F1", U, f"{base}|{m}|f1")
            for k in ["precision", "recall"]:
                fromj(g, f"abl.{ds}.{cond}.det_fuzzy.{k}", f"{ds} ablation {cond}: detection fuzzy {k}", U,
                      f"{base}|det_fuzzy|{k}")
                fromj(g, f"abl.{ds}.{cond}.det_lenient.{k}", f"{ds} ablation {cond}: detection lenient {k}", U,
                      f"{base}|det_lenient|{k}")
            fromj(g, f"abl.{ds}.{cond}.tagd", f"{ds} ablation {cond}: type accuracy given detection", U,
                  f"{base}|type_acc_given_det")
            fromj(g, f"abl.{ds}.{cond}.n_pred", f"{ds} ablation {cond}: predictions (collapsed)", U,
                  f"{base}|n_pred", "%d")
            fromj(g, f"abl.{ds}.{cond}.labels", f"{ds} ablation {cond}: distinct canonical labels", U,
                  f"{base}|labels|n_canonical", "%d")
            fromj(g, f"abl.{ds}.{cond}.surfaces", f"{ds} ablation {cond}: distinct raw label surfaces", U,
                  f"{base}|labels|n_raw_surfaces", "%d")
        pairs = ([("full_schema", "no_schema"), ("names_only", "no_schema"), ("full_schema", "names_only")]
                 if ds == "scierc" else [("full_schema", "no_schema")])
        for a, b in pairs:
            for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
                for k in ["diff", "ci_low", "ci_high"]:
                    fromj(g, f"abl.{ds}.{a}-{b}.{m}.{k}", f"{ds} {a} minus {b}, {m} {k}", U,
                          f"{sec}|contrasts|{a}_minus_{b}|{m}|{k}", "%+.3f")
        for i in range(10):
            lab, nn = get(U, f"{sec}|conditions|no_schema|labels|top_canonical|{i}")
            add(g, f"abl.{ds}.no_schema.top{i+1}", f"{ds} no-schema top canonical label #{i+1}: {lab}", nn,
                f"{U} : {sec}.conditions.no_schema.labels.top_canonical[{i}]", "%d")
    for t in ["0", "1", "2"]:
        for k in ["diff", "ci_low", "ci_high"]:
            fromj(g, f"abl.scierc.conf_tier{t}.{k}", f"SciERC conformance effect, label map tier {t}, {k}", U,
                  f"scierc_ablation|conf_effect_by_tier|{t}|full_minus_none|{k}", "%+.3f")
            fromj(g, f"abl.docred.conf_tier{t}.{k}", f"DocRED conformance effect, label map tier {t}, {k}", U,
                  f"docred_ablation|conf_effect_by_tier|{t}|{k}", "%+.3f")
        fromj(g, f"abl.scierc.tier{t}.no_schema.conf", f"SciERC no-schema conformance, tier {t}", U,
              f"scierc_ablation|conf_effect_by_tier|{t}|no_schema_conf_fuzzy")
    fromj(g, "abl.docred.no_schema.tokens", "DocRED no-schema mean tokens per prediction", U,
          "docred_ablation|conditions|no_schema|mean_tokens_per_pred")
    fromj(g, "abl.docred.full_schema.tokens", "DocRED full-schema mean tokens per prediction", U,
          "docred_ablation|conditions|full_schema|mean_tokens_per_pred")
    fromj(g, "abl.docred.gold.tokens", "DocRED gold mean tokens per mention (250 docs)", U,
          "docred_ablation|gold_mean_tokens")
    fromj(g, "abl.docred.n_concept", "DocRED no-schema predictions labeled concept", U,
          "docred_ablation|n_concept_preds", "%d")
    fromj(g, "abl.docred.no_concept.det_fuzzy", "DocRED no-schema without concept: detection fuzzy", U,
          "docred_ablation|no_schema_without_concept|det_fuzzy|f1")

    # ── C. restricted schema ────────────────────────────────────────────────
    g = "C. Restricted schema"
    R = "scierc_restricted"
    for gs in ["retained", "dropped", "all"]:
        fromj(g, f"r3.gold.{gs}", f"SciERC gold mentions, {gs} types", U, f"{R}|n_gold|{gs}", "%d")
    for cond in ["no_schema", "full_schema", "restricted"]:
        for gs in ["retained", "dropped"]:
            base = f"{R}|conditions|{gs}|{cond}"
            for k in ["precision", "recall", "f1"]:
                fromj(g, f"r3.{gs}.{cond}.{k}", f"{gs} gold, {cond}: detection fuzzy {k}", U, f"{base}|det_fuzzy|{k}")
            fromj(g, f"r3.{gs}.{cond}.exact_f1", f"{gs} gold, {cond}: detection exact F1", U, f"{base}|det_exact|f1")
        fromj(g, f"r3.{cond}.n_pred", f"{cond} predictions", U, f"{R}|conditions|retained|{cond}|n_pred", "%d")
        for t in ["Method", "Task", "Metric"]:
            fromj(g, f"r3.{cond}.recall.{t}", f"{cond} recall on {t}", U,
                  f"{R}|conditions|retained|{cond}|recall_by_type|{t}|recall")
    for gs in ["retained", "dropped"]:
        for a, b in [("restricted", "no_schema"), ("full_schema", "no_schema"), ("restricted", "full_schema")]:
            for m in ["det_exact", "det_fuzzy", "det_lenient"]:
                for k in ["diff", "ci_low", "ci_high"]:
                    fromj(g, f"r3.{gs}.{a}-{b}.{m}.{k}", f"{gs} gold: {a} minus {b}, {m} {k}", U,
                          f"{R}|contrasts|{gs}|{a}_minus_{b}|{m}|{k}", "%+.3f")
            for k in ["delta_precision_fuzzy", "delta_recall_fuzzy"]:
                fromj(g, f"r3.{gs}.{a}-{b}.{k}", f"{gs} gold: {a} minus {b}, {k}", U,
                      f"{R}|contrasts|{gs}|{a}_minus_{b}|{k}", "%+.3f")
    fromj(g, "r3.suppr_dropped", "restricted: recall suppression on dropped types vs no schema", U,
          f"{R}|suppression|restricted|suppression_dropped")
    fromj(g, "r3.suppr_kept", "restricted: recall suppression on retained types vs no schema", U,
          f"{R}|suppression|restricted|suppression_retained")
    fromj(g, "r3.selectivity", "selectivity ratio", U, f"{R}|suppression|restricted|selectivity", "%.2f")
    for k in ["suppression_retained", "suppression_dropped"]:
        fromj(g, f"r3.vs_six.{k}", f"restricted vs six-type prompt: {k}", U,
              f"{R}|suppression|restricted_vs_full_schema|{k}")
    fromj(g, "r3.vs_six.selectivity", "selectivity ratio vs six-type prompt", U,
          f"{R}|suppression|restricted_vs_full_schema|selectivity", "%.2f")
    # per-type recall suppression of the restricted prompt relative to the six-type prompt
    for gs, types in [("retained", ["Method", "Task", "Metric"]),
                      ("dropped", ["Material", "OtherScientificTerm", "Generic"])]:
        for t in types:
            rf = get(U, f"{R}|conditions|{gs}|full_schema|recall_by_type|{t}|recall")
            rr = get(U, f"{R}|conditions|{gs}|restricted|recall_by_type|{t}|recall")
            add(g, f"r3.vs_six.recall_full.{t}", f"six-type prompt recall on {t}", rf,
                f"{U} : {R}.conditions.{gs}.full_schema.recall_by_type.{t}.recall")
            add(g, f"r3.vs_six.recall_restricted.{t}", f"restricted prompt recall on {t}", rr,
                f"{U} : {R}.conditions.{gs}.restricted.recall_by_type.{t}.recall")
            add(g, f"r3.vs_six.suppr_pct.{t}", f"restricted vs six-type: recall drop on {t} (%)",
                100 * (1 - rr / rf), f"{U} : derived from the two recalls", "%.0f")
    # control: six-type output filtered to Task/Method/Metric predictions
    FT = "full_schema_type_filtered"
    base = f"{R}|conditions|retained|{FT}"
    for k in ["precision", "recall", "f1"]:
        fromj(g, f"r3.filtered.{k}", f"type-filtered six-type output: detection fuzzy {k}", U,
              f"{base}|det_fuzzy|{k}")
    fromj(g, "r3.filtered.exact_f1", "type-filtered six-type output: detection exact F1", U, f"{base}|det_exact|f1")
    fromj(g, "r3.filtered.n_pred", "type-filtered six-type output: predictions", U, f"{base}|n_pred", "%d")
    for a, b in [("restricted", FT), (FT, "full_schema")]:
        for m in ["det_exact", "det_fuzzy", "det_lenient"]:
            for k in ["diff", "ci_low", "ci_high"]:
                fromj(g, f"r3.retained.{a}-{b}.{m}.{k}", f"retained gold: {a} minus {b}, {m} {k}", U,
                      f"{R}|contrasts|retained|{a}_minus_{b}|{m}|{k}", "%+.3f")
    for ds, sec in [("scierc", "scierc_ablation"), ("docred", "docred_ablation")]:
        v = (get(U, f"{sec}|conditions|full_schema|type_acc_given_det")
             - get(U, f"{sec}|conditions|no_schema|type_acc_given_det"))
        add("B. Schema ablation", f"abl.{ds}.tagd_gain", f"{ds} gain in type accuracy given detection", v,
            f"{U} : {sec} full_schema minus no_schema type_acc_given_det", "%+.3f")
    for gs in ["retained", "dropped", "all"]:
        fromj(g, f"r3.proper.{gs}", f"proper-name rate (Table I measure), {gs} gold", U,
              f"{R}|proper_name_rate_S1|{gs}")

    # ── D. label enumeration ────────────────────────────────────────────────
    g = "D. Label enumeration"
    E_ = "scierc_enumeration"
    fromj(g, "cd.n_matched", "documents in matched comparison", U, f"{E_}|n_docs_matched", "%d")
    add(g, "cd.n_failed", "enum + full-schema documents without parseable output",
        len(get(U, f"{E_}|failed_enum_full_schema")), U + f" : {E_}.failed_enum_full_schema", "%d")
    for cond in ["no_schema", "enum_no_schema", "full_schema", "enum_full_schema"]:
        for scope in ["matched", "all_documents"]:
            for m in ["det_fuzzy", "conf_fuzzy"]:
                fromj(g, f"cd.{scope}.{cond}.{m}", f"{scope}: {cond} {m}", U, f"{E_}|{scope}|{cond}|{m}|f1")
    for m in ["det_fuzzy", "conf_fuzzy"]:
        for k in ["diff", "ci_low", "ci_high"]:
            fromj(g, f"cd.enumfull-full.{m}.{k}", f"matched: enum full minus full, {m} {k}", U,
                  f"{E_}|matched_enum_full_minus_full|{m}|{k}", "%+.3f")
    for a, b in [("enum_no_schema", "no_schema"), ("names_only", "enum_no_schema"), ("full_schema", "enum_no_schema")]:
        for m in ["det_fuzzy", "conf_fuzzy"]:
            for k in ["diff", "ci_low", "ci_high"]:
                fromj(g, f"cd.{a}-{b}.{m}.{k}", f"all 100: {a} minus {b}, {m} {k}", U,
                      f"scierc_ablation|contrasts|{a}_minus_{b}|{m}|{k}", "%+.3f")
    fromj(g, "cd.enum_no_schema.tagd", "enumeration without schema: type accuracy given detection", U,
          "scierc_ablation|conditions|enum_no_schema|type_acc_given_det")
    ec = "enum_compliance.json"
    fromj(g, "cd.enum_inside.generic", "share of labels inside the enum, no-schema prompt", ec,
          "constrained_generic|inside_rate", "%.3f")
    fromj(g, "cd.enum_inside.aligned", "share of labels inside the enum, schema prompt", ec,
          "constrained_schema_aligned|inside_rate", "%.3f")

    # ── K. round-2 analyses of cached outputs ───────────────────────────────
    g = "K. Round-2 analyses"
    R2 = "round2_analyses.json"
    B_ = "B_docred_all_mention_gold"
    fromj(g, "r2.docred.gold_first", "DocRED gold strings, first mention per entity", R2, f"{B_}|n_gold_first_mention", "%d")
    fromj(g, "r2.docred.gold_all", "DocRED gold strings, all mentions", R2, f"{B_}|n_gold_all_mentions", "%d")
    for lab in ["first_mention", "all_mentions"]:
        for m in ["det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"]:
            for k in ["diff", "ci_low", "ci_high"]:
                fromj(g, f"r2.docred.{lab}.{m}.{k}", f"DocRED margin, gold={lab}, {m} {k}", R2,
                      f"{B_}|{lab}|margins|{m}|{k}", "%+.3f")
            fromj(g, f"r2.docred.{lab}.{m}.base", f"DocRED strongest baseline, gold={lab}, {m}", R2,
                  f"{B_}|{lab}|margins|{m}|baseline", "%s")
    D_ = "D_genia_paragraph_split"
    for split in ["any_named_line", "new_names"]:
        for when in ["original", "with_paragraph"]:
            for grp in ["names", "other"]:
                fromj(g, f"r2.genia.{split}.{when}.{grp}.recall", f"GENIA cell_line recall, {split}, {when}, {grp}", R2,
                      f"{D_}|{split}|{when}|{grp}|recall")
                fromj(g, f"r2.genia.{split}.{when}.{grp}.gold", f"GENIA cell_line gold, {split}, {when}, {grp}", R2,
                      f"{D_}|{split}|{when}|{grp}|gold", "%d")
    for i in range(3):
        s_, nn = get(R2, f"{D_}|top_cell_line_strings|{i}")
        add(g, f"r2.genia.top_cell_line{i+1}", f"GENIA most frequent cell_line gold string #{i+1}: {s_}", nn,
            R2, "%d")
    E2 = "E_docred_per_type"
    for sysk, lab in [("ours", "ours"), ("GLiNER-large@0.3", "gliner"), ("spaCy@-", "spacy"),
                      ("GLiNER2 (descriptions)@0.5", "gliner2desc")]:
        for t in ["PER", "ORG", "LOC", "TIME", "NUM", "MISC"]:
            fromj(g, f"r2.docred.tagd.{lab}.{t}", f"DocRED type accuracy given detection, {lab}, {t}", R2,
                  f"{E2}|{sysk}|{t}|type_acc")
    for grp in ["names_only_extractors", "with_descriptions", "full_ablation_prompt_vs_described"]:
        for m in ["det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"]:
            for k in ["diff", "ci_low", "ci_high"]:
                fromj(g, f"r2.names_only_vs.{grp}.{m}.{k}", f"SciERC names-only prompt vs {grp}, {m} {k}",
                      R2, f"G_names_only_vs_extractors|{grp}|{m}|{k}", "%+.3f")
            fromj(g, f"r2.names_only_vs.{grp}.{m}.base", f"{grp}: strongest extractor for {m}", R2,
                  f"G_names_only_vs_extractors|{grp}|{m}|baseline", "%s")
    for lab, key in [("Llama-3.1-8B", "llama8b"), ("gpt-oss-120b, low effort", "low_effort")]:
        for grp in ["names_only_extractors", "with_descriptions"]:
            for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
                for k in ["diff", "ci_low", "ci_high"]:
                    fromj(g, f"r2.{key}_vs.{grp}.{m}.{k}", f"{lab} vs {grp}, {m} {k}", R2,
                          f"J_smaller_models_vs_groups|{lab}|{grp}|{m}|{k}", "%+.3f")
    for ls in ["scierc", "docred", "genia"]:
        for sysname, key in [("GLiNER2", "names"), ("GLiNER2 (descriptions)", "desc")]:
            fromj(g, f"r2.g2.{ls}.{key}.conf_fuzzy", f"{ls}: {sysname} best conformance (fuzzy)", R2,
                  f"K_descriptions_gain_gliner2|{ls}|{sysname}|conf_fuzzy")
            fromj(g, f"r2.g2.{ls}.{key}.det_fuzzy", f"{ls}: {sysname} best detection (fuzzy)", R2,
                  f"K_descriptions_gain_gliner2|{ls}|{sysname}|det_fuzzy_best")
        fromj(g, f"r2.g2.{ls}.desc_gain", f"{ls}: conformance gain from type descriptions (GLiNER2)", R2,
              f"K_descriptions_gain_gliner2|{ls}|gain_conf_fuzzy", "%+.3f")
    for ls in ["scierc", "docred"]:
        for t, v in get(R2, f"H_extra_type_correct|{ls}|extra_by_type").items():
            add(g, f"r2.extra_tc.{ls}.type.{t}", f"{ls}: extra correctly typed mentions on {t}", v, R2, "%+d")
        fromj(g, f"r2.extra_tc.{ls}.catch", f"{ls}: extra correctly typed mentions on catch-all types", R2,
              f"H_extra_type_correct|{ls}|extra_catch_all", "%d")
        fromj(g, f"r2.extra_tc.{ls}.total", f"{ls}: extra correctly typed mentions, all types", R2,
              f"H_extra_type_correct|{ls}|extra_total", "%d")
    for k in ["diff", "ci_low", "ci_high"]:
        fromj(g, f"r2.low_effort.lenient.{k}", f"low effort vs strongest, lenient detection {k}", R2,
              f"I_low_effort_lenient|{k}", "%+.3f")
    for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
        for k in ["diff", "ci_low", "ci_high"]:
            fromj(g, f"r2.scierc98.{m}.{k}", f"SciERC margin without the 2 docs containing a span-rule illustration, {m} {k}",
                  R2, f"L_scierc_without_span_rule_docs|margins|{m}|{k}", "%+.3f")
    for part in ["first_250", "all_998"]:
        for k in ["ours_det_fuzzy", "ours_conf_fuzzy", "spacy_det_fuzzy"]:
            fromj(g, f"r2.docred.{part}.{k}", f"DocRED {part}: {k}", R2, f"F_docred_subset|{part}|{k}")

    # ── E. unified comparison, eight label sets ─────────────────────────────
    g = "E. Unified comparison"
    for s in SETS:
        for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
            fromj(g, f"{s}.ours.{m}", f"{SET_NAME[s]} ours {m}", C, f"{s}|ours|{m}|f1")
        fromj(g, f"{s}.ours.n_pred", f"{SET_NAME[s]} ours predictions (collapsed)", C, f"{s}|ours|n_pred", "%d")
        for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
            mg = get(C, f"{s}|margins|{m}")
            add(g, f"{s}.best.{m}", f"{SET_NAME[s]} strongest baseline {m}: {mg['baseline_system']} @ {mg['baseline_threshold']}",
                mg["baseline"], f"{C} : {s}.margins.{m}.baseline")
            for k in ["diff", "ci_low", "ci_high"]:
                add(g, f"{s}.margin.{m}.{k}", f"{SET_NAME[s]} margin {m} {k}", mg[k], f"{C} : {s}.margins.{m}.{k}", "%+.3f")
            add(g, f"{s}.margin.{m}.p", f"{SET_NAME[s]} margin {m} p-value", mg["p_value"], f"{C} : {s}.margins.{m}.p_value", "%.3f")
    # averages over the five CrossNER domains
    for m in ["det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"]:
        vals = [get(C, f"crossner_{d}|margins|{m}|diff") for d in ["ai", "literature", "music", "politics", "science"]]
        add(g, f"crossner.mean_margin.{m}", f"CrossNER mean margin {m}", sum(vals) / 5,
            f"{C} : mean of crossner_*.margins.{m}.diff", "%+.3f")

    # ── F. SciERC: every system ─────────────────────────────────────────────
    g = "F. SciERC systems"
    syst = {"GLiNER2": None, "GLiNER2 (descriptions)": None, "NuNER Zero": None, "GLiNER-large": None, "spaCy": "-",
            "GoLLIE-7B (matched)": "-", "GoLLIE-7B (rich)": "-"}
    for sname in syst:
        by = get(C, f"scierc|systems|{sname}")
        for m in ["det_exact", "det_fuzzy", "det_lenient"]:
            th, best = max(((t, e[m]["f1"]) for t, e in by.items()), key=lambda x: x[1])
            add(g, f"scierc.{sname}.{m}", f"SciERC {sname} best {m} (threshold {th})", best,
                f"{C} : scierc.systems['{sname}'][{th}].{m}.f1")
            add(g, f"scierc.{sname}.{m}.th", f"SciERC {sname} threshold for {m}", th, f"{C}", "%s")
        typed = [(t, e) for t, e in by.items() if e.get("typed")]
        if typed:
            for m in ["conf_exact", "conf_fuzzy"]:
                th, best = max(((t, e[m]["f1"]) for t, e in typed), key=lambda x: x[1])
                add(g, f"scierc.{sname}.{m}", f"SciERC {sname} best {m} (threshold {th})", best,
                    f"{C} : scierc.systems['{sname}'][{th}].{m}.f1")
    for lab in ["Llama-3.1-8B", "gpt-oss-120b, low effort"]:
        k = "llama8b" if lab.startswith("Llama") else "low_effort"
        for m in ["det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"]:
            fromj(g, f"scierc.{k}.{m}", f"SciERC {lab} {m}", C, f"scierc|llm_extra|{lab}|{m}|f1")
            for kk in ["diff", "ci_low", "ci_high"]:
                fromj(g, f"scierc.{k}.margin.{m}.{kk}", f"SciERC {lab} vs strongest baseline {m} {kk}", C,
                      f"scierc|llm_extra_margins|{lab}|{m}|{kk}", "%+.3f")
        fromj(g, f"scierc.{k}.n_pred", f"SciERC {lab} predictions (collapsed)", C, f"scierc|llm_extra|{lab}|n_pred", "%d")
    for sname in ["GLiNER2", "GLiNER2 (descriptions)", "NuNER Zero", "GLiNER-large", "spaCy", "GoLLIE-7B (matched)", "GoLLIE-7B (rich)"]:
        for th, e in get(C, f"scierc|systems|{sname}").items():
            add(g, f"scierc.{sname}@{th}.n_pred", f"SciERC {sname} predictions at {th}", e["n_pred"], C, "%d")
            add(g, f"scierc.{sname}@{th}.exact_P", f"SciERC {sname} exact precision at {th}",
                e["det_exact"]["precision"], C)
            add(g, f"scierc.{sname}@{th}.exact_R", f"SciERC {sname} exact recall at {th}",
                e["det_exact"]["recall"], C)
    for t, v in get(C, "scierc|ours_per_type").items():
        add(g, f"scierc.ours.recall.{t}", f"SciERC ours detection recall (fuzzy), {t}",
            v["aligned"] / v["gold"], C)
    sp = "v7_f6_span_protocol_ext.json"
    for sname, key in [("SemantiGraph", "ours"), ("GLiNER2", "GLiNER2"), ("NuNER Zero", "NuNER Zero"),
                       ("GLiNER-large v2.1", "GLiNER-large"), ("spaCy en_core_web_lg", "spaCy")]:
        for occ in ["first", "all"]:
            fromj(g, f"span.{key}.{occ}", f"span-offset F1 ({occ} occurrence): {key}", sp,
                  f"systems|{sname}|{occ}|best|f1")
    fromj(g, "span.ours.unalignable", "our predictions not alignable to a source span", sp,
          "systems|SemantiGraph|first|best|unalignable_predictions", "%d")

    # ── G. protocol sensitivity ─────────────────────────────────────────────
    g = "G. Protocol sensitivity"
    f2 = "v7_f2_dedup_recompute.json"
    for conv in ["gold=dedup/pred=raw", "gold=dedup/pred=dedup", "gold=mention/pred=dedup", "gold=mention/pred=raw"]:
        for mode in ["exact", "fuzzy", "contains"]:
            fromj(g, f"dedup.{conv}.{mode}", f"SciERC margin, {conv}, {mode}", f2,
                  f"conventions|{conv}|margins|{mode}|margin", "%+.3f")
            fromj(g, f"dedup.{conv}.{mode}.base", f"SciERC strongest baseline, {conv}, {mode}", f2,
                  f"conventions|{conv}|margins|{mode}|baseline_name", "%s")
    for th in ["0.01", "0.1", "0.4", "0.5"]:
        for m in ["det_exact", "det_fuzzy"]:
            v = get(C, f"scierc|ours|{m}|f1") - get(C, f"scierc|systems|GLiNER-large|{th}|{m}|f1")
            add(g, f"thr.gliner@{th}.{m}", f"SciERC margin over GLiNER-large at threshold {th}, {m}", v,
                f"{C} : ours - systems['GLiNER-large'][{th}]", "%+.3f")
    for th in ["0.1", "0.5"]:
        fromj(g, f"thr.gliner.exact@{th}", f"GLiNER-large exact F1 at {th}", C, f"scierc|systems|GLiNER-large|{th}|det_exact|f1")
        fromj(g, f"thr.gliner.npred@{th}", f"GLiNER-large predictions at {th}", C, f"scierc|systems|GLiNER-large|{th}|n_pred", "%d")
    add(g, "llama.asym_exact", "Llama-3.1-8B exact F1 with repeats left in (asymmetric)", 0.4958,
        "data/results/scierc/model_scale_eval.json (reproduced in consolidated._reproduction)")

    # ── H. GENIA diagnosis ──────────────────────────────────────────────────
    g = "H. GENIA"
    for lab, path in [("ours", "genia|ours_per_type"),
                      ("guided", "genia|llm_extra|with convention paragraph|per_type"),
                      ("gliner", "genia|systems|GLiNER-large|0.4|per_type")]:
        pt = get(C, path)
        for t, v in pt.items():
            add(g, f"genia.{lab}.recall.{t}", f"GENIA {lab} detection recall (fuzzy) on {t}",
                v["aligned"] / v["gold"], f"{C} : {path}.{t}.aligned/gold")
            add(g, f"genia.{lab}.tagd.{t}", f"GENIA {lab} type accuracy given detection on {t}",
                v["type_correct"] / v["aligned"], f"{C} : {path}.{t}.type_correct/aligned")
            add(g, f"genia.gold.{t}", f"GENIA distinct gold strings of type {t}", v["gold"], f"{C} : {path}.{t}.gold", "%d")
    fromj(g, "genia.ours.n_pred", "GENIA our predictions", C, "genia|ours|n_pred", "%d")
    fromj(g, "genia.guided.n_pred", "GENIA guided predictions", C, "genia|llm_extra|with convention paragraph|n_pred", "%d")
    for m in ["det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"]:
        fromj(g, f"genia.guided.{m}", f"GENIA guided {m}", C, f"genia|llm_extra|with convention paragraph|{m}|f1")
        for kk in ["diff", "ci_low", "ci_high"]:
            fromj(g, f"genia.guided.margin.{m}.{kk}", f"GENIA guided vs strongest baseline {m} {kk}", C,
                  f"genia|llm_extra_margins|with convention paragraph|{m}|{kk}", "%+.3f")

    # ── I. SciERC per type (type accuracy given detection) ──────────────────
    g = "I. SciERC per type"
    def best_conf_th(system):
        by = get(C, f"scierc|systems|{system}")
        return max((t for t, e in by.items() if e.get("typed")), key=lambda t: by[t]["conf_fuzzy"]["f1"])
    for lab, sysname in [("gliner", "GLiNER-large"), ("nuner", "NuNER Zero"), ("gliner2", "GLiNER2"),
                         ("gliner2desc", "GLiNER2 (descriptions)")]:
        add(g, f"scierc.{lab}.best_conf_th", f"SciERC {sysname}: threshold of best conformance (fuzzy)",
            best_conf_th(sysname), C, "%s")
    for lab, path in [("ours", "scierc|ours_per_type"),
                      ("gliner", f"scierc|systems|GLiNER-large|{best_conf_th('GLiNER-large')}|per_type"),
                      ("nuner", f"scierc|systems|NuNER Zero|{best_conf_th('NuNER Zero')}|per_type"),
                      ("gliner2", f"scierc|systems|GLiNER2|{best_conf_th('GLiNER2')}|per_type"),
                      ("gliner2desc", f"scierc|systems|GLiNER2 (descriptions)|{best_conf_th('GLiNER2 (descriptions)')}|per_type"),
                      ("llama8b", "scierc|llm_extra|Llama-3.1-8B|per_type")]:
        pt = get(C, path)
        for t, v in pt.items():
            add(g, f"scierc.{lab}.tagd.{t}", f"SciERC {lab} type accuracy given detection, {t}",
                v["type_correct"] / v["aligned"] if v["aligned"] else 0.0, f"{C} : {path}.{t}")
            add(g, f"scierc.{lab}.aligned.{t}", f"SciERC {lab} detected mentions of {t}", v["aligned"], f"{C} : {path}.{t}", "%d")

    # ── J. validity ─────────────────────────────────────────────────────────
    g = "J. Validity"
    cp = "v8_contamination_probe.json"
    rows = get(cp, "rows")
    add(g, "contam.total_pred", "predictions classified", get(cp, "total_predictions"), cp + " : total_predictions", "%d")
    add(g, "contam.ungrounded_correct", "ungrounded and correct", get(cp, "total_ungrounded_correct"), cp, "%d")
    add(g, "contam.grounded_min", "lowest per-set grounded rate", min(r["grounded_rate"] for r in rows), cp, "%.3f")
    add(g, "contam.grounded_max", "highest per-set grounded rate", max(r["grounded_rate"] for r in rows), cp, "%.3f")
    for r in rows:
        add(g, f"contam.{r['benchmark']}.gold_not_in_source", f"{r['benchmark']} gold absent from source", r["gold_not_in_source_rate"], cp, "%.3f")
    dv = "scierc/decoding_variance.json"
    fromj(g, "var.n_runs", "repeated extraction runs", dv, "n_runs", "%d")
    fromj(g, "var.n_docs", "documents scored in all runs", dv, "n_docs_scored", "%d")
    for m in ["exact", "fuzzy", "lenient", "typed"]:
        fromj(g, f"var.sd.{m}", f"run-to-run SD, {m}", dv, f"spread|{m}|sd")
        fromj(g, f"var.range.{m}", f"run-to-run range, {m}", dv, f"spread|{m}|range")
    co = "cost_probe_genia.json"
    fromj(g, "cost.per_call", "measured cost per GENIA call (USD)", co, "cost_per_call_usd", "%.2e")
    fromj(g, "cost.genia_total", "projected GENIA test-set cost (USD)", co, "projected_total_usd", "%.3f")
    fromj(g, "cost.probe_calls", "probe calls", co, "probe_calls", "%d")


def fmt(v, f):
    try:
        return f % v
    except TypeError:
        return str(v)


def write_md():
    lines = ["# Numbers ledger (generated by `tools/ledger.py` — do not edit by hand)", "",
             "Every number the paper may print, read from `analysis/data/`.", ""]
    group = None
    for grp, key, desc, value, f, src in ROWS:
        if grp != group:
            group = grp
            lines += ["", "## " + grp, "", "| key | value | description | source |", "|---|---|---|---|"]
        lines.append("| `%s` | %s | %s | %s |" % (key, fmt(value, f), desc, src))
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("ledger: %d numbers -> %s" % (len(ROWS), OUT_MD))


if __name__ == "__main__":
    build()
    write_md()

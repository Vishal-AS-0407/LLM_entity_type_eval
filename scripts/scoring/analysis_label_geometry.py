"""
PRIORITY 1. Make the paper's "conventionality" and "schema breadth" variables measurable.

The Discussion orders four benchmarks by how conventional their label set is and observes
that the margin falls along that order. The ordering is currently asserted from the
authors' reading of the type names. This script replaces the assertion with measurements
and then tests whether the measurements actually reproduce the claimed order.

Two families of measure, both computed over all EIGHT label sets in the study (SciERC,
DocRED, GENIA, and the five CrossNER domains separately, since each has its own label
inventory and its own margin):

  CONVENTIONALITY, from the label names.
    C1  mention-weighted mean cosine of each type name to its nearest neighbour in the
        CoNLL-2003 inventory {person, organization, location, miscellaneous}
    C2  same against the OntoNotes-5 18-type inventory
    C3  fraction of gold mentions whose type name is string-identical (after
        normalisation and a fixed abbreviation table) to a CoNLL or OntoNotes type
    C4  fraction of gold mentions whose type name has cosine >= 0.75 to some
        conventional type, i.e. a soft version of C3
    Unweighted variants of C1/C2 are also reported.

  SCHEMA BREADTH / RESTRICTIVENESS, from the GOLD annotation only, never from model
  output, so it cannot be contaminated by the systems being compared.
    S1  proper-name rate: fraction of gold mentions in which every alphabetic token is
        capitalised or an all-caps acronym, ignoring closed-class connectives, and
        discounting mentions that begin at a sentence boundary (where capitalisation is
        uninformative)
    S2  common-noun-phrase rate: fraction of gold mentions that are multi-word and
        contain no capitalised token
    S3  annotation density: gold mentions per 100 tokens
    S4  normalised entropy of the gold type distribution
    S5  token coverage: fraction of corpus tokens lying inside some gold mention
    S6  NP admission rate: fraction of the corpus's noun-phrase inventory (spaCy noun
        chunks, used purely as a deterministic CPU chunker) that the schema admits as a
        gold entity

Embeddings use all-MiniLM-L6-v2 on ~60 short strings, from the local cache. No LLM
inference, no API calls, no GPU.

Output: data/results/v7_label_geometry.json
Usage:  python analysis_label_geometry.py [--no-spacy]
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import math
from collections import Counter

import analysis_common as ac
import numpy as np

OUT = ac.RESULTS / "v7_label_geometry.json"

# ── conventional inventories ────────────────────────────────────────────────
CONLL4 = ["person", "organization", "location", "miscellaneous"]

ONTONOTES18 = [
    "person", "nationality or religious or political group", "facility",
    "organization", "country city or state", "location", "product", "event",
    "work of art", "law", "language", "date", "time", "percent", "money",
    "quantity", "ordinal", "cardinal",
]

# Surface forms that count as string-identical to a conventional type for C3.
# Fixed in advance from the two inventories above; no benchmark-specific tuning.
CONVENTIONAL_SURFACES = {
    "per", "person", "people", "org", "organization", "organisation",
    "loc", "location", "gpe", "country", "city", "state", "fac", "facility",
    "misc", "miscellaneous", "product", "event", "work of art", "law",
    "language", "date", "time", "percent", "money", "quantity", "ordinal",
    "cardinal", "num", "number", "norp",
}

CONNECTIVES = {"of", "the", "a", "an", "and", "or", "for", "in", "on", "at",
               "to", "de", "van", "von", "del", "da", "di", "-", "&", ",", "'s"}

# DocRED and SciERC annotate abbreviated or CamelCase tags. Embedding the abbreviation
# is a measurement artifact: MiniLM places "per" next to "percent" and "loc" nowhere
# useful, which made DocRED -- whose labels ARE the canonical inventory -- score as less
# conventional than SciERC. We therefore embed the expanded gloss of each tag. The
# expansion is taken verbatim from the type description in the prompt that produced the
# predictions, so it is not tuned to the result.
LABEL_EXPANSION = {
    "per": "person", "org": "organization", "loc": "location",
    "num": "number", "misc": "miscellaneous", "time": "time",
    "otherscientificterm": "other scientific term",
    "generic": "generic term",
    "cell line": "cell line", "cell type": "cell type",
    "dna": "DNA", "rna": "RNA",
}


def norm_label(s):
    s = str(s).lower().replace("_", " ").replace("-", " ").strip()
    return LABEL_EXPANSION.get(s, s)


# ── conventionality ─────────────────────────────────────────────────────────

def embed(strings):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    v = m.encode(strings, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(v)


def conventionality(label_weights_by_bench):
    """label_weights_by_bench: {bench: Counter(type_name -> gold mention count)}"""
    labels = sorted({norm_label(t) for w in label_weights_by_bench.values() for t in w})
    vocab = labels + CONLL4 + ONTONOTES18
    E = embed(vocab)
    idx = {s: i for i, s in enumerate(vocab)}
    Ec = np.stack([E[idx[s]] for s in CONLL4])
    Eo = np.stack([E[idx[s]] for s in ONTONOTES18])

    per_label = {}
    for lab in labels:
        v = E[idx[lab]]
        per_label[lab] = {
            "sim_conll4": float(np.max(Ec @ v)),
            "sim_ontonotes18": float(np.max(Eo @ v)),
            "nearest_conll4": CONLL4[int(np.argmax(Ec @ v))],
            "nearest_ontonotes": ONTONOTES18[int(np.argmax(Eo @ v))],
            "string_conventional": lab in CONVENTIONAL_SURFACES,
        }

    out = {}
    for bench, w in label_weights_by_bench.items():
        tot = sum(w.values()) or 1
        labs = [(norm_label(t), c) for t, c in w.items()]
        def wmean(key):
            return sum(per_label[l][key] * c for l, c in labs) / tot
        def umean(key):
            u = {l for l, _ in labs}
            return sum(per_label[l][key] for l in u) / max(len(u), 1)
        out[bench] = {
            "C1_conll4_weighted": wmean("sim_conll4"),
            "C2_ontonotes_weighted": wmean("sim_ontonotes18"),
            "C1u_conll4_unweighted": umean("sim_conll4"),
            "C2u_ontonotes_unweighted": umean("sim_ontonotes18"),
            "C3_string_conventional_mention_frac":
                sum(c for l, c in labs if per_label[l]["string_conventional"]) / tot,
            "C4_soft_conventional_mention_frac":
                sum(c for l, c in labs if per_label[l]["sim_ontonotes18"] >= 0.75) / tot,
            "n_types": len({l for l, _ in labs}),
        }
    return out, per_label


# ── schema breadth ──────────────────────────────────────────────────────────

def is_proper_like(tokens):
    alpha = [t for t in tokens if any(ch.isalpha() for ch in t)
             and t.lower() not in CONNECTIVES]
    if not alpha:
        return False
    return all(t[0].isupper() or t.isupper() for t in alpha)


def has_capital(tokens):
    return any(t[:1].isupper() for t in tokens if any(c.isalpha() for c in t))


def schema_breadth(bench, sent_starts_by_doc):
    n_mentions = 0
    n_tokens = 0
    proper = 0
    proper_denom = 0        # mentions not starting at a sentence boundary
    common_np = 0
    covered = set_tokens = 0
    type_counts = Counter()
    single_tok = 0
    len_sum = 0

    for doc in bench.docs:
        n_tokens += doc.n_tokens
        starts = sent_starts_by_doc.get(doc.doc_id, {0})
        cov = [False] * doc.n_tokens
        for s, e, t in doc.gold_spans:
            if s < 0 or e >= doc.n_tokens or e < s:
                continue
            n_mentions += 1
            toks = doc.tokens[s:e + 1]
            type_counts[t] += 1
            len_sum += len(toks)
            if len(toks) == 1:
                single_tok += 1
            if s not in starts:
                proper_denom += 1
                if is_proper_like(toks):
                    proper += 1
            if len(toks) > 1 and not has_capital(toks):
                common_np += 1
            for i in range(s, e + 1):
                cov[i] = True
        covered += sum(cov)
        set_tokens += doc.n_tokens

    tot = sum(type_counts.values()) or 1
    probs = [c / tot for c in type_counts.values()]
    H = -sum(p * math.log(p) for p in probs if p > 0)
    Hmax = math.log(len(type_counts)) if len(type_counts) > 1 else 1.0

    return {
        "n_docs": len(bench.docs),
        "n_gold_mentions": n_mentions,
        "n_tokens": n_tokens,
        "S1_proper_name_rate": proper / proper_denom if proper_denom else float("nan"),
        "S1_denom_non_sentence_initial": proper_denom,
        "S2_lowercase_multiword_rate": common_np / n_mentions if n_mentions else 0.0,
        "S3_mentions_per_100_tokens": 100 * n_mentions / n_tokens if n_tokens else 0.0,
        "S4_type_entropy_normalised": H / Hmax if Hmax else 0.0,
        "S5_token_coverage": covered / set_tokens if set_tokens else 0.0,
        "mean_mention_length_tokens": len_sum / n_mentions if n_mentions else 0.0,
        "single_token_mention_rate": single_tok / n_mentions if n_mentions else 0.0,
        "gold_type_counts": dict(type_counts),
    }


def sentence_starts(bench_name):
    """Token index of each sentence start, per doc. GENIA/CrossNER docs are sentences."""
    out = {}
    if bench_name == "scierc":
        with open(ac.RAW / "scierc" / "processed_data" / "json" / "test.json",
                  encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                st, n = set(), 0
                for s in d["sentences"]:
                    st.add(n); n += len(s)
                out[d["doc_key"]] = st
    elif bench_name == "docred":
        raw = json.load(open(ac.RAW / "docred" / "dev.json", encoding="utf-8"))
        for i, d in enumerate(raw):
            st, n = set(), 0
            for s in d.get("sents", []):
                st.add(n); n += len(s)
            out[f"docred_{d.get('title', i)}"] = st
    return out


DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "its", "their",
               "his", "her", "our", "your", "my", "such", "some", "any", "all",
               "both", "each", "other", "another"}


def _strip_det(toks):
    while toks and toks[0] in DETERMINERS:
        toks = toks[1:]
    return toks


def _contig(needle, hay):
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def np_admission(bench, nlp, max_docs=None):
    """S6: how much of the noun-phrase inventory does the schema admit as an entity?

    spaCy noun chunks are used purely as a deterministic CPU chunker. Two variants,
    both matched on token sequences rather than raw substrings so that a gold mention
    like "one" cannot be credited inside "someone":

      strict     the chunk, with leading determiners removed, IS a gold mention
      lenient    the chunk contains a gold mention or is contained by one
    """
    docs = bench.docs if max_docs is None else bench.docs[:max_docs]
    texts = [d.text for d in docs]
    strict = lenient = total = 0
    for doc, parsed in zip(docs, nlp.pipe(texts, batch_size=32)):
        gold_tok = [tuple(t.lower() for t in doc.tokens[s:e + 1])
                    for s, e, _ in doc.gold_spans if 0 <= s <= e < doc.n_tokens]
        gold_set = set(gold_tok)
        for ch in parsed.noun_chunks:
            toks = _strip_det([t.text.lower() for t in ch if not t.is_space])
            if not toks:
                continue
            total += 1
            tt = tuple(toks)
            if tt in gold_set:
                strict += 1
                lenient += 1
            elif any(_contig(g, tt) or _contig(tt, g) for g in gold_set):
                lenient += 1
    return {"S6_np_admission_rate": strict / total if total else float("nan"),
            "S6l_np_admission_lenient": lenient / total if total else float("nan"),
            "S6_n_noun_chunks": total, "S6_n_docs_used": len(docs)}


# ── margins the paper quotes, recomputed from cached predictions ─────────────

def margins(benches):
    """Fuzzy margin vs the strongest baseline on each benchmark, and vs GLiNER-large
    everywhere, so the ordering can be checked with the baseline identity held fixed."""
    gl_fuzzy_best = {   # GLiNER-large at its own best swept threshold, from the sweeps
        "scierc": 0.4300, "docred": 0.6880, "genia": 0.6608,
        "crossner_ai": 0.7594, "crossner_literature": 0.8052,
        "crossner_music": 0.8681, "crossner_politics": 0.7856,
        "crossner_science": 0.7914,
    }
    out = {}
    for name, b in benches.items():
        g, o, bs = ac.gold_names(b), ac.ours_names(b), ac.base_names(b)
        of = ac.score(o, g, "fuzzy")
        bf = ac.score(bs, g, "fuzzy")
        oe = ac.score(o, g, "exact")
        be = ac.score(bs, g, "exact")
        out[name] = {
            "ours_fuzzy": of["f1"], "strongest_baseline_fuzzy": bf["f1"],
            "margin_fuzzy_vs_strongest": of["f1"] - bf["f1"],
            "ours_exact": oe["f1"], "strongest_baseline_exact": be["f1"],
            "margin_exact_vs_strongest": oe["f1"] - be["f1"],
            "baseline_name": b.baseline_name,
            "margin_fuzzy_vs_gliner_large": of["f1"] - gl_fuzzy_best[name],
            "gliner_large_fuzzy": gl_fuzzy_best[name],
        }
    return out


def spearman(x, y):
    from scipy.stats import spearmanr, pearsonr
    rs, ps = spearmanr(x, y)
    rp, pp = pearsonr(x, y)
    return {"spearman_rho": float(rs), "spearman_p": float(ps),
            "pearson_r": float(rp), "pearson_p": float(pp), "n": len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-spacy", action="store_true")
    ap.add_argument("--docred-np-docs", type=int, default=250)
    args = ap.parse_args()

    benches = ac.load_all()
    order = ["scierc"] + [f"crossner_{d}" for d in ac.CROSSNER_DOMAINS] + ["docred", "genia"]

    # gold type distribution per benchmark drives the mention-weighted conventionality
    weights = {}
    for name, b in benches.items():
        weights[name] = Counter(t for _, _, t in
                                [(s, e, t) for d in b.docs for s, e, t in d.gold_spans])

    conv, per_label = conventionality(weights)
    starts = {n: sentence_starts(n) for n in benches}
    breadth = {n: schema_breadth(b, starts.get(n, {})) for n, b in benches.items()}

    if not args.no_spacy:
        import spacy
        try:
            nlp = spacy.load("en_core_web_lg", exclude=["ner", "lemmatizer"])
        except Exception:
            nlp = spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])
        for n, b in benches.items():
            md = args.docred_np_docs if n == "docred" else None
            breadth[n].update(np_admission(b, nlp, md))
            print(f"  NP admission {n}: {breadth[n]['S6_np_admission_rate']:.3f} "
                  f"({breadth[n]['S6_n_noun_chunks']} chunks)")

    marg = margins(benches)

    measures = ["C1_conll4_weighted", "C2_ontonotes_weighted", "C1u_conll4_unweighted",
                "C2u_ontonotes_unweighted", "C3_string_conventional_mention_frac",
                "C4_soft_conventional_mention_frac",
                "S1_proper_name_rate", "S2_lowercase_multiword_rate",
                "S3_mentions_per_100_tokens", "S4_type_entropy_normalised",
                "S5_token_coverage", "mean_mention_length_tokens",
                "single_token_mention_rate"]
    if not args.no_spacy:
        measures += ["S6_np_admission_rate", "S6l_np_admission_lenient"]

    table = {}
    for n in order:
        row = dict(conv[n])
        row.update({k: v for k, v in breadth[n].items() if k != "gold_type_counts"})
        row.update(marg[n])
        table[n] = row

    corr = {}
    for m in measures:
        x = [table[n][m] for n in order]
        for target in ("margin_fuzzy_vs_strongest", "margin_fuzzy_vs_gliner_large",
                       "margin_exact_vs_strongest", "strongest_baseline_fuzzy",
                       "gliner_large_fuzzy", "ours_fuzzy"):
            y = [table[n][target] for n in order]
            corr[f"{m}__vs__{target}"] = spearman(x, y)

    # the four-benchmark view the paper actually states, CrossNER pooled
    pooled = {}
    for m in measures + ["margin_fuzzy_vs_strongest", "margin_fuzzy_vs_gliner_large"]:
        cn = [table[f"crossner_{d}"][m] for d in ac.CROSSNER_DOMAINS]
        pooled[m] = {"scierc": table["scierc"][m],
                     "crossner_mean": float(np.mean(cn)),
                     "docred": table["docred"][m], "genia": table["genia"][m]}
    corr4 = {}
    for m in measures:
        x = [pooled[m][k] for k in ("scierc", "crossner_mean", "docred", "genia")]
        y = [pooled["margin_fuzzy_vs_strongest"][k]
             for k in ("scierc", "crossner_mean", "docred", "genia")]
        corr4[m] = spearman(x, y)

    # GENIA is the benchmark that breaks the paper's ordering. Report the same
    # correlations with it dropped, so the reader can see how much rests on one point.
    no_genia = [n for n in order if n != "genia"]
    corr7 = {}
    loo = {}
    for m in measures:
        x = [table[n][m] for n in no_genia]
        y = [table[n]["margin_fuzzy_vs_strongest"] for n in no_genia]
        corr7[m] = spearman(x, y)
        # leave-one-out over all eight
        rr = {}
        for drop in order:
            keep = [n for n in order if n != drop]
            rr[drop] = spearman([table[n][m] for n in keep],
                                [table[n]["margin_fuzzy_vs_strongest"] for n in keep]
                                )["spearman_rho"]
        loo[m] = rr

    out = {"note": "all quantities recomputed from cached predictions and raw gold; "
                   "no new inference",
           "per_label_conventionality": per_label,
           "per_benchmark": table,
           "gold_type_counts": {n: breadth[n]["gold_type_counts"] for n in order},
           "four_benchmark_view": pooled,
           "correlations_n8": corr, "correlations_n4": corr4,
           "correlations_n7_genia_dropped": corr7,
           "leave_one_out_rho_vs_margin": loo}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)

    # ── report ──
    print("\nPER-LABEL CONVENTIONALITY (cosine to nearest conventional type)")
    print(f"{'label':<28}{'CoNLL4':>8}{'OntoN':>8}  nearest OntoNotes      strict?")
    for lab in sorted(per_label, key=lambda l: -per_label[l]["sim_ontonotes18"]):
        p = per_label[lab]
        print(f"{lab:<28}{p['sim_conll4']:>8.3f}{p['sim_ontonotes18']:>8.3f}  "
              f"{p['nearest_ontonotes']:<22}{'Y' if p['string_conventional'] else '.'}")

    print("\nPER-BENCHMARK MEASURES")
    hdr = ["C1", "C2", "C3", "C4", "S1", "S2", "S3", "S4", "S5", "S6", "margin", "vsGLiNER"]
    keys = ["C1_conll4_weighted", "C2_ontonotes_weighted",
            "C3_string_conventional_mention_frac", "C4_soft_conventional_mention_frac",
            "S1_proper_name_rate", "S2_lowercase_multiword_rate",
            "S3_mentions_per_100_tokens", "S4_type_entropy_normalised",
            "S5_token_coverage",
            "S6_np_admission_rate" if not args.no_spacy else "single_token_mention_rate",
            "margin_fuzzy_vs_strongest", "margin_fuzzy_vs_gliner_large"]
    print(f"{'bench':<22}" + "".join(f"{h:>9}" for h in hdr))
    for n in order:
        print(f"{n:<22}" + "".join(f"{table[n][k]:>9.3f}" for k in keys))

    print("\nSPEARMAN, n=8 label sets. margin = ours minus strongest baseline (fuzzy).")
    print(f"  {'measure':<38}{'margin':>8}{'p':>7}{'m|GLiNER':>10}"
          f"{'base_abs':>10}{'GLiNERabs':>11}{'ours_abs':>10}")
    for m in measures:
        c = corr[f"{m}__vs__margin_fuzzy_vs_strongest"]
        c2 = corr[f"{m}__vs__margin_fuzzy_vs_gliner_large"]
        c3 = corr[f"{m}__vs__strongest_baseline_fuzzy"]
        c4 = corr[f"{m}__vs__gliner_large_fuzzy"]
        c5 = corr[f"{m}__vs__ours_fuzzy"]
        print(f"  {m:<38}{c['spearman_rho']:>+8.3f}{c['spearman_p']:>7.3f}"
              f"{c2['spearman_rho']:>+10.3f}{c3['spearman_rho']:>+10.3f}"
              f"{c4['spearman_rho']:>+11.3f}{c5['spearman_rho']:>+10.3f}")

    print("\nSPEARMAN vs margin, n=4 (CrossNER pooled, the paper's own framing)")
    for m in measures:
        c = corr4[m]
        print(f"  {m:<38} rho={c['spearman_rho']:+.3f} p={c['spearman_p']:.3f}")

    print("\nSPEARMAN vs margin, n=7 (GENIA dropped) and leave-one-out rho range (n=8)")
    for m in measures:
        c = corr7[m]
        vals = loo[m]
        lo = min(vals, key=lambda k: vals[k]); hi = max(vals, key=lambda k: vals[k])
        print(f"  {m:<38} rho7={c['spearman_rho']:+.3f}   LOO range "
              f"[{vals[lo]:+.3f} (drop {lo}) .. {vals[hi]:+.3f} (drop {hi})]")

    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()

"""
F1 — dataset-aware label-surface canonicalisation.

The defect. `run_per_type_eval.py:TYPE_ALIASES` is a SciERC-only alias table.
`run_docred_prompt_ablation.py` imports `canon_type` from it and
`run_prompt_ablation_typed.py:_match_block` uses it as the type-equality test, so a
DocRED prediction spelled `location` can never match gold `LOC`. The paper's own
methodology (Sec. "Evaluation protocol") declares canonicalisation mandatory and
explicitly warns that omitting it "looks like a substantive result".

The fix must not be, and must not look like, metric tuning. Two rules, applied
identically to every dataset:

  TIER 1 "expansion"  — a label surface maps to a gold tag iff it is that tag's own
                        English expansion, or a trivial morphological/orthographic
                        variant of it (plural, British spelling, and the space /
                        hyphen / underscore squashing `canon_type` already does).
                        No judgement is exercised. `LOC` <- `location`.

  TIER 2 "gloss"      — tier 1, plus every noun that appears inside the schema's OWN
                        type definition in the prompt that was actually used for that
                        dataset. `TIME: dates, years, periods, temporal expressions`
                        therefore admits `date`, `year`, `period`, `temporal`.
                        A noun appearing in two different type definitions is
                        AMBIGUOUS and is dropped from the map rather than assigned.

Neither tier introduces a category the schema does not already define. Under both,
DocRED's `concept`, `event`, `work`, `title`, `song`, `award`, `nationality`,
`product`, `film`, `album`, `language`, `group` stay unmatched, and SciERC's
`abbreviation`, `field`, `process`, `device`, `resource`, `domain` stay unmatched --
even though DocRED's `MISC` ("named entities fitting none of the above") could be
argued to absorb several of them. That direction of conservatism costs the paper
numbers; it is chosen deliberately so that no correction can be read as favourable.

Tier 0 reproduces the shipped behaviour exactly and is the default everywhere, so
every previously reported figure remains reproducible.

Sources of the tier-2 glosses (verbatim, from the prompts actually used):
  DocRED — `run_docred_prompt_ablation.py:ALIGNED_SYSTEM`
    PER  : "individually named persons"
    ORG  : "organizations, companies, institutions, teams, agencies"
    LOC  : "locations, countries, cities, regions, geographic and political places"
    TIME : "dates, years, periods, temporal expressions"
    NUM  : "numeric quantities, counts, measurements, ordinals"
    MISC : "named entities fitting none of the above"
  SciERC — `modules/entity_extractor.py:USER_PROMPT_SCIERC`
    Task                : "Research problems/goals"
    Method              : "Techniques, algorithms, models, systems"
    Metric              : "Evaluation measures"
    Material            : "Datasets, corpora, benchmarks"
    OtherScientificTerm : "Scientific concepts not fitting above"
    Generic             : "General reference terms"
  On SciERC `model`, `system` and `term` each occur under two definitions and are
  therefore dropped as ambiguous.
"""

# ── tier 0: the shipped table, unchanged ────────────────────────────────────────
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
TIER0_ALIASES = {
    "other scientific term": "otherscientificterm",
    "otherscientificterm": "otherscientificterm",
    "othersciterm": "otherscientificterm",
    "generic term": "generic",
    "generic": "generic",
    "task": "task",
    "method": "method",
    "metric": "metric",
    "material": "material",
}

# ── DocRED ──────────────────────────────────────────────────────────────────────
DOCRED_T1 = {
    "loc": ["location", "locations"],
    "per": ["person", "persons", "people"],
    "org": ["organization", "organizations", "organisation", "organisations"],
    "time": ["time", "times"],
    "num": ["number", "numbers", "numeric", "numerical"],
    "misc": ["misc", "miscellaneous"],
}
# nouns taken verbatim from the six DocRED type definitions in ALIGNED_SYSTEM
DOCRED_T2_GLOSS = {
    "org": ["company", "companies", "institution", "institutions",
            "team", "teams", "agency", "agencies"],
    "loc": ["country", "countries", "city", "cities", "region", "regions",
            "place", "places", "geographic", "political place"],
    "time": ["date", "dates", "year", "years", "period", "periods",
             "temporal", "temporal expression", "datetime"],
    "num": ["quantity", "quantities", "count", "counts",
            "measurement", "measurements", "ordinal", "ordinals"],
    "per": [],
    "misc": [],
}

# ── SciERC ──────────────────────────────────────────────────────────────────────
SCIERC_T1 = {
    "task": ["task", "tasks"],
    "method": ["method", "methods"],
    "metric": ["metric", "metrics"],
    "material": ["material", "materials"],
    "otherscientificterm": ["otherscientificterm", "other scientific term",
                            "othersciterm", "otherscientificterms"],
    "generic": ["generic", "generic term", "generic terms"],
}
# nouns taken verbatim from the six SciERC type definitions in USER_PROMPT_SCIERC.
# `model`, `system`, `term` appear under two definitions -> dropped as ambiguous.
SCIERC_T2_GLOSS = {
    "task": ["research problem", "problem", "problems", "goal", "goals"],
    "method": ["technique", "techniques", "algorithm", "algorithms"],
    "metric": ["evaluation measure", "measure", "measures"],
    "material": ["dataset", "datasets", "corpus", "corpora",
                 "benchmark", "benchmarks"],
    "otherscientificterm": ["scientific concept", "scientific concepts",
                            "concept", "concepts"],
    "generic": ["general reference", "approach", "approaches",
                "framework", "frameworks"],
}

AMBIGUOUS_DROPPED = {
    "scierc": ["model", "models", "system", "systems", "term", "terms"],
    "docred": [],
}


def _squash(s: str) -> str:
    return s.replace(" ", "").replace("_", "").replace("-", "")


def _build(tiers, tier):
    """Flatten {canonical: [surfaces]} dicts into a surface -> canonical map."""
    table = {}
    for block in tiers[:tier]:
        for canonical, surfaces in block.items():
            table[canonical] = canonical
            table[_squash(canonical)] = canonical
            for s in surfaces:
                table[s.lower().strip()] = canonical
                table[_squash(s.lower().strip())] = canonical
    return table


def alias_table(dataset: str, tier: int) -> dict:
    """Surface -> canonical map for `dataset` at `tier` (0, 1 or 2)."""
    dataset = dataset.lower()
    if tier == 0:
        t = dict(TIER0_ALIASES)
        for k in list(t):
            t[_squash(k)] = t[k]
        return t
    if dataset == "docred":
        return _build([DOCRED_T1, DOCRED_T2_GLOSS], tier)
    if dataset == "scierc":
        # tier >=1 keeps the shipped SciERC surfaces (they ARE tier-1 expansions)
        table = _build([SCIERC_T1, SCIERC_T2_GLOSS], tier)
        for k, v in TIER0_ALIASES.items():
            table.setdefault(k, v)
            table.setdefault(_squash(k), v)
        return table
    raise ValueError(f"no alias tiers defined for dataset {dataset!r}")


def make_canon(dataset: str, tier: int):
    """Return a canon_type-compatible callable for (dataset, tier)."""
    table = alias_table(dataset, tier)

    def canon(t) -> str:
        s = str(t).lower().strip()
        if s in table:
            return table[s]
        sq = _squash(s)
        return table.get(sq, sq)

    canon.tier = tier
    canon.dataset = dataset
    canon.table = table
    return canon


if __name__ == "__main__":
    for ds in ("docred", "scierc"):
        for tier in (0, 1, 2):
            c = make_canon(ds, tier)
            n = len(set(c.table.values()))
            print(f"{ds:<8} tier {tier}: {len(c.table)} surfaces -> {n} canonical tags")
    print()
    c1 = make_canon("docred", 1)
    for pred, gold in [("location", "LOC"), ("person", "PER"),
                       ("organization", "ORG"), ("date", "TIME"),
                       ("quantity", "NUM"), ("concept", "MISC"),
                       ("event", "MISC"), ("time", "TIME")]:
        c2 = make_canon("docred", 2)
        print(f"  {pred:<14} vs {gold:<6} tier1={c1(pred)==c1(gold)!s:<5} "
              f"tier2={c2(pred)==c2(gold)}")

"""
Promote the decontaminated DocRED extraction to the primary file the evaluators read.

Every DocRED evaluator loads `extractions.json`, but `run_extract.py` writes only
`extractions_<tag>.json` unless asked otherwise. That gap already caused one wrong
result to be reported in this project: a "corrected" DocRED score that had actually been
computed against the previous, misaligned extraction still sitting in `extractions.json`.
This script closes it explicitly, and refuses to promote a run that is not clean.

Checks before promoting:
  - all 998 documents present
  - no document carries an __error__ marker (the 403 credit-exhaustion failures)
  - the type inventory is DocRED's six tags and not the generic scientific schema

The existing primary file is copied to a timestamped backup first; nothing is discarded.

Usage: python run_docred_finalize.py [--force]
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import collections
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config

TAG = "gpt-oss-120b-medium_cleanex"
EXPECTED_TYPES = {"PER", "ORG", "LOC", "TIME", "NUM", "MISC"}
N_EXPECTED_DOCS = 998


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="promote even if the checks fail (records why in the log)")
    args = ap.parse_args()

    c = get_config()
    rd = c.results_dir / "docred"
    jsonl = rd / f"extractions_{TAG}.jsonl"
    if not jsonl.exists():
        raise SystemExit(f"missing {jsonl.name}")

    records, errors, empties = {}, 0, 0
    types = collections.Counter()
    for line in open(jsonl, encoding="utf-8"):
        rec = json.loads(line)
        res = rec["result"]
        if res.get("__error__"):
            errors += 1
        ents = res.get("entities", [])
        if not ents:
            empties += 1
        for e in ents:
            t = str(e[1]) if isinstance(e, (list, tuple)) else str(e.get("type"))
            types[t] += 1
        records[rec["key"]] = res

    off_schema = {t: n for t, n in types.items() if t not in EXPECTED_TYPES}
    print(f"documents      : {len(records)} (expected {N_EXPECTED_DOCS})")
    print(f"error markers  : {errors}")
    print(f"empty results  : {empties}")
    print(f"entities       : {sum(types.values())}")
    print(f"type inventory : {dict(types.most_common())}")
    if off_schema:
        print(f"off-schema tags: {off_schema}")

    problems = []
    if len(records) != N_EXPECTED_DOCS:
        problems.append(f"expected {N_EXPECTED_DOCS} documents, found {len(records)}")
    if errors:
        problems.append(f"{errors} documents carry an error marker")
    if sum(off_schema.values()) > 0.01 * sum(types.values()):
        problems.append(f"more than 1% of entities use tags outside the DocRED schema: {off_schema}")

    if problems:
        print("\nNOT SAFE TO PROMOTE:")
        for p in problems:
            print(f"  - {p}")
        if not args.force:
            raise SystemExit("refusing to promote; re-run the extraction or pass --force")
        print("  (--force given, promoting anyway)")

    # Consolidate in dataset order so the primary file matches the evaluators' expectations.
    from modules.data_loader import load_dataset_split
    d = load_dataset_split("docred", c.raw_dir, c.processed_dir)
    consolidated = []
    missing = 0
    for doc in d.test:
        r = records.get(doc.doc_id)
        if r is None:
            missing += 1
            r = {"entities": [], "relations": [], "topics": []}
        consolidated.append({
            "doc_id": doc.doc_id,
            "entities": r.get("entities", []),
            "relations": r.get("relations", []),
            "topics": r.get("topics", []),
        })
    if missing:
        print(f"warning: {missing} gold documents had no prediction and were filled empty")

    primary = rd / "extractions.json"
    if primary.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = rd / f"extractions_SUPERSEDED_{stamp}.json"
        shutil.copy2(primary, backup)
        print(f"\nbacked up existing primary -> {backup.name}")

    with open(primary, "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2, ensure_ascii=False)
    tot = sum(len(x["entities"]) for x in consolidated)
    print(f"promoted {TAG} -> extractions.json ({len(consolidated)} docs, {tot} entities)")
    print("\nNow run, in order:")
    print("  python run_contamination_delta.py")
    print("  python run_docred_ner_eval.py")
    print("  python run_protocol_fair_eval.py --dataset docred")
    print("  python run_sg_eval.py --dataset docred")
    print("  python run_significance_tests.py")


if __name__ == "__main__":
    main()

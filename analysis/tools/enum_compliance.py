"""Share of emitted type labels that fall inside the six-value enum, per constrained run.

    python analysis/tools/enum_compliance.py    # writes data/enum_compliance.json

The enum was requested through the provider's structured-output interface, not compiled
into the sampler; this measures how strictly it was honoured. Reads the cached outputs
only. Labels are compared after lower-casing and trimming.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "results" / "scierc"
OUT = ROOT / "analysis" / "data" / "enum_compliance.json"

ENUM = {"task", "method", "metric", "material", "other scientific term", "generic term"}

res = {}
for name in ["constrained_generic", "constrained_schema_aligned"]:
    n = inside = docs = docs_ok = 0
    outside = Counter()
    for line in open(SRC / f"{name}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        docs += 1
        result = r.get("result") or {}
        if "__error__" in result:
            continue
        docs_ok += 1
        for e in result.get("entities", []) or []:
            t = str(e[1] if isinstance(e, (list, tuple)) and len(e) > 1 else
                    (e.get("type", "") if isinstance(e, dict) else "")).lower().strip()
            n += 1
            if t in ENUM:
                inside += 1
            else:
                outside[t] += 1
    res[name] = {"documents": docs, "documents_with_output": docs_ok, "labels": n,
                 "inside_enum": inside, "inside_rate": inside / n if n else None,
                 "outside_examples": outside.most_common(10)}
    print(name, res[name]["inside_rate"], n, outside.most_common(5))

OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("wrote", OUT)

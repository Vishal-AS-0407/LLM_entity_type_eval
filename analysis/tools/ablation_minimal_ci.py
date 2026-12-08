"""Names-only vs no-schema on SciERC: the cleaner contrast inside the prompt ablation.

    python analysis/tools/ablation_minimal_ci.py   -> data/ablation_minimal_ci.json

Both prompts request entities only (no relations) and differ in the role sentence's word
"scientific", in the type list, and in the no-schema prompt's general definition of an
entity. This uses exactly the scorer, canonical map (tier 1), bootstrap procedure and seed
of recompute_f9_detection_ci.py, so its intervals are comparable with Table II's.
No model is run.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
import os
os.chdir(ROOT)

import numpy as np
import recompute_f9_detection_ci as F9
from fix_type_canonicalisation import make_canon
from recompute_f1_conformance import load_scierc
from config import get_config

ds, docs, gt, conds, _ = load_scierc()
rd = get_config().results_dir / "scierc"
by_idx = {}
for line in open(rd / "prompt_abl_minimal_schema_gpt-oss-120b-medium.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    by_idx[int(rec["key"].split(":")[1])] = rec["result"].get("entities", [])
assert len(by_idx) == len(docs)
conds["minimal_schema"] = [[(str(n), str(t)) for n, t in by_idx[i]] for i in range(len(docs))]

out = {"n_docs": len(docs), "n_boot": F9.N_BOOT, "seed": 42, "contrasts": {}}
canon0, canon1 = make_canon(ds, 0), make_canon(ds, 1)
for a_name, b_name in [("minimal_schema", "generic_ner"), ("schema_aligned", "minimal_schema"),
                       ("schema_aligned", "generic_ner")]:
    np.random.seed(42)
    det = F9.paired(F9.counts(canon0, conds[a_name], gt, False),
                    F9.counts(canon0, conds[b_name], gt, False))
    np.random.seed(42)
    conf = F9.paired(F9.counts(canon1, conds[a_name], gt, True),
                     F9.counts(canon1, conds[b_name], gt, True))
    out["contrasts"][f"{a_name}_minus_{b_name}"] = {"detection": det, "conformance_tier1": conf}
    print(f"{a_name} - {b_name}: detection {det['observed_diff']:+.4f} "
          f"[{det['ci_low']:+.4f}, {det['ci_high']:+.4f}]  conformance {conf['observed_diff']:+.4f} "
          f"[{conf['ci_low']:+.4f}, {conf['ci_high']:+.4f}]")
p = ROOT / "analysis" / "data" / "ablation_minimal_ci.json"
json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
print("wrote", p)

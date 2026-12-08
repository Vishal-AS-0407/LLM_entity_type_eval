"""Copy the result files the IEEE Access paper cites into analysis/data/.

    python analysis/tools/sync_data.py

Copies (never moves) each file listed below from ../data/results/, preserving the
sub-path, and writes data/MANIFEST.sha256 so a later change to any source file is
detectable. Re-running is safe: files are re-copied and the manifest rewritten.

Files deliberately NOT copied, because they are superseded:
  scierc/significance_gliner2.json   pre-symmetric-deduplication margins (+0.080);
                                     the current values are in v7_f2_dedup_recompute.json
  significance_tests_SUPERSEDED_misaligned_docred.json
"""
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
SRC = PAPER.parent / "data" / "results"
DST = PAPER / "data"

FILES = [
    # what the schema contributes
    "scierc/prompt_ablation_typed.json",
    "docred/prompt_ablation_docred.json",
    "v7_f1_conformance_recompute.json",
    "v7_f9_detection_ci.json",
    # restricted schema
    "scierc/v7_r3_scierc_restricted_gpt-oss-120b-medium.json",
    # prompt vs decoder constraint
    "scierc/constrained_rescored_perdoc.json",
    # SciERC comparison
    "v7_f2_dedup_recompute.json",
    "v7_f6_span_protocol_ext.json",
    "scierc/model_scale_eval.json",
    "scierc/v7_gollie_scored.json",
    "v7_r2_typed_baselines.json",
    # round 2: typed baselines at every threshold (validity logs)
    "gliner2_typed_rerun_log.json",
    "typed_thresholds_r2_log.json",
    "gliner2_described_log.json",
    "gliner2_genia_docred_log.json",
    "v7_f12_per_type_perdoc.json",
    # CrossNER
    "v7_f8_margin_recompute.json",
    "v9_crossner_conformance.json",
    # DocRED
    "docred/protocol_fair_eval.json",
    "docred/gliner_threshold_sweep.json",
    # GENIA
    "genia/v7_r4_symmetric.json",
    "v7_genia_symmetric.json",
    # validity
    "v8_contamination_probe.json",
    "scierc/decoding_variance.json",
    "cost_probe_genia.json",
    # descriptors
    "v7_label_geometry.json",
]


DERIVED = [
    "consolidated.json",          # tools/consolidate.py
    "ablations_unified.json",     # tools/ablations_unified.py
    "round2_analyses.json",       # tools/round2_analyses.py
    "ablation_minimal_ci.json",   # tools/ablation_minimal_ci.py
    "enum_compliance.json",       # tools/enum_compliance.py
    "prompt_example_overlap.json",  # tools/prompt_example_overlap.py
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    lines, missing = [], []
    for rel in FILES:
        src = SRC / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = DST / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        lines.append("%s  %s" % (sha256(dst), rel))
    # files derived inside analysis/data by the tools/ scripts
    for rel in DERIVED:
        if (DST / rel).exists():
            lines.append("%s  %s" % (sha256(DST / rel), rel))
        else:
            missing.append(rel)
    # LF line endings so that `sha256sum -c MANIFEST.sha256` works on any system
    with open(DST / "MANIFEST.sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("copied %d files to %s" % (len(lines), DST))
    if missing:
        print("MISSING:", *missing, sep="\n  ")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

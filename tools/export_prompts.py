"""Write every prompt used in the study, word for word, to prompts/*.txt.

The text is read from the code that sent the requests, so the files and the code cannot
drift apart. Run from the repository root:  python tools/export_prompts.py
"""
import importlib, inspect, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
os.chdir(ROOT)
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
OUT = ROOT / "prompts"
OUT.mkdir(exist_ok=True)
written = []


def write(name, title, used_for, parts):
    lines = [f"# {title}", f"# Used for: {used_for}", ""]
    for label, text in parts:
        lines += [f"===== {label} =====", text.rstrip("\n"), ""]
    (OUT / name).write_text("\n".join(lines), encoding="utf-8")
    written.append((name, title))


ee = importlib.import_module("modules.entity_extractor")
write("01_scierc_main.txt", "SciERC main prompt",
      "the comparison with trained extractors on SciERC, and the Llama-3.1-8B and low reasoning effort runs",
      [("system", ee.SYSTEM_PROMPT_SCIERC), ("user (the text replaces {text})", ee.USER_PROMPT_SCIERC)])
write("02_docred_main.txt", "DocRED main prompt",
      "the comparison with trained extractors on DocRED (998 development documents)",
      [("system", ee.SYSTEM_PROMPT_DOCRED), ("user (the text replaces {text})", ee.USER_PROMPT_DOCRED)])

genia = importlib.import_module("run_genia_gptoss")
write("03_genia_main.txt", "GENIA main prompt", "the comparison on GENIA (JNLPBA test, 3,856 sentences)",
      [("system", genia.SYSTEM_PROMPT), ("user", "Extract biomedical entities from:\n\n<sentence>")])

cn = importlib.import_module("run_crossner_gptoss")
cnd = importlib.import_module("run_crossner_multidomain")
parts = []
for d in ["ai", "literature", "music", "politics", "science"]:
    parts.append((f"system, CrossNER {d}", cn.build_prompt(d, cnd.DOMAINS[d]["entity_types_for_prompt"])))
parts.append(("user (all domains)", "Extract entities from:\n\n<sentence>"))
write("04_crossner_main.txt", "CrossNER main prompts (five domains)", "the comparison on the five CrossNER domains", parts)

abl = importlib.import_module("run_prompt_ablation")
names = {"generic_ner": "no schema", "minimal_schema": "names only", "schema_aligned": "full schema"}
parts = []
for key, label in names.items():
    p = abl.PROMPTS[key]
    parts += [(f"{label} ({key}): system", p["system"]), (f"{label} ({key}): user prefix, followed by the text", p["user_prefix"])]
write("05_scierc_ablation.txt", "SciERC schema ablation prompts", "the schema ablation on SciERC", parts)

r3 = importlib.import_module("run_r3_scierc_restricted")
write("06_scierc_restricted.txt", "SciERC restricted prompt (three types)",
      "the restricted schema experiment. It is the full schema prompt of file 05 with the material, other scientific term, and generic term lines deleted",
      [("system", r3.RESTRICTED_SYSTEM), ("user prefix, followed by the text", r3.RESTRICTED_USER_PREFIX)])

dr = importlib.import_module("run_docred_prompt_ablation")
write("07_docred_ablation.txt", "DocRED schema ablation prompts", "the schema ablation on the first 250 DocRED development documents",
      [("full schema: system", dr.ALIGNED_SYSTEM), ("full schema: user prefix", dr.ALIGNED_USER),
       ("no schema: system", dr.GENERIC_SYSTEM), ("no schema: user prefix", dr.GENERIC_USER)])

cd = importlib.import_module("run_constrained_decoding_test")
write("08_allowed_label_schema.txt", "Allowed label list (JSON Schema of the structured output request)",
      "the allowed label experiment. The prompts are the no schema and full schema prompts of file 05",
      [("JSON Schema", json.dumps(cd.ENTITY_SCHEMA, indent=2))])

r4 = importlib.import_module("run_r4_genia_cellline")
write("09_genia_convention.txt", "GENIA prompt with the cell line convention paragraph",
      "the GENIA diagnostic run (written after the test results were seen; reported as a diagnostic only)",
      [("added paragraph", r4.CELL_LINE_GUIDANCE), ("full system prompt", r4.SYSTEM_PROMPT)])

# Baselines: GoLLIE guidelines, GLiNER2 descriptions, label strings.
src = (ROOT / "scripts/trained_extractors/run_gollie_baseline.py").read_text(encoding="utf-8")
start = src.index("SCIERC_TYPES = [")
end = src.index("def build_prompt")
write("10_gollie_guidelines.txt", "GoLLIE-7B guidelines (matched and rich)",
      "the GoLLIE-7B baseline on SciERC. Copied from scripts/trained_extractors/run_gollie_baseline.py",
      [("source", src[start:end])])

g2 = importlib.import_module("run_gliner2_described")
g2b = importlib.import_module("run_gliner2_genia_docred")
gb = importlib.import_module("baselines.gliner_baseline")
ge = importlib.import_module("run_genia_eval")
write("11_baseline_labels.txt", "Labels and descriptions given to the trained extractors",
      "GLiNER-large, GLiNER2, and NuNER Zero",
      [("SciERC and DocRED label strings", json.dumps({"scierc": gb.SCIERC_ENTITY_TYPES, "docred": gb.DOCRED_ENTITY_TYPES}, indent=2)),
       ("GENIA label strings", json.dumps(ge.GENIA_ENTITY_TYPES)),
       ("GLiNER2 descriptions, SciERC", json.dumps(g2.DESCRIPTIONS, indent=2)),
       ("GLiNER2 descriptions, GENIA", json.dumps(g2b.GENIA_DESC, indent=2)),
       ("GLiNER2 descriptions, DocRED", json.dumps(g2b.DOCRED_DESC, indent=2)),
       ("CrossNER labels (the same as the type list in the prompt)",
        json.dumps({d: cnd.DOMAINS[d]["entity_types_for_prompt"] for d in cnd.DOMAINS}, indent=2))])

llm = importlib.import_module("modules.llm_client")
write("12_request_settings.txt", "How the second model's requests were sent (the request function and its defaults)", "the gpt-oss-120b runs. Each calling script overrides the defaults; see the note at the end of this file",
      [("chat_json (scripts/common/modules/llm_client.py)", inspect.getsource(llm.chat_json)),
       ('settings actually used (the callers override the defaults above)', "Second model (gpt-oss-120b), every run: temperature 0.1, JSON object mode, reasoning effort medium\n(low only in the model scale check on SciERC, file extractions_gpt-oss-120b-low.json).\nmax_tokens: 4096 on SciERC and DocRED (run_extract.py, run_prompt_ablation_gptoss.py,\nrun_r3_scierc_restricted.py, run_docred_prompt_ablation.py, run_constrained_decoding_test.py);\n2048 on GENIA and CrossNER (run_genia_gptoss.py, run_crossner_gptoss.py, run_r4_genia_cellline.py).\nA request that still failed after the retries above came back empty. On SciERC, DocRED and CrossNER, a reply with\nno entities was later sent once more with the same settings (outputs/gpt-oss-120b_resent/), as the article's\nMethods describe; on GENIA such replies were kept.\n\nMain model (Qwen3.8-27B): the same prompts, sent by a separate runner, not by this function. Temperature 0.1,\nJSON object mode, the model's default thinking mode (no reasoning setting sent), 16384 tokens per reply, a reply\ncut off at that limit requested again with the limit doubled up to 32768, and an empty or unreadable reply\nrequested again until every unit had a usable reply. outputs/qwen3.8-27b/*.raw.jsonl logs every request.\n")])

idx = ["# Prompts", "", "Every prompt used in the study, exported word for word from the code by `tools/export_prompts.py`.", "",
       "| File | Content |", "|---|---|"] + [f"| `{n}` | {t} |" for n, t in written]
(OUT / "README.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
print("\n".join(n for n, _ in written))

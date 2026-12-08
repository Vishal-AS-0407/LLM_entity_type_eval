"""Write every prompt used in the study, word for word, to prompts/*.txt.

The text is read from the code that sent the requests, so the files and the code cannot
drift apart. Run from the repository root:  python tools/export_prompts.py
"""
import importlib, inspect, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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
src = (ROOT / "run_gollie_baseline.py").read_text(encoding="utf-8")
start = src.index("SCIERC_TYPES = [")
end = src.index("def build_prompt")
write("10_gollie_guidelines.txt", "GoLLIE-7B guidelines (matched and rich)",
      "the GoLLIE-7B baseline on SciERC. Copied from run_gollie_baseline.py",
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
write("12_request_settings.txt", "How every language model request was sent", "all language model runs",
      [("chat_json (modules/llm_client.py)", inspect.getsource(llm.chat_json))])

idx = ["# Prompts", "", "Every prompt used in the study, exported word for word from the code by `tools/export_prompts.py`.", "",
       "| File | Content |", "|---|---|"] + [f"| `{n}` | {t} |" for n, t in written]
(OUT / "README.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
print("\n".join(n for n, _ in written))

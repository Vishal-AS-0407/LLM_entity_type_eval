"""Supplementary Note: the SciERC schema condition prompts, the allowed-label JSON schema and the GENIA
cell line paragraph, copied verbatim from the code that ran the experiments (no text typed by hand).

    python3 sci_reports_v2/tex/make_supp_note.py     # writes tex/tables/supp_note1.tex

Only the assignments that hold the prompt text are evaluated; the run scripts are not imported.
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)
SRC = HERE.parent.parent                       # the repository root


def assigned(path, names, env=None):
    env = dict(env or {})
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            exec(compile(ast.Module([node], []), str(path), "exec"), {}, env)
    return env


P = assigned(SRC / "scripts/language_models/run_prompt_ablation.py", {"PROMPTS"})["PROMPTS"]
R3 = assigned(SRC / "scripts/language_models/run_r3_scierc_restricted.py", {"_DROP_BULLETS"})["_DROP_BULLETS"]
restricted = P["schema_aligned"]["system"]
for b in R3:
    assert b in restricted
    restricted = restricted.replace(b, "", 1)
E = assigned(SRC / "scripts/language_models/run_constrained_decoding_test.py", {"SCIERC_TYPES", "ENTITY_SCHEMA"})
G = assigned(SRC / "scripts/language_models/run_r4_genia_cellline.py", {"CELL_LINE_GUIDANCE"})["CELL_LINE_GUIDANCE"]
D = assigned(SRC / "scripts/language_models/run_docred_prompt_ablation.py", {"ALIGNED_SYSTEM", "ALIGNED_USER", "GENERIC_SYSTEM", "GENERIC_USER"})
docred_blocks = [("DocRED, no schema", D["GENERIC_SYSTEM"], D["GENERIC_USER"]),
                 ("DocRED, full schema", D["ALIGNED_SYSTEM"], D["ALIGNED_USER"])]

blocks = [("SciERC, no schema", P["generic_ner"]["system"], P["generic_ner"]["user_prefix"]),
          ("SciERC, names only", P["minimal_schema"]["system"], P["minimal_schema"]["user_prefix"]),
          ("SciERC, full schema", P["schema_aligned"]["system"], P["schema_aligned"]["user_prefix"]),
          ("SciERC, reduced schema", restricted, P["schema_aligned"]["user_prefix"])]


def verb(text):
    return "\\begin{verbatim}\n" + text.rstrip("\n") + "\n\\end{verbatim}\n"


def wrap(s, width=86):
    out = []
    for line in s.split("\n"):
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            out.append(line[:cut])
            line = "  " + line[cut:].lstrip()
        out.append(line)
    return "\n".join(out)


L = [r"\section*{Supplementary Note: prompts of the schema conditions}",
     "The four SciERC and the two DocRED schema condition prompts are given below exactly as sent. Each request held the system "
     "text shown and a user message made of the user prefix followed by the abstract or document. Long lines are wrapped here, "
     "and a wrapped line starts with two spaces. The main prompts of all "
     "benchmarks, with their worked examples, are released with the code (main article, Methods, Code availability).",
     ""]
for name, system, user in blocks + docred_blocks:
    L += [rf"\paragraph{{{name}.}}", r"\begin{small}", verb(wrap(system)), r"\end{small}",
          r"User prefix: \texttt{" + user.strip().replace("_", r"\_") + "}", ""]
L += [r"\paragraph{Allowed labels.}",
      "The SciERC no schema and full schema prompts above were sent with the following JSON schema as the response "
      "format of the request (strict mode, name \\texttt{entities}). With the no schema prompt, the six type "
      "names appeared only here.",
      r"\begin{small}", verb(wrap(json.dumps(E["ENTITY_SCHEMA"]))), r"\end{small}", "",
      r"\paragraph{GENIA paragraph on cell lines.}",
      "This paragraph was inserted into the GENIA main prompt directly after the line that defines cell\\_type. "
      "The main prompt already gave HeLa, Jurkat and NIH 3T3 as examples of cell lines.",
      r"\begin{small}", verb(wrap(G)), r"\end{small}", ""]
(OUT / "supp_note1.tex").write_text("\n".join(L), encoding="utf-8")
print("wrote", HERE / "tables" / "supp_note1.tex")

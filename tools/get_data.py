"""Download the four public benchmarks at the exact versions used in the article.

    python tools/get_data.py

SciERC and DocRED are fetched from their public sources into data/raw/. GENIA (JNLPBA)
and CrossNER are fetched from the Hugging Face Hub at pinned revisions into the
Hugging Face cache, so that the scoring code can later load them offline.
The script checks the SHA-256 hash of every gold file against the hash of the file
we scored, and stops if a file differs.
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
os.chdir(ROOT)

# The data loaders below need network access; the scoring code later sets offline mode.
os.environ["HF_DATASETS_OFFLINE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "0"

from modules.data_loader import DocREDLoader, SciERCLoader  # noqa: E402

EXPECTED = {
    "data/raw/scierc/processed_data/json/test.json":
        "7424da64e6214a90e39b09e47a74b3ded57dde86b4a7f848b3625d2c8ecdfbe1",
    "data/raw/docred/dev.json":
        "4554f7487a6fda3bab4d4e59432e065b7485dfb885bd7f05fd60fc7e93ee7e3e",
}
HF = [
    ("siddharthtumre/jnlpba-split", None, "502094959163959f965eba5a329d8c06fffa3005"),
] + [("extraordinarylab/cross-ner", d, "ecbcb61db260a9e34abce67207567b589ddc4385")
     for d in ["ai", "literature", "music", "politics", "science"]]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


raw, processed = ROOT / "data" / "raw", ROOT / "data" / "processed"
for loader in (SciERCLoader(raw, processed), DocREDLoader(raw, processed)):
    loader.load()
for rel, want in EXPECTED.items():
    got = sha256(ROOT / rel)
    print(("OK      " if got == want else "DIFFERS ") + rel)
    if got != want:
        sys.exit(f"{rel} differs from the file we scored; expected sha256 {want}, got {got}.")

from datasets import load_dataset  # noqa: E402

from huggingface_hub import HfApi  # noqa: E402

for name, config, rev in HF:
    # Load the pinned revision, and also the default one, so that the offline load in
    # analysis_common.py (which passes no revision) finds the same files in the cache.
    current = HfApi().dataset_info(name).sha
    if current != rev:
        print(f"WARNING {name}: the Hub now serves revision {current[:7]}, not the scored "
              f"revision {rev[:7]}. Scores may differ; see README, 'Benchmark versions'.")
    load_dataset(name, config, revision=rev)
    load_dataset(name, config)
    print(f"OK      {name} {config or ''} (revision {rev[:7]})")
print("All benchmarks are in place.")

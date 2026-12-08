"""Resumable model download, cache on D: to keep C: free.

snapshot_download resumes partial files, so this can be interrupted and
restarted as often as needed. Only the shards referenced by the canonical
index are fetched -- GoLLIE-7B also ships an unreferenced fp32 copy that
would otherwise add 27 GB of dead weight.

Usage:
  python fetch_model.py HiTZ/GoLLIE-7B
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
import sys
import time

os.environ.setdefault("HF_HOME", r"D:\hf_cache")

from huggingface_hub import snapshot_download  # noqa: E402

REPO = sys.argv[1] if len(sys.argv) > 1 else "HiTZ/GoLLIE-7B"

# Only the 2-shard bfloat16 set is referenced by pytorch_model.bin.index.json.
CANONICAL = {
    "HiTZ/GoLLIE-7B": [
        "config.json",
        "generation_config.json",
        "modeling_flash_llama.py",
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
        "pytorch_model.bin.index.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    ],
}

patterns = CANONICAL.get(REPO)

t0 = time.time()
print(f"[fetch] {REPO} -> {os.environ['HF_HOME']}", flush=True)
if patterns:
    print(f"[fetch] {len(patterns)} explicit files (skipping unreferenced shards)", flush=True)

for attempt in range(1, 6):
    try:
        path = snapshot_download(
            repo_id=REPO,
            allow_patterns=patterns,
            max_workers=4,
        )
        print(f"[fetch] OK in {time.time() - t0:.0f}s -> {path}", flush=True)
        break
    except Exception as e:
        print(f"[fetch] attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        if attempt == 5:
            print("[fetch] GIVING UP -- rerun to resume from partial files", flush=True)
            sys.exit(1)
        time.sleep(5 * attempt)

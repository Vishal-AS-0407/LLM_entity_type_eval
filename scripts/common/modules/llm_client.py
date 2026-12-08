"""
Robust, provider-agnostic LLM client + resumable concurrent extraction helper.

Design goals (per project requirements):
  * OpenAI-SDK compatible; switch to OpenRouter (open-weight gpt-oss etc.) via base_url.
  * Crash-safe & resumable: every item is checkpointed to a JSONL cache the instant it
    completes, so an interrupted run resumes exactly where it stopped and nothing is lost.
  * Concurrent (thread pool) with a visible tqdm progress bar.
  * JSON hardening: response_format=json_object plus a repair fallback (fence stripping /
    first-balanced-object extraction) because open-weight JSON adherence is provider-dependent.

Environment (.env):
  LLM_PROVIDER   = openrouter | openai            (default: openrouter)
  LLM_MODEL      = openai/gpt-oss-120b            (default primary model)
  LLM_EFFORT     = low | medium | high            (reasoning effort; default: low)
  OPEN_ROUTER_API / OPENAI_API_KEY                (keys)
"""

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional

from openai import OpenAI

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def get_llm_settings(model: Optional[str] = None, effort: Optional[str] = None) -> Dict:
    """Resolve provider/model/key/base_url from environment (with overrides)."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()
    effort = effort or os.getenv("LLM_EFFORT", "low")
    if provider == "openrouter":
        return {
            "provider": "openrouter",
            "api_key": os.getenv("OPEN_ROUTER_API", ""),
            "base_url": OPENROUTER_BASE,
            "model": model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
            "effort": effort,
        }
    return {
        "provider": "openai",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "base_url": None,
        "model": model or os.getenv("LLM_MODEL", "gpt-4o"),
        "effort": effort,
    }


def build_client(settings: Dict) -> OpenAI:
    kwargs = {"api_key": settings["api_key"]}
    if settings.get("base_url"):
        kwargs["base_url"] = settings["base_url"]
    return OpenAI(**kwargs)


# ── JSON hardening ────────────────────────────────────────────────────────────

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def repair_json(text: str) -> Optional[dict]:
    """Best-effort parse of a possibly-noisy LLM JSON reply."""
    if not text:
        return None
    # 1) direct
    try:
        return json.loads(text)
    except Exception:
        pass
    # 2) strip markdown fences
    stripped = _FENCE.sub("", text).strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass
    # 3) extract first balanced {...} object
    start = stripped.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(stripped)):
            c = stripped[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(stripped[start:i + 1])
                    except Exception:
                        break
    return None


def chat_json(client: OpenAI, model: str, system: str, user: str,
              max_tokens: int = 4096, temperature: float = 0.1,
              effort: Optional[str] = "low", retries: int = 4,
              timeout: float = 90.0) -> dict:
    """One chat completion returning parsed JSON. Retries with backoff; repairs JSON.

    A per-request timeout prevents a hung connection from blocking a worker forever.
    Returns {"__error__": ...} only if every attempt fails (caller treats as empty).
    """
    # Only gpt-oss (and other reasoning models) accept the `reasoning` control;
    # sending it to plain instruct models (Llama/Qwen/Mistral) triggers a 400/422.
    extra_body = {}
    if effort and "gpt-oss" in model.lower():
        extra_body["reasoning"] = {"effort": effort}
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=max_tokens,
                extra_body=extra_body or None,
                timeout=timeout,
            )
            content = resp.choices[0].message.content
            parsed = repair_json(content)
            if parsed is not None:
                return parsed
            last_err = f"unparseable JSON (len={len(content or '')})"
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            msg = last_err.lower()
            if any(t in msg for t in ("rate", "429", "timeout", "overloaded", "503", "502")):
                time.sleep(min(2 ** attempt, 20))
            else:
                time.sleep(1.0 + attempt)
    return {"__error__": last_err or "unknown"}


# ── Resumable, concurrent, checkpointed runner ────────────────────────────────

def run_cached(items: List, key_fn: Callable, work_fn: Callable,
               cache_path: Path, max_workers: int = 8, desc: str = "extract") -> Dict[str, dict]:
    """Run work_fn(item) over items concurrently, checkpointing each result to a JSONL cache.

    * Resumes: keys already present in cache_path are skipped.
    * Crash-safe: each completed result is appended+flushed immediately under a lock.
    * Progress: tqdm bar over the remaining items.

    Returns dict {key: result} covering ALL items (cached + newly computed).
    """
    from tqdm import tqdm

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    done: Dict[str, dict] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["key"]] = rec["result"]
                except Exception:
                    continue

    todo = [it for it in items if key_fn(it) not in done]
    if not todo:
        print(f"[{desc}] all {len(items)} items already cached at {cache_path.name}")
        return done

    print(f"[{desc}] {len(done)} cached, {len(todo)} to run "
          f"(workers={max_workers}) -> {cache_path.name}")

    lock = threading.Lock()
    fh = open(cache_path, "a", encoding="utf-8")

    def _persist(key: str, result: dict):
        with lock:
            fh.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            done[key] = result

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(work_fn, it): key_fn(it) for it in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
                key = futs[fut]
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001
                    result = {"__error__": str(e)}
                _persist(key, result)
    finally:
        fh.close()

    return done

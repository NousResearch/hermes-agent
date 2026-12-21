"""Browse Hugging Face for GGUF models the user can run.

The curated catalog is the front page; this module is the firehose behind it — day-0 models not yet
in the catalog, community quants, anything. Acquisition only: nothing here serves a model. A browsed
download lands in the machine-scoped models dir and from that moment the normal machinery owns it —
staleness bounce, preset generation from the real GGUF header, fit policy, placement pills.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
import urllib.error
from dataclasses import dataclass, replace

logger = logging.getLogger(__name__)

def _hf_base() -> str:
    """Hugging Face base URL. Reads HF_ENDPOINT at call time so mirrors
    (e.g. hf-mirror.com where huggingface.co is blocked) work regardless of
    import order relative to .env loading."""
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


_TIMEOUT_S = 15
# Rough-fit fill-in for pre-download pricing: a mid-size model's 64K-floor KV plus runtime
# overhead. Deliberately round — the verdict bands are coarse, not window grants.
_ROUGH_KV_AND_OVERHEAD = 4 << 30

# Tiny TTL cache: the pane fires a search per keystroke pause and re-opens repos the user flips
# between. Process-local, size-capped; upstream truth changes slowly at this granularity.
_CACHE: dict[str, tuple[float, object]] = {}
_CACHE_TTL_S = 300
_CACHE_MAX = 128


_RETRYABLE_HTTP = {429, 500, 502, 503, 504}


def _get_json(url: str) -> object:
    now = time.monotonic()
    hit = _CACHE.get(url)
    if hit and now - hit[0] < _CACHE_TTL_S:
        return hit[1]
    # hf-mirror.com's search API flakes intermittently (503s with valid bodies, slow cold
    # caches). Retry transient failures with short backoff before surfacing an error.
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hermes-local-models"})
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in _RETRYABLE_HTTP or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 2:
                raise
        time.sleep(0.8 * (attempt + 1))
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(min(_CACHE, key=lambda k: _CACHE[k][0]))
    _CACHE[url] = (time.monotonic(), data)
    return data


@dataclass(frozen=True)
class HFModelHit:
    repo: str                   # e.g. "unsloth/Qwen3.8-27B-GGUF"
    downloads: int
    likes: int
    updated: str                # ISO date from HF
    gated: bool


@dataclass(frozen=True)
class HFFileGroup:
    """One downloadable quant: a single GGUF or all parts of a split one."""

    label: str                  # e.g. "Q4_K_M" or the file stem
    paths: tuple[str, ...]      # repo-relative, split parts in order
    total_bytes: int
    fit: str = "unknown"        # fits-gpu | needs-ram | too-big | unknown


_QUANT_RE = re.compile(r"(?:IQ|Q)\d[_A-Z0-9]*|F16|BF16|F32", re.IGNORECASE)
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_COMPANION_RE = re.compile(r"(?:^|[-_.])(?:mmproj|dspark|mtp|draft)(?:[-_.]|$)", re.IGNORECASE)


def search_models(query: str, limit: int = 20) -> list[HFModelHit]:
    """Full-text search over HF models that ship GGUF files, most downloaded first (the closest
    public signal to 'trending')."""
    q = urllib.parse.quote(query.strip())
    url = (f"{_hf_base()}/api/models?search={q}&filter=gguf&sort=downloads"
           f"&direction=-1&limit={max(1, min(int(limit), 50))}")
    return [HFModelHit(repo=str(m.get("id", "")),
                       downloads=int(m.get("downloads") or 0),
                       likes=int(m.get("likes") or 0),
                       updated=str(m.get("lastModified") or ""),
                       gated=bool(m.get("gated")))
            for m in _get_json(url)]


def _quant_label(filename: str) -> str:
    m = _QUANT_RE.search(filename)
    return m.group(0).upper() if m else filename


def list_repo_tree(repo: str) -> list[dict]:
    """Every file in a repo's main branch, as the HF tree API lists it."""
    files = _get_json(f"{_hf_base()}/api/models/{urllib.parse.quote(repo)}/tree/main?recursive=true")
    return [f for f in files if isinstance(f, dict)] if isinstance(files, list) else []


def repo_files(repo: str) -> list[HFFileGroup]:
    """The servable GGUFs in a repo, grouped: split parts collapse into one entry (first part is
    what llama.cpp loads); mmproj/draft/MTP-head companions are excluded. Largest quant first."""
    files = list_repo_tree(repo)

    singles: list[tuple[str, int]] = []
    splits: dict[str, list[tuple[int, str, int]]] = {}
    for f in files:
        path = str(f.get("path", ""))
        if not path.lower().endswith(".gguf"):
            continue
        name = path.rsplit("/", 1)[-1].lower()
        # Vision projectors (mmproj), MTP heads, and draft models are companions, not standalone models.
        if _COMPANION_RE.search(name):
            continue
        size = int(f.get("size") or 0)
        m = _SPLIT_RE.search(path)
        if m:
            splits.setdefault(path[: m.start()], []).append((int(m.group(1)), path, size))
        else:
            singles.append((path, size))

    groups = [HFFileGroup(label=_quant_label(path), paths=(path,), total_bytes=size)
              for path, size in singles]
    for stem, parts in splits.items():
        parts.sort()
        groups.append(HFFileGroup(label=_quant_label(stem), paths=tuple(p for _, p, _ in parts),
                                  total_bytes=sum(s for _, _, s in parts)))
    groups.sort(key=lambda g: g.total_bytes, reverse=True)
    return groups


def rough_fit(total_bytes: int, budget) -> str:
    """Coarse pre-download verdict from file size alone (GGUF file size ≈ in-memory weights);
    the GGUF header refines this after download. Bands match the catalog pills' language."""
    need = total_bytes + _ROUGH_KV_AND_OVERHEAD
    # Local patch (HERMES_ALLOW_OVERSIZE): oversize groups are priced as needs-ram instead of
    # too-big so the download button stays enabled. Default ON; set the env var to 0 to restore.
    allow_oversize = os.environ.get("HERMES_ALLOW_OVERSIZE", "1").strip().lower() not in (
        "0", "false", "no", "off")
    if need <= budget.usable_vram_bytes:
        return "fits-gpu"
    if need <= budget.usable_vram_bytes + budget.ram_available_bytes or allow_oversize:
        return "needs-ram"
    return "too-big"


def priced_repo_files(repo: str, budget) -> list[HFFileGroup]:
    return [replace(g, fit=rough_fit(g.total_bytes, budget)) for g in repo_files(repo)]

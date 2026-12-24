"""Browse Hugging Face for GGUF models the user can run.

The curated catalog is the front page; this module is the firehose behind it — day-0 models not yet
in the catalog, community quants, anything. Acquisition only: nothing here serves a model. A browsed
download lands in the machine-scoped models dir and from that moment the normal machinery owns it —
staleness bounce, preset generation from the real GGUF header, fit policy, placement pills.
"""

from __future__ import annotations

import functools
import http.client
import json
import logging
import re
import struct
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace

from hermes_cli.local_runtime import sideload

logger = logging.getLogger(__name__)

_HF = "https://huggingface.co"
_TIMEOUT_S = 15
_HEADER_TIMEOUT_S = 5
# Rough-fit fill-in for pre-download pricing: a mid-size model's 64K-floor KV plus runtime
# overhead. Deliberately round — the verdict bands are coarse, not window grants.
_ROUGH_KV_AND_OVERHEAD = 4 << 30

# Tiny TTL cache: the pane fires a search per keystroke pause and re-opens repos the user flips
# between. Process-local, size-capped; upstream truth changes slowly at this granularity.
_CACHE: dict[str, tuple[float, object]] = {}
_CACHE_TTL_S = 300
_CACHE_MAX = 128


def _get_json(url: str) -> object:
    now = time.monotonic()
    hit = _CACHE.get(url)
    if hit and now - hit[0] < _CACHE_TTL_S:
        return hit[1]
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-local-models"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r:
        data = json.load(r)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(min(_CACHE, key=lambda k: _CACHE[k][0]))
    _CACHE[url] = (now, data)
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
_DFLASH_RE = re.compile(r"(?:^|[-_.])dflash\d*(?:[-_.]|$)", re.IGNORECASE)
# The architecture key as GGUF stores it: length-prefixed name, string type, value length.
_ARCHITECTURE_RE = re.compile(rb"\x14\0{7}general\.architecture\x08\0{3}(.{8})", re.DOTALL)


def search_models(query: str, limit: int = 20) -> list[HFModelHit]:
    """Full-text search over HF models that ship GGUF files, most downloaded first (the closest
    public signal to 'trending')."""
    q = urllib.parse.quote(query.strip())
    url = (f"{_HF}/api/models?search={q}&filter=gguf&sort=downloads"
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
    files = _get_json(f"{_HF}/api/models/{urllib.parse.quote(repo)}/tree/main?recursive=true")
    return [f for f in files if isinstance(f, dict)] if isinstance(files, list) else []


@functools.lru_cache(maxsize=256)
def _remote_architecture(repo: str, path: str) -> str:
    """``general.architecture`` of a GGUF on HF from its first 4 KB, "" when they do not hold it."""
    url = f"{_HF}/{urllib.parse.quote(repo)}/resolve/main/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-local-models", "Range": "bytes=0-4095"})
    with urllib.request.urlopen(req, timeout=_HEADER_TIMEOUT_S) as r:
        head = r.read(4096)
    m = _ARCHITECTURE_RE.search(head)
    if m is None:
        return ""
    return head[m.end(): m.end() + struct.unpack("<Q", m.group(1))[0]].decode("utf-8", "replace")


def _dflash_drafts(repo: str, paths: list[str]) -> set[str]:
    """The files among ``paths`` that are DFlash drafts. Full models carry the token in their names
    too, so the name only picks the files to check and the header decides (``dflash``, or a converter's
    ``gemma4-dflash-draft``). Quants of one model share a read. An unreadable header leaves its file
    listed: a stray draft costs less than a hidden model."""
    drafts: set[str] = set()
    architectures: dict[str, str] = {}
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        if not _DFLASH_RE.search(name):
            continue
        base = sideload.name_base(name)
        if base not in architectures:
            try:
                architectures[base] = _remote_architecture(repo, path)
            except (OSError, http.client.HTTPException) as exc:
                logger.info("DFlash check for %s stopped at %s: %s", repo, path, exc)
                break  # gated or offline: the next read would fail the same way
        if "dflash" in architectures[base].lower():
            drafts.add(path)
    return drafts


def model_paths(repo: str, paths: list[str]) -> list[str]:
    """The GGUFs among a repo's ``paths`` that are models. Vision projectors (mmproj), MTP heads, and
    draft models are companions, not standalone models."""
    ggufs = [p for p in paths
             if p.lower().endswith(".gguf") and not _COMPANION_RE.search(p.rsplit("/", 1)[-1])]
    drafts = _dflash_drafts(repo, ggufs)
    return [p for p in ggufs if p not in drafts]


def repo_files(repo: str) -> list[HFFileGroup]:
    """The servable GGUFs in a repo, grouped: split parts collapse into one entry (first part is
    what llama.cpp loads); mmproj/draft/MTP-head companions are excluded. Largest quant first."""
    sizes = {str(f.get("path", "")): int(f.get("size") or 0) for f in list_repo_tree(repo)}

    singles: list[tuple[str, int]] = []
    splits: dict[str, list[tuple[int, str, int]]] = {}
    for path in model_paths(repo, list(sizes)):
        size = sizes[path]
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
    if need <= budget.usable_vram_bytes:
        return "fits-gpu"
    if need <= budget.usable_vram_bytes + budget.ram_available_bytes:
        return "needs-ram"
    return "too-big"


def priced_repo_files(repo: str, budget) -> list[HFFileGroup]:
    return [replace(g, fit=rough_fit(g.total_bytes, budget)) for g in repo_files(repo)]

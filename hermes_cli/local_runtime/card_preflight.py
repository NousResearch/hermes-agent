"""Empirical per-card CUDA preflight for the managed local runtime.

A pinned llama.cpp CUDA build does not gracefully skip a GPU it cannot run on —
it hard-aborts (SIGABRT). On a mixed-architecture install (e.g. two current
Blackwell cards plus an older card whose PTX is incompatible with the build's
toolchain), ``llama-server`` with every card visible dies during the first
decode on the bad card, so the managed server cannot start at all, and the VRAM
budget would wrongly count the dead card's memory.

This module decides, per machine and per engine build, which visible cards the
engine can *actually execute on*, by running the real engine binary (``llama-cli``)
against a tiny bundled probe model once per candidate card, each in its own
``CUDA_VISIBLE_DEVICES=<i>`` process, and recording which cards decode cleanly.
No user configuration is involved: the result is empirical, needs no driver or
version parsing, and is cached across processes so it runs at most once per
(engine build, device set).

The two consumers share one source of truth:
  * the display (:func:`usable_cuda_cards`, via ``hardware._cuda_visible_rows``)
    sums only the verified cards' VRAM;
  * the launch (``supervisor`` via :func:`pinned_server_env`) pins the managed
    server's child environment to exactly those cards, so it never sees a card
    that would abort it.
When the user has pinned ``CUDA_VISIBLE_DEVICES`` themselves, user control wins
and no preflight runs.

The core works off the llama-server binary *path* (not an ``Engine`` object), so
both the display (which has the ``Engine``) and the supervisor (which retains
only the path) share it. CUDA-ness is inferred from the ``CUDA<idx>:`` device
lines that only a CUDA build's ``--list-devices`` emits — on a Vulkan/Metal/CPU
build no line matches and the preflight is a safe no-op. An explicit
``backend="cuda"`` short-circuits non-CUDA builds before any subprocess.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from hermes_cli.local_runtime.binaries import Engine

logger = logging.getLogger(__name__)

# The bundled probe model (see probe_model_gen.py for the spec and the
# reproducibility story). Loaded by every candidate card during the preflight.
_PROBE_MODEL = Path(__file__).with_name("probe_model.gguf")

# A per-card probe budget. Loading the ~0.9MB model plus one decode is well under
# this on real hardware (sub-second on a healthy card, a fast abort on a broken
# one); the timeout only bounds a hung driver.
_PROBE_TIMEOUT_S = 20

# ``--list-devices`` emits one indented line per card: "  CUDA0: Name (16283 MiB, …
# MiB free)". Capture the index from the prefix and require the trailing size
# clause so a stray "CUDA0:" in prose never parses as a device.
_DEVICE_LINE_RE = re.compile(r"CUDA(\d+):.*\(\d+\s*MiB,\s*\d+\s*MiB free\)\s*$")

_CACHE_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()  # serializes probe runs so concurrent callers don't double-probe
_MEMORY_CACHE: dict[str, list[int]] = {}

# SHA256 of the bundled probe asset (asserted by test_card_preflight). If the
# asset and this drift apart, the generator or the asset changed and both re-bless.
PROBE_MODEL_SHA256 = "3843b733bbf0cbb21f819f516e3f68a927672e301862c81bd1e3663232dbf809"


def _cache_path() -> Path:
    """Disk cache location (shared across the gateway, web and supervisor
    processes). Overridable in tests to dodge the hermes-home I/O guard."""
    from hermes_cli.local_runtime.binaries import runtimes_root

    return runtimes_root() / "card_preflight.json"


def parse_visible_devices(value: str) -> frozenset[int]:
    """Parse a ``CUDA_VISIBLE_DEVICES`` value into a set of physical device
    indices. An empty value means "no devices" (CUDA's own semantics); malformed
    entries are ignored. The values are physical indices — the same space the
    nvidia-smi rows and the preflight use — so the result needs no remapping."""
    out: set[int] = set()
    for part in (value or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            continue
    return frozenset(out)


def probe_model_path() -> Path:
    """The bundled probe model asset (package data, next to this module)."""
    return _PROBE_MODEL


def _probe_cli(binary: Path) -> Path | None:
    """The engine's llama-cli, which runs one prompt and exits — unlike
    llama-server, which stays resident. None when the directory has no cli.

    The cli name inherits the server binary's extension: Linux ships plain
    ``llama-cli``, Windows ships ``llama-cli.exe`` next to ``llama-server.exe``.
    """
    cli = binary.parent / f"llama-cli{binary.suffix}"
    return cli if cli.is_file() else None


def _list_devices(binary: Path) -> list[tuple[int, str]] | None:
    """(index, name) for every card the engine sees, in physical order. None on
    any probe failure (missing binary, bad output) — callers treat that as
    "cannot preflight". Only a CUDA build's output matches ``CUDA<idx>:``."""
    try:
        out = subprocess.run(
            [str(binary), "--list-devices"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
            cwd=str(binary.parent), check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    devices: list[tuple[int, str]] = []
    seen: set[int] = set()
    for line in (out.stdout + out.stderr).splitlines():
        m = _DEVICE_LINE_RE.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        if idx in seen:
            continue
        seen.add(idx)
        # Name = the text between "CUDA<i>:" and the trailing "(… MiB, … free)".
        name = line.split(":", 1)[1].strip()
        name = re.sub(r"\s*\(\d+\s*MiB,\s*\d+\s*MiB free\)\s*$", "", name).strip()
        devices.append((idx, name))
    return devices or None


def _probe_card(binary: Path, cli: Path, model: Path, index: int) -> bool:
    """True when the engine decodes one token on *index* alone. One real prompt
    byte forces a full forward pass (guards against a build that skipped the
    load-time warmup); a healthy card exits 0, an incompatible one aborts."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(index)
    try:
        proc = subprocess.run(
            [str(cli), "-m", str(model), "-n", "1", "-e"], input="a",
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=_PROBE_TIMEOUT_S, cwd=str(binary.parent), env=env, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _cache_key(binary: Path, devices: list[tuple[int, str]]) -> str:
    """Identity of (engine build, visible device set): a pin or a card change
    invalidates a stored result, so the probe re-runs when the hardware or the
    build it is judged against changes. The build is named by its install dir
    (e.g. ``llamacpp-cuda-12969-linux-x64``), which embeds the PM pin."""
    device_sig = "-".join(f"{idx}:{name}" for idx, name in sorted(devices))
    return f"{binary.parent.name}|{device_sig}"


def _load_cache(key: str) -> list[int] | None:
    """The stored card list for *key* (possibly an empty list), else None. A
    corrupt or missing cache is a miss, never an error."""
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return None
    value = entries.get(key)
    if isinstance(value, list) and all(isinstance(i, int) for i in value):
        return value
    return None


def _store_cache(key: str, cards: list[int]) -> None:
    """Persist *cards* under *key*. Fail-open: a cache write error only costs a
    re-probe later, never the launch or the display."""
    path = _cache_path()
    data: dict = {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    entries = data.get("entries")
    if not isinstance(entries, dict):
        entries = {}
    entries[key] = cards
    data["entries"] = entries
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        logger.debug("card preflight: could not persist cache to %s", path, exc_info=True)


def _preflight_cards(binary: Path | None, backend: str | None) -> frozenset[int] | None:
    """The verified subset of *binary*'s visible cards, or None when the
    preflight does not apply (non-CUDA, no engine/cli/model, nothing passed) —
    None means "all visible cards". ``backend`` may be None (infer CUDA from the
    device lines) or an explicit tag that short-circuits non-CUDA builds."""
    if backend is not None and backend != "cuda":
        return None
    if binary is None:
        return None
    cli = _probe_cli(binary)
    model = probe_model_path()
    if cli is None or not model.is_file():
        return None
    devices = _list_devices(binary)
    if not devices:
        return None
    if len(devices) == 1:
        return frozenset(idx for idx, _ in devices)
    key = _cache_key(binary, devices)
    with _CACHE_LOCK:
        if key in _MEMORY_CACHE:
            return frozenset(_MEMORY_CACHE[key])
    cached = _load_cache(key)
    if cached is not None:
        with _CACHE_LOCK:
            _MEMORY_CACHE[key] = list(cached)
        return frozenset(cached)
    # Hold the run lock for the probe: concurrent callers (a display poll racing
    # the launch) block here, then re-read the cache and skip the work.
    with _RUN_LOCK:
        with _CACHE_LOCK:
            if key in _MEMORY_CACHE:
                return frozenset(_MEMORY_CACHE[key])
        cached = _load_cache(key)
        if cached is not None:
            with _CACHE_LOCK:
                _MEMORY_CACHE[key] = list(cached)
            return frozenset(cached)
        passing = [idx for idx, _ in devices if _probe_card(binary, cli, model, idx)]
        _store_cache(key, passing)
        with _CACHE_LOCK:
            _MEMORY_CACHE[key] = list(passing)
    if not passing:
        logger.warning(
            "CUDA preflight: no visible card could run the pinned engine build "
            "(%s); leaving the device set unpinned", binary.parent.name)
        return None
    return frozenset(passing)


def usable_cuda_cards(engine: Engine | None) -> frozenset[int] | None:
    """Physical GPU indices the managed local-runtime engine can use.

    The user's explicit ``CUDA_VISIBLE_DEVICES`` wins when present (user control
    never runs the preflight and is never overridden). Otherwise the empirically
    verified subset from the preflight is returned. None means "all visible
    cards" — the previous behavior — used when the preflight does not apply or
    is inconclusive.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        return parse_visible_devices(raw)
    if engine is None:
        return None
    return _preflight_cards(engine.binary, engine.backend)


def pinned_server_env(binary: Path | None, base_env: Mapping[str, str]) -> dict[str, str]:
    """The managed server's child environment, pinned to the verified cards when
    the user has not already pinned them.

    Returns *base_env* untouched when the user set ``CUDA_VISIBLE_DEVICES``
    (their choice wins, even when it names a card the probe would have failed) or
    when the preflight does not yield a usable subset. Otherwise a copy with
    ``CUDA_VISIBLE_DEVICES`` set to the verified indices, so the server never
    sees a card that would abort it.
    """
    if "CUDA_VISIBLE_DEVICES" in base_env:
        return dict(base_env)
    usable = _preflight_cards(binary, None)
    if not usable:
        return dict(base_env)
    env = dict(base_env)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in sorted(usable))
    return env

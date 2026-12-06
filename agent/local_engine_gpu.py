"""Share one GPU between local engines: eject other engines' loaded models to make room.

``make_room`` runs when a chat is about to start on an engine's model and the GPU may be held by
another engine's loaded model (Ollama-style engines keep a model resident long after the chat that
loaded it). It ejects the others' loaded models least recently used first, stopping as soon as
enough memory is free. ``local_runtime.share_gpu: off`` turns it off.

Use order is tracked here in memory only: the resolver calls :func:`touch` whenever it hands an
engine's endpoint to a chat, so "used" means "a Hermes chat resolved it", not "the engine served it".
"""

from __future__ import annotations

import itertools
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from agent.local_engine import LocalEngine
from agent.local_engine_registry import engines, qualify
from hermes_cli.config import load_config_readonly

logger = logging.getLogger(__name__)

SHARE_EVICT = "evict"
SHARE_OFF = "off"
_MAX_TRACKED = 256

# Ejecting is slow and the freed-memory reading changes under it: two chats making room at once
# would each count the same models as theirs to eject.
_lock = threading.Lock()
# A counter, not a clock: two touches inside one clock tick (Windows ~16 ms) would tie and make the
# eviction order arbitrary.
_tick = itertools.count(1)
_last_used: "OrderedDict[str, int]" = OrderedDict()
_use_lock = threading.Lock()


@dataclass(frozen=True)
class _Loaded:
    engine: LocalEngine
    model_id: str
    qualified: str


def share_gpu_mode(config: dict[str, Any] | None = None) -> str:
    """``local_runtime.share_gpu`` as ``"evict"`` or ``"off"``; anything missing or invalid is ``"evict"``.

    YAML 1.1 reads an unquoted ``off`` as ``False``, which is what a user who typed ``share_gpu: off``
    gets, so ``False`` means off too."""
    cfg = load_config_readonly() if config is None else config
    section = cfg.get("local_runtime")
    value = section.get("share_gpu") if isinstance(section, dict) else None
    if value is False or (isinstance(value, str) and value.strip().lower() == SHARE_OFF):
        return SHARE_OFF
    return SHARE_EVICT


def touch(engine: str, model_id: str) -> None:
    """Record that ``model_id`` (the engine's own id) was just used, for least-recently-used eviction."""
    key = qualify(engine, model_id)
    with _use_lock:
        _last_used[key] = next(_tick)
        _last_used.move_to_end(key)
        while len(_last_used) > _MAX_TRACKED:
            _last_used.popitem(last=False)


def loaded_models(exclude: str) -> list[_Loaded]:
    """Models in state ``loaded`` on every engine except ``exclude``. One broken engine only hides itself."""
    out: list[_Loaded] = []
    for engine in engines():
        if engine.name == exclude:
            continue
        try:
            models = engine.list_models()
        except Exception:  # health: allow BLE001 -- one broken engine must not stop the others being ejected
            logger.debug("local engine %s list_models failed while making room", engine.name, exc_info=True)
            continue
        out.extend(_Loaded(engine, m.id, qualify(engine.name, m.id)) for m in models if m.state == "loaded")
    return out


def _free_vram_mib() -> int:
    # Lazy: hardware probing stays off the import path of every resolver user.
    from hermes_cli.local_runtime.hardware import probe_budget

    return probe_budget(planning=False).usable_vram_bytes // 2**20


def make_room(requester: str, need_mib: int, *, free_mib: Callable[[], int] | None = None) -> list[str]:
    """Eject other engines' loaded models (least recently used first) until ``need_mib`` is free or
    nothing is left to eject. Returns the qualified ids ejected. No-op when ``local_runtime.share_gpu``
    is ``off``. ``free_mib`` defaults to the live free VRAM."""
    if share_gpu_mode() == SHARE_OFF:
        return []
    with _lock:
        candidates = loaded_models(exclude=requester)
        if not candidates:
            return []
        with _use_lock:
            # A model never touched this session sorts before every touched one.
            candidates.sort(key=lambda c: _last_used.get(c.qualified, 0))
        free = free_mib or _free_vram_mib
        ejected: list[str] = []
        for c in candidates:
            if free() >= need_mib:
                break
            try:
                c.engine.eject(c.model_id)
            except Exception:  # health: allow BLE001 -- a refusing engine must not block the others
                logger.warning("local engine %s could not eject %s", c.engine.name, c.model_id, exc_info=True)
                continue
            ejected.append(c.qualified)
            logger.info("ejected %s to make room for %s", c.qualified, requester)
        return ejected

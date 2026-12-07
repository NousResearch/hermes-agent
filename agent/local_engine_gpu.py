"""Share one GPU between local engines: eject other engines' loaded models to make room.

``make_room`` runs when a chat is about to start on an engine's model and the GPU may be held by
another engine's loaded model (Ollama-style engines keep a model resident long after the chat that
loaded it). It ejects the others' loaded models least recently used first, stopping as soon as
enough memory is free. ``local_runtime.share_gpu: off`` turns it off.

Use order is tracked here in memory only: the resolver calls :func:`touch` whenever it hands an
engine's endpoint to a chat, so "used" means "a Hermes chat resolved it", not "the engine served it".
"""

from __future__ import annotations

import contextvars
import itertools
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from agent.local_engine import LocalEngine
from agent.local_engine_call import EJECT_TIMEOUT_S, QUICK_CALL_TIMEOUT_S, call_engine
from agent.local_engine_registry import engines, qualify
from agent.provider_registry import is_available_safe
from hermes_cli.config import load_config_readonly

logger = logging.getLogger(__name__)

SHARE_EVICT = "evict"
SHARE_OFF = "off"
_MAX_TRACKED = 256

# Ejecting is slow and the freed-memory reading changes under it: two chats making room at once
# would each count the same models as theirs to eject. The lock is taken with a timeout and never
# re-entered by the holding call, because it is held across plugin code (list_models, eject). The
# plugin code runs on agent.local_engine_call's worker threads, so "held" is a context variable,
# which travels to them, not a thread-local.
_lock = threading.Lock()
_LOCK_TIMEOUT_S = 60.0
_held: contextvars.ContextVar[bool] = contextvars.ContextVar("make_room_held", default=False)
# A counter, not a clock: two touches inside one clock tick (Windows ~16 ms) would tie and make the
# eviction order arbitrary.
_tick = itertools.count(1)
_last_used: OrderedDict[str, int] = OrderedDict()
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
    if not model_id:
        return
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
        if engine.name == exclude or not is_available_safe(
                engine, logger, "local engine %s.is_available() raised %s while making room"):
            continue
        try:
            models = call_engine(engine, "list_models", engine.list_models, QUICK_CALL_TIMEOUT_S)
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
    is ``off``. ``free_mib`` defaults to the live free VRAM.

    Calls are serialised under a module lock that is held while engines' ``list_models`` and ``eject``
    run, so an engine must not hold a lock of its own across a ``make_room`` call that its ``eject`` or
    ``list_models`` would also take (the two threads would wait on each other). The lock is bounded: a
    nested call (one an engine makes from its own ``list_models`` or ``eject``) returns ``[]`` at once, and a call that cannot get the lock within
    ``_LOCK_TIMEOUT_S`` logs a warning and returns ``[]``; the chat then starts without making room."""
    if share_gpu_mode() == SHARE_OFF:
        return []
    if _held.get():
        logger.debug("make_room(%s) called from inside make_room; not nesting", requester)
        return []
    if not _lock.acquire(timeout=_LOCK_TIMEOUT_S):
        logger.warning("make_room(%s) gave up waiting %.0f s for another make_room", requester, _LOCK_TIMEOUT_S)
        return []
    token = _held.set(True)
    try:
        return _evict_for(requester, need_mib, free_mib)
    finally:
        _held.reset(token)
        _lock.release()


def _evict_for(requester: str, need_mib: int, free_mib: Callable[[], int] | None) -> list[str]:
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
            call_engine(c.engine, f"eject {c.model_id}", lambda c=c: c.engine.eject(c.model_id), EJECT_TIMEOUT_S)
        except Exception:  # health: allow BLE001 -- a refusing engine must not block the others
            logger.warning("local engine %s could not eject %s", c.engine.name, c.model_id, exc_info=True)
            continue
        ejected.append(c.qualified)
        logger.info("ejected %s to make room for %s", c.qualified, requester)
    return ejected

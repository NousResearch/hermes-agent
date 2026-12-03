"""Which context-window resolutions ended on a static default, and what the known ones answered,
recorded by the resolver itself.

``get_model_context_length`` has many sources (config, endpoint metadata, /models, provider catalogs,
local probes, Bedrock's table and probe). Only the resolver knows whether its answer came from one of
them or from a default (the generic 256K, Bedrock's 128K), so the "fallback" label reads this record
instead of re-deriving the answer, and a reader with no agent (an idle session's status-bar meter)
reads the last known answer instead of resolving again. Keyed by profile home: a multiplexed gateway
resolves for several profiles in one process.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
from typing import Callable, Optional

from agent.model_metadata_http import is_offline

# Set while a recorded resolution runs; the default branches flip it via mark_context_defaulted().
_DEFAULTED: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("context_defaulted", default=None)
_RECORDS: dict[tuple[str, str, str], int] = {}  # (profile home, model, base_url) -> the defaulted window
_KNOWN: dict[tuple[str, str, str], int] = {}  # (profile home, model, base_url) -> the last window a source knew
# The calling context's last resolution: its defaulted window, or None when a source knew it. A compressor reads this
# right after its own lookup and keeps it, so a later lookup on the same route cannot relabel its window.
_LAST_DEFAULTED: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("last_context_defaulted", default=None)
_MAX_RECORDS = 512


def _key(model, base_url) -> tuple[str, str, str]:
    from hermes_constants import hermes_home_key
    return hermes_home_key(), str(model or "").strip(), str(base_url or "").strip().rstrip("/")


def mark_context_defaulted() -> None:
    """Called by a resolver branch that returns a static default instead of a known window."""
    flag = _DEFAULTED.get()
    if flag is not None:
        flag[0] = True


def records_context_defaults(resolve: Callable[..., int]) -> Callable[..., int]:
    """Wrap the resolver: remember a defaulted answer for its (model, base_url), forget it otherwise."""
    signature = inspect.signature(resolve)

    @functools.wraps(resolve)
    def wrapper(*args, **kwargs):
        outer, flag = _DEFAULTED.get(), [False]
        token = _DEFAULTED.set(flag)
        try:
            context_length = resolve(*args, **kwargs)
        finally:
            _DEFAULTED.reset(token)
        if flag[0] and outer is not None:
            outer[0] = True  # a nested lookup (a MoA preset's aggregator) defaulted the answer the outer call returns
        _LAST_DEFAULTED.set(context_length if flag[0] else None)
        if is_offline():  # an offline read reports to its caller only: it never relabels a route
            return context_length
        call = signature.bind_partial(*args, **kwargs).arguments
        key = _key(call.get("model"), call.get("base_url"))
        if flag[0]:
            if len(_RECORDS) >= _MAX_RECORDS:
                _RECORDS.clear()
            _RECORDS[key] = context_length
            _KNOWN.pop(key, None)
        else:
            _RECORDS.pop(key, None)
            # A caller's pin answers for its own route scoping, not for the model on this endpoint.
            if not call.get("config_context_length"):
                if len(_KNOWN) >= _MAX_RECORDS:
                    _KNOWN.clear()
                _KNOWN[key] = context_length
        return context_length
    return wrapper


def last_defaulted_context_length() -> Optional[int]:
    """The window this context's most recent resolution defaulted to, or None when a source knew it."""
    return _LAST_DEFAULTED.get()


def was_context_defaulted(context_length, model, base_url="") -> bool:
    """True when the last resolution of ``model`` on ``base_url`` in this profile defaulted to ``context_length``."""
    return _RECORDS.get(_key(model, base_url)) == context_length


def known_context_length(model, base_url="") -> Optional[int]:
    """The window the last unpinned resolution of ``model`` on ``base_url`` in this profile got from a source,
    or None when none ran in this process or it defaulted. Reads only the record: never resolves."""
    return _KNOWN.get(_key(model, base_url))

"""Which context-window resolutions ended on a static default, recorded by the resolver itself.

``get_model_context_length`` has many sources (config, endpoint metadata, /models, provider catalogs,
local probes, Bedrock's table and probe). Only the resolver knows whether its answer came from one of
them or from a default (the generic 256K, Bedrock's 128K), so the "fallback" label reads this record
instead of re-deriving the answer. Keyed by profile home: a multiplexed gateway resolves for several
profiles in one process.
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
# The calling context's last resolution: its defaulted window, or None when a source knew it. A compressor reads this
# right after its own lookup and keeps it, so a later lookup on the same route cannot relabel its window.
_LAST_DEFAULTED: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("last_context_defaulted", default=None)
# Set while a recorded resolution runs; flipped where the answer is a guess no source confirmed for the route (a custom
# endpoint's model matched by name in the built-in catalog): the turn still uses it, but nothing may save it as the
# endpoint's own window.
_UNCONFIRMED: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("context_unconfirmed", default=None)
# Whether the calling context's last resolution was such a guess.
_LAST_UNCONFIRMED: contextvars.ContextVar[bool] = contextvars.ContextVar("last_context_unconfirmed", default=False)
# (profile home, model, base_url) -> the window a source confirmed on the route's last resolution. Keyed by route, so a
# model switch, fallback or primary restore reads the route the compressor is on now, never the one it started on.
_CONFIRMED: dict[tuple[str, str, str], int] = {}
_MAX_RECORDS = 512


def _key(model, base_url) -> tuple[str, str, str]:
    from hermes_constants import hermes_home_key
    return hermes_home_key(), str(model or "").strip(), str(base_url or "").strip().rstrip("/")


def mark_context_defaulted() -> None:
    """Called by a resolver branch that returns a static default instead of a known window."""
    flag = _DEFAULTED.get()
    if flag is not None:
        flag[0] = True


def mark_context_unconfirmed(*, defaulted: bool = False) -> None:
    """Called by a resolver branch that returns a catalog guess the endpoint did not confirm; *defaulted* when
    the guess is no better than a static default."""
    flag = _UNCONFIRMED.get()
    if flag is not None:
        flag[0] = True
    if defaulted:
        mark_context_defaulted()


def records_context_defaults(resolve: Callable[..., int]) -> Callable[..., int]:
    """Wrap the resolver: remember a defaulted answer for its (model, base_url), forget it otherwise."""
    signature = inspect.signature(resolve)

    @functools.wraps(resolve)
    def wrapper(*args, **kwargs):
        outer, flag = _DEFAULTED.get(), [False]
        outer_guess, guess = _UNCONFIRMED.get(), [False]
        token, guess_token = _DEFAULTED.set(flag), _UNCONFIRMED.set(guess)
        try:
            context_length = resolve(*args, **kwargs)
        finally:
            _DEFAULTED.reset(token)
            _UNCONFIRMED.reset(guess_token)
        if flag[0] and outer is not None:
            outer[0] = True  # a nested lookup (a MoA preset's aggregator) defaulted the answer the outer call returns
        if guess[0] and outer_guess is not None:
            outer_guess[0] = True
        _LAST_DEFAULTED.set(context_length if flag[0] else None)
        _LAST_UNCONFIRMED.set(guess[0])
        if is_offline():  # an offline read reports to its caller only: it never relabels a route
            return context_length
        call = signature.bind_partial(*args, **kwargs).arguments
        key = _key(call.get("model"), call.get("base_url"))
        if flag[0]:
            if len(_RECORDS) >= _MAX_RECORDS:
                _RECORDS.clear()
            _RECORDS[key] = context_length
        else:
            _RECORDS.pop(key, None)
        pin = call.get("config_context_length")
        if isinstance(pin, int) and pin > 0:
            return context_length  # a config pin is this caller's own choice: it confirms nothing for the route
        if flag[0] or guess[0]:
            _CONFIRMED.pop(key, None)
        else:
            confirm_context_length(context_length, call.get("model"), call.get("base_url"))
        return context_length
    return wrapper


def confirm_context_length(context_length, model, base_url="") -> None:
    """Record *context_length* as the window a source (the resolver, or the provider's own response) reported for
    ``model`` on ``base_url`` in this profile."""
    if len(_CONFIRMED) >= _MAX_RECORDS:
        _CONFIRMED.clear()
    _CONFIRMED[_key(model, base_url)] = context_length


def last_defaulted_context_length() -> Optional[int]:
    """The window this context's most recent resolution defaulted to, or None when a source knew it."""
    return _LAST_DEFAULTED.get()


def last_context_unconfirmed() -> bool:
    """Whether this context's most recent resolution was a catalog value its provider did not confirm."""
    return _LAST_UNCONFIRMED.get()


def was_context_confirmed(context_length, model, base_url="") -> bool:
    """True when the last resolution of ``model`` on ``base_url`` in this profile came from a source (no default, no
    catalog guess) and returned ``context_length``."""
    return _CONFIRMED.get(_key(model, base_url)) == context_length


def was_context_defaulted(context_length, model, base_url="") -> bool:
    """True when the last resolution of ``model`` on ``base_url`` in this profile defaulted to ``context_length``."""
    return _RECORDS.get(_key(model, base_url)) == context_length


def known_context_length(model: str, base_url: str, provider: str, custom_providers: list | None) -> Optional[int]:
    """The window the provider's catalog states for exactly this model, or None where it is not known for certain:
    a default, a family match (an uncatalogued ``grok-*``), a guess, the user's own override, or a sign-in whose
    account decides (ChatGPT, Nous: that catalog is only in the process that fetched it). Call it offline."""
    from agent import model_metadata, models_dev
    if (provider in {"openai-codex", "nous"} or models_dev._default_override_context(provider) is not None
            or model_metadata._config_override_context_length(model, base_url, provider, custom_providers) is not None):
        return None
    window = model_metadata.get_model_context_length(
        model, base_url=base_url, provider=provider, custom_providers=custom_providers)
    if last_defaulted_context_length() is not None or last_context_unconfirmed():
        return None
    stated = (models_dev.lookup_models_dev_context(provider, model)
              or model_metadata.DEFAULT_CONTEXT_LENGTHS.get(model.lower()))
    return window if window == stated else None

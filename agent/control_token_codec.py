"""Reversible control-token codec for display egress (core seam).

A local harness (LM Studio + a Qwen Jinja chat template) is corrupted when a
literal chat-template control token (``im_start`` / ``im_end`` / ``think`` …)
appears in visible text: the harness re-parses it as a real turn boundary and
truncates or injects fake turns. Hermes must never let a raw control token
reach a display surface.

This module is the *core* seam that the streaming and final-response display
paths call. It is deliberately dependency-light (stdlib only) so it can be
imported from ``agent.stream_delivery`` / ``agent.turn_finalizer`` without
pulling in the plugin system.

Two modes, selected by :func:`load_registry_source`:

* **Plugin-backed** — when the ``control-token-codec`` plugin is installed, its
  ``codec.py`` is the single source of truth for the token registry and the
  encode/decode/describe functions are re-exported from it.
* **Built-in fallback** — otherwise an equivalent registry is compiled here so
  the protection still works with the plugin absent (defence in depth).

The codec is REVERSIBLE and PER-TOKEN: ``encode`` swaps each raw control token
for a unique inert sentinel character (Unicode Private Use Area, never a
tokenizer special token, never present in ordinary prose), and ``decode`` is the
exact inverse (``decode(encode(x)) == x``). This is not a sanitizer: the token's
identity is preserved and can be restored on the tool / user / file-facing side.

Everything here fails OPEN: if the codec cannot be loaded or a call raises, the
input is returned unchanged so a codec bug can never corrupt a reply.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "TokenKind",
    "codec_enabled",
    "contains_control_token",
    "decode",
    "describe",
    "encode",
    "load_registry_source",
    "registry",
    "scan",
]


class TokenKind:
    """Structural classification of a control token."""

    IM_START = "im_start"
    IM_END = "im_end"
    THINK = "think"
    AUDIO = "audio"
    VISION = "vision"
    OTHER = "other"


# ---------------------------------------------------------------------------
# Built-in fallback registry (mirrors the plugin's codec.py).
#
# Token literals are built as ``f"<|{name}|>"`` — ``<|`` is U+003C U+007C and
# ``|>`` is U+007C U+003E, all ASCII — so they match the Qwen Jinja templates in
# ``H:\HermesWorkspace\thinking-prompts\templates\*.jinja`` byte-for-byte with
# no hand-transcription risk.
# ---------------------------------------------------------------------------

_BUILTIN_TOKEN_SPECS: dict[str, tuple[str, str]] = {
    # turn-boundary control tokens (the ones that break the harness)
    "im_start": (TokenKind.IM_START, "IM-open token"),
    "im_end": (TokenKind.IM_END, "IM-close token"),
    # reasoning / think markers
    "think_on": (TokenKind.THINK, "think-on marker"),
    "think_off": (TokenKind.THINK, "think-off marker"),
    "think_none": (TokenKind.THINK, "think-none marker"),
    "think_minimal": (TokenKind.THINK, "think-minimal marker"),
    "think_low": (TokenKind.THINK, "think-low marker"),
    "think_medium": (TokenKind.THINK, "think-medium marker"),
    "think_high": (TokenKind.THINK, "think-high marker"),
    "think_xhigh": (TokenKind.THINK, "think-xhigh marker"),
    "think_extra_high": (TokenKind.THINK, "think-extra-high marker"),
    "think_extreme": (TokenKind.THINK, "think-extreme marker"),
    "think_max": (TokenKind.THINK, "think-max marker"),
    "think_ultra": (TokenKind.THINK, "think-ultra marker"),
    "think_ultracode": (TokenKind.THINK, "think-ultracode marker"),
    # audio channel markers
    "audio_start": (TokenKind.AUDIO, "audio-start token"),
    "audio_end": (TokenKind.AUDIO, "audio-end token"),
    "audio_pad": (TokenKind.AUDIO, "audio-pad token"),
    # vision / grounding channel markers
    "vision_start": (TokenKind.VISION, "vision-start token"),
    "vision_end": (TokenKind.VISION, "vision-end token"),
    "image_pad": (TokenKind.VISION, "image-pad token"),
    "video_pad": (TokenKind.VISION, "video-pad token"),
}

_SENTINEL_BASE = 0xE000  # Unicode Private Use Area, Plane 0 — inert to tokenizers.


def _build_registry(specs: dict[str, tuple[str, str]]):
    """Compile ``(token_literal -> sentinel)``, ``(sentinel -> token)``, and the
    match regexes from a ``{name: (kind, label)}`` spec table. Returns the same
    shape the plugin codec exposes."""
    registry: dict[str, tuple[str, str]] = {
        f"<|{name}|>": (kind, label) for name, (kind, label) in specs.items()
    }
    token_to_sentinel: dict[str, str] = {}
    sentinel_to_token: dict[str, str] = {}
    for i, tok in enumerate(sorted(registry)):
        sent = chr(_SENTINEL_BASE + i)
        token_to_sentinel[tok] = sent
        sentinel_to_token[sent] = tok
    alt = "|".join(re.escape(t) for t in sorted(registry, key=len, reverse=True))
    token_re = re.compile(alt) if alt else None
    sent_class = "[" + "".join(re.escape(c) for c in sentinel_to_token) + "]"
    sentinel_re = re.compile(sent_class) if sentinel_to_token else None
    return registry, token_to_sentinel, sentinel_to_token, token_re, sentinel_re


def _builtin_encode(text: str) -> str:
    _registry, token_to_sentinel, _s2t, token_re, _sentinel_re = _BUILTIN
    if not isinstance(text, str) or not text or token_re is None:
        return text
    return token_re.sub(lambda m: token_to_sentinel[m.group(0)], text)


def _builtin_decode(text: str) -> str:
    _registry, _t2s, sentinel_to_token, _token_re, sentinel_re = _BUILTIN
    if not isinstance(text, str) or not text or sentinel_re is None:
        return text
    return sentinel_re.sub(lambda m: sentinel_to_token[m.group(0)], text)


def _builtin_describe(text: str) -> str:
    registry, _t2s, sentinel_to_token, token_re, sentinel_re = _BUILTIN
    if not isinstance(text, str) or not text:
        return text

    def _label_token(m):
        return "<" + registry[m.group(0)][1] + ">"

    def _label_sentinel(m):
        tok = sentinel_to_token.get(m.group(0))
        return "<" + registry[tok][1] + ">" if tok else m.group(0)

    out = token_re.sub(_label_token, text) if token_re is not None else text
    out = sentinel_re.sub(_label_sentinel, out) if sentinel_re is not None else out
    return out


def _builtin_contains(text: str) -> bool:
    _registry, _t2s, _s2t, token_re, sentinel_re = _BUILTIN
    if not isinstance(text, str) or not text:
        return False
    if token_re is not None and token_re.search(text):
        return True
    if sentinel_re is not None and sentinel_re.search(text):
        return True
    return False


def _builtin_scan(text: str) -> list[tuple[str, str, str]]:
    registry, _t2s, _s2t, token_re, _sentinel_re = _BUILTIN
    if not isinstance(text, str) or not text or token_re is None:
        return []
    return [(m.group(0), registry[m.group(0)][0], registry[m.group(0)][1])
            for m in token_re.finditer(text)]


def _builtin_registry() -> dict[str, tuple[str, str]]:
    return dict(_BUILTIN[0])


_BUILTIN = _build_registry(_BUILTIN_TOKEN_SPECS)

# Active implementations: start as the built-in fallback, swapped to the plugin's
# functions once :func:`load_registry_source` succeeds.
_encode: Callable[[str], str] = _builtin_encode
_decode: Callable[[str], str] = _builtin_decode
_describe: Callable[[str], str] = _builtin_describe
_contains: Callable[[str], bool] = _builtin_contains
_scan: Callable[[str], list[tuple[str, str, str]]] = _builtin_scan
_registry_fn: Callable[[], dict[str, tuple[str, str]]] = _builtin_registry
_source = "builtin"


# ---------------------------------------------------------------------------
# Public API (delegates to whichever implementation is active).
# ---------------------------------------------------------------------------

def encode(text: str) -> str:
    """Replace every raw control token in *text* with its inert sentinel."""
    try:
        return _encode(text)
    except Exception:  # fail open: never corrupt a reply on a codec bug
        logger.debug("control-token codec encode failed; passing text through", exc_info=True)
        return text


def decode(text: str) -> str:
    """Restore every sentinel in *text* to its raw control token (inverse of encode)."""
    try:
        return _decode(text)
    except Exception:
        logger.debug("control-token codec decode failed; passing text through", exc_info=True)
        return text


def describe(text: str) -> str:
    """Render a human-readable structural description of control tokens."""
    try:
        return _describe(text)
    except Exception:
        return text


def contains_control_token(text: str) -> bool:
    """True when *text* holds at least one raw control token or sentinel."""
    try:
        return _contains(text)
    except Exception:
        return False


def scan(text: str) -> list[tuple[str, str, str]]:
    """``(literal, kind, label)`` for each raw control token in *text*, in order."""
    try:
        return _scan(text)
    except Exception:
        return []


def registry() -> dict[str, tuple[str, str]]:
    """``{token_literal: (kind, label)}`` for the active implementation."""
    try:
        return _registry_fn()
    except Exception:
        return _builtin_registry()


def codec_source() -> str:
    """Which registry is active: ``"plugin"`` or ``"builtin"``."""
    return _source


# ---------------------------------------------------------------------------
# Config gate + plugin-backed registry loading.
# ---------------------------------------------------------------------------

def _env_flag(name: str, default: bool) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def codec_enabled() -> bool:
    """True when the control-token codec should protect display egress.

    Reads ``plugins.control_token_codec.enabled`` (default True) from the live
    config, with a ``HERMES_CONTROL_TOKEN_CODEC`` env override. Read-only scalar
    lookup; callers on a hot path should cache the result.
    """
    if not _env_flag("HERMES_CONTROL_TOKEN_CODEC", True):
        return False
    try:
        from hermes_cli import config as config_mod

        config = config_mod.load_config_readonly()
        return bool(config_mod.cfg_get(config, "plugins", "control_token_codec", "enabled", default=True))
    except Exception:
        logger.debug("failed to read plugins.control_token_codec.enabled; defaulting to enabled", exc_info=True)
        return True


def _plugin_codec_path() -> Optional[Path]:
    """Locate the ``control-token-codec`` plugin's ``codec.py``."""
    try:
        from hermes_cli.plugins import get_bundled_plugins_dir

        candidate = get_bundled_plugins_dir() / "control-token-codec" / "codec.py"
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    # User/plugins dir fallback (~/.hermes/plugins or the external plugins root).
    for root_name in ("plugins",):
        try:
            from hermes_cli import config as config_mod

            home = Path(config_mod.get_hermes_home())
            candidate = home / root_name / "control-token-codec" / "codec.py"
            if candidate.is_file():
                return candidate
        except Exception:
            continue
    return None


def load_registry_source() -> str:
    """Load the plugin's codec as the source of truth when available.

    Returns ``"plugin"`` when the plugin registry is now active, else
    ``"builtin"``. Safe to call repeatedly; the first successful load wins.
    """
    global _encode, _decode, _describe, _contains, _scan, _registry_fn, _source
    if _source == "plugin":
        return _source
    path = _plugin_codec_path()
    if path is None:
        return _source
    try:
        spec = importlib.util.spec_from_file_location("_hermes_control_token_codec_plugin", path)
        if spec is None or spec.loader is None:
            return _source
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _encode = module.encode
        _decode = module.decode
        _describe = module.describe
        _contains = module.contains_control_token
        _scan = module.scan
        _registry_fn = module.registry
        _source = "plugin"
        logger.info("control-token codec: using plugin registry from %s", path)
    except Exception:
        logger.warning("control-token codec: failed to load plugin registry; using builtin", exc_info=True)
    return _source
"""Which local engine a config needs: TinyASR, or Whisper by choice or for a language TinyASR lacks.

Standard library only: PM reads it while it decides whether an update still needs Whisper's packages.
"""

from __future__ import annotations

from typing import Any, Optional

from speech.transcription.tinyasr_models import PACK_OF

# The config version whose migration moved homes on the old default (Whisper "base") to TinyASR.
TINYASR_SINCE_CONFIG = 67

_ALIASES = {"nb": "no-Bokmål", "nn": "no-Nynorsk", "no": "no-Bokmål", "ku": "ku-Kurmanji", "ckb": "ku-Sorani",
            "uz": "uz-Latn", "fil": "tl", "iw": "he", "in": "id"}
_TRADITIONAL = ("hant", "tw", "hk", "mo")
_EXACT = {code.replace("_", "-").casefold(): code for code in PACK_OF}


def language_code(value: object) -> Optional[str]:
    """TinyASR's code for a language as a user or an OS writes it (``pt-BR``, ``zh_TW``), or None when it has none."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    parts = raw.split(".")[0].replace("_", "-").casefold().split("-")
    if parts[0] == "zh" or raw in ("繁體中文", "简体中文", "繁体中文", "簡體中文"):
        return "zh-Hant" if raw.startswith("繁") or any(p in _TRADITIONAL for p in parts) else "zh-Hans"
    if exact := _EXACT.get("-".join(parts)):  # a script or dialect the user named: uz-Cyrl, no-Nynorsk
        return exact
    base = _ALIASES.get(parts[0], parts[0])
    if base == "sr" and "latn" in parts:
        return "sr_latn"
    return base if base in PACK_OF else None


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def pinned_language(stt_config: dict[str, Any], env_language: str = "") -> Optional[str]:
    """The language the user set, as written, or None when TinyASR should detect it.

    ``stt.language: en`` is the shipped default (and seeded into config.yaml by the installers), there
    because Whisper guesses short clips badly; it says nothing about what the user speaks."""
    local = stt_config.get("local")
    if own := _text(local.get("language") if isinstance(local, dict) else None):
        return None if own.casefold() == "auto" else own
    shared = _text(stt_config.get("language")) or env_language.strip()
    return None if shared.casefold() in ("", "en", "auto") else shared


def needs_whisper(config: dict[str, Any]) -> bool:
    """Does this home's raw config.yaml run Whisper on this machine: a chosen size, or an uncovered language?"""
    stt = config.get("stt")
    if not isinstance(stt, dict) or _text(stt.get("provider")).casefold() not in ("", "local"):
        return False
    local = stt.get("local")
    model = _text(local.get("model") if isinstance(local, dict) else None)
    version = config.get("_config_version")
    chosen = {"", "tinyasr"} | ({"base"} if not isinstance(version, int) or version < TINYASR_SINCE_CONFIG else set())
    pinned = pinned_language(stt)
    return model not in chosen or (pinned is not None and language_code(pinned) is None)

"""Which local engine a config needs (TinyASR, or Whisper by choice or for a language TinyASR lacks), and the one
form a spoken language is reported in.

Standard library only: PM reads it while it decides whether an update still needs Whisper's packages.
"""

from __future__ import annotations

from collections.abc import Iterable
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


# Three-letter codes (ElevenLabs answers with these) and retired or narrower two-letter ones -> ISO 639-1.
_ISO_639_1 = {pair[:-3]: pair[-2:] for pair in (
    "afr:af amh:am ara:ar arb:ar asm:as aze:az azj:az bel:be ben:bn bos:bs bul:bg cat:ca ces:cs cmn:zh cym:cy dan:da "
    "deu:de ell:el eng:en est:et ekk:et fas:fa pes:fa fil:tl tgl:tl fin:fi fra:fr ful:ff gle:ga glg:gl guj:gu hau:ha "
    "heb:he hin:hi hrv:hr hun:hu hye:hy ibo:ig ind:id isl:is ita:it jav:jv jpn:ja kan:kn kat:ka kaz:kk khm:km kir:ky "
    "kor:ko kur:ku kmr:ku ckb:ku lao:lo lav:lv lvs:lv lin:ln lit:lt ltz:lb lug:lg mal:ml mar:mr mkd:mk mlt:mt mon:mn "
    "khk:mn mri:mi msa:ms zsm:ms mya:my nep:ne npi:ne nld:nl nor:no nob:no nno:no nb:no nn:no nya:ny oci:oc ori:or "
    "ory:or pan:pa pol:pl por:pt pus:ps ron:ro rus:ru sin:si slk:sk slv:sl sna:sn snd:sd som:so spa:es sqi:sq srp:sr "
    "swa:sw swh:sw swe:sv tam:ta tat:tt tel:te tgk:tg tha:th tuk:tk tur:tr ukr:uk urd:ur uzb:uz uzn:uz vie:vi wol:wo "
    "xho:xh yor:yo zho:zh zul:zu iw:he in:id jw:jv").split()}
_NO_LANGUAGE = frozenset({"mis", "mul", "und", "zxx"})  # ISO 639's "uncoded", "several", "undetermined", "not speech"


def iso_language(value: object) -> Optional[str]:
    """The spoken language in the form plugins get it: ISO 639-1 (``en``), or 639-3 where there is none (``yue``).

    Region, script and dialect are dropped (``pt-BR``, ``zh-Hans``, ``no-Bokmål``): providers disagree on them.
    None for anything that is not a language code."""
    base = _text(value).replace("_", "-").casefold().split("-")[0]
    base = _ISO_639_1.get(base, base)
    is_code = base.isascii() and base.isalpha() and len(base) in (2, 3) and base not in _NO_LANGUAGE
    return base if is_code else None


def agreed_language(heard: Iterable[object]) -> Optional[str]:
    """The one language every part of a recording was heard in, or None when they differ or one is unknown."""
    found = {iso_language(value) for value in heard}
    return found.pop() if len(found) == 1 else None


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

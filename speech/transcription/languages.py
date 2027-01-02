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
# Set on an older config: the keys whose old default the user chose since then (config_migrations.CHOSEN_KEY).
CHOSEN_KEY = "_chosen_before_migration"

_ALIASES = {"nb": "no-Bokmål", "nn": "no-Nynorsk", "no": "no-Bokmål", "ku": "ku-Kurmanji", "ckb": "ku-Sorani",
            "uz": "uz-Latn", "fil": "tl", "iw": "he", "in": "id"}
_TRADITIONAL = ("hant", "tw", "hk", "mo")
_EXACT = {code.replace("_", "-").casefold(): code for code in PACK_OF}
_MAX_CODE_PARTS = 1 + max(code.count("-") for code in _EXACT)


def language_code(value: object) -> Optional[str]:
    """TinyASR's code for a language as a user or an OS writes it (``pt-BR``, ``zh_TW``), or None when it has none."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    parts = raw.split(".")[0].replace("_", "-").casefold().split("-")
    # Prefer the longest named script or dialect before inferring one from the region (zh-Hans-HK) or base (uz-Cyrl-UZ).
    for size in range(min(len(parts), _MAX_CODE_PARTS), 1, -1):
        if exact := _EXACT.get("-".join(parts[:size])):
            return exact
    if parts[0] == "zh" or raw in ("繁體中文", "简体中文", "繁体中文", "簡體中文"):
        return "zh-Hant" if raw.startswith("繁") or any(p in _TRADITIONAL for p in parts) else "zh-Hans"
    base = _ALIASES.get(parts[0], parts[0])
    if base == "sr" and "latn" in parts:
        return "sr_latn"
    return base if base in PACK_OF else None


# Three-letter codes (ElevenLabs answers with these) and retired or narrower two-letter ones -> ISO 639-1.
_ISO_639_1 = {pair[:-3]: pair[-2:] for pair in (
    "aar:aa abk:ab afr:af aka:ak alb:sq amh:am ara:ar arb:ar arg:an arm:hy asm:as ava:av ave:ae aym:ay aze:az "
    "azj:az bak:ba bam:bm baq:eu bel:be ben:bn bis:bi bod:bo bos:bs bre:br bul:bg bur:my cat:ca ces:cs cha:ch "
    "che:ce chi:zh chu:cu chv:cv ckb:ku cmn:zh cor:kw cos:co cre:cr cym:cy cze:cs dan:da deu:de div:dv dut:nl "
    "dzo:dz ekk:et ell:el eng:en epo:eo est:et eus:eu ewe:ee fao:fo fas:fa fij:fj fil:tl fin:fi fra:fr fre:fr "
    "fry:fy ful:ff geo:ka ger:de gla:gd gle:ga glg:gl glv:gv gre:el grn:gn guj:gu hat:ht hau:ha hbs:sh heb:he "
    "her:hz hin:hi hmo:ho hrv:hr hun:hu hye:hy ibo:ig ice:is ido:io iii:ii iku:iu ile:ie in:id ina:ia ind:id "
    "ipk:ik isl:is ita:it iw:he jav:jv jpn:ja jw:jv kal:kl kan:kn kas:ks kat:ka kau:kr kaz:kk khk:mn khm:km "
    "kik:ki kin:rw kir:ky kmr:ku kom:kv kon:kg kor:ko kua:kj kur:ku lao:lo lat:la lav:lv lim:li lin:ln lit:lt "
    "ltz:lb lub:lu lug:lg lvs:lv mac:mk mah:mh mal:ml mao:mi mar:mr may:ms mkd:mk mlg:mg mlt:mt mon:mn mri:mi "
    "msa:ms mya:my nau:na nav:nv nb:no nbl:nr nde:nd ndo:ng nep:ne nld:nl nn:no nno:no nob:no nor:no npi:ne "
    "nya:ny oci:oc oji:oj ori:or orm:om ory:or oss:os pan:pa per:fa pes:fa pli:pi pol:pl por:pt pus:ps que:qu "
    "roh:rm ron:ro rum:ro run:rn rus:ru sag:sg san:sa sin:si slk:sk slo:sk slv:sl sme:se smo:sm sna:sn snd:sd "
    "som:so sot:st spa:es sqi:sq srd:sc srp:sr ssw:ss sun:su swa:sw swe:sv swh:sw tah:ty tam:ta tat:tt tel:te "
    "tgk:tg tgl:tl tha:th tib:bo tir:ti ton:to tsn:tn tso:ts tuk:tk tur:tr twi:tw uig:ug ukr:uk urd:ur uzb:uz "
    "uzn:uz ven:ve vie:vi vol:vo wel:cy wln:wa wol:wo xho:xh yid:yi yor:yo zha:za zho:zh zsm:ms zul:zu").split()}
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


def language_codes(hint: object) -> list[str]:
    """The languages a setting names, as written: ``"en, ko"`` is two, for someone who speaks both."""
    return list(dict.fromkeys(code for part in _text(hint).split(",") if (code := part.strip())))


def single_language(hint: object) -> Optional[str]:
    """The one language to force, for an engine that takes one. None, so it detects, when none or several are named."""
    codes = language_codes(hint)
    return codes[0] if len(codes) == 1 else None


def pinned_language(stt_config: dict[str, Any], env_language: str = "") -> Optional[str]:
    """The language the user set, as written (several with commas), or None when TinyASR should detect any.

    ``stt.language: en`` is the shipped default (and seeded into config.yaml by the installers), there
    because Whisper guesses short clips badly; it says nothing about what the user speaks."""
    local = stt_config.get("local")
    if own := _text(local.get("language") if isinstance(local, dict) else None):
        return None if own.casefold() == "auto" else own
    shared = _text(stt_config.get("language")) or env_language.strip()
    return None if shared.casefold() in ("", "en", "auto") else shared


def chosen_before_migration(config: dict[str, Any], key: str) -> bool:
    """Did the user pick *key*'s old default on this config before the migration that unsets it?"""
    chosen = config.get(CHOSEN_KEY)
    return isinstance(chosen, list) and key in chosen


def needs_whisper(config: dict[str, Any]) -> bool:
    """Does this home's raw config.yaml run Whisper on this machine: a chosen size, or an uncovered language?"""
    stt = config.get("stt")
    if not isinstance(stt, dict) or _text(stt.get("provider")).casefold() not in ("", "local"):
        return False
    local = stt.get("local")
    model = _text(local.get("model") if isinstance(local, dict) else None)
    version = config.get("_config_version")
    seeded = ((not isinstance(version, int) or version < TINYASR_SINCE_CONFIG)
              and not chosen_before_migration(config, "stt.local.model"))
    chosen = {"", "tinyasr"} | ({"base"} if seeded else set())
    return model not in chosen or not all(map(language_code, language_codes(pinned_language(stt))))

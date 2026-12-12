"""Token-free (regex) detection of user *reactions* to the agent.

The only kind today is ``vibe`` — affection/gratitude aimed at the agent (``ily``, ``<3``,
``good bot``, a heart emoji, ``obrigado``, ``ありがとう``), NOT general positive sentiment
("this is great" does not fire). Single source of truth for the CLI pet, TUI heart and
desktop hearts via ``AIAgent.reaction_callback``; :func:`detect_reaction` returns a *kind*
string so new kinds can be added without touching callers.

The lexicon is per language on purpose: the feature is a small delight, and a user who
thanks the agent in their own language should get it. Each entry lists words a person
writes TO the agent — gratitude and affection — never general praise.
"""

from __future__ import annotations

import re

#: The affection/gratitude reaction — the only kind today.
VIBE = "vibe"

#: Gratitude/affection terms per language. Terms are alternation fragments, not whole
#: patterns: the compiler wraps each one in Unicode word boundaries (``\b``) so "merci"
#: does not fire inside "remercier" and "thanks" does not fire inside "thanksgiving".
#: Keep both the accented and the unaccented spelling when people type both: a chat
#: message is not a dictionary entry, and "obrigado"/"obrigadu"/"dziękuję"/"dziekuje"
#: are all real.
_AFFECTION_TERMS: dict[str, tuple[str, ...]] = {
    "en": (
        r"good\s*bot",
        r"i\s*(?:love|luv)\s*(?:you|u|ya)",
        r"(?:love|luv)\s*(?:you|u|ya)",
        r"ily(?:sm)?",
        r"thank\s*(?:you|u)",
        r"(?:thanks|thx|tysm|ty)",
    ),
    "pt": (r"o?brigad(?:[oa]|ão)", r"valeu", r"vlw", r"te\s+amo", r"amo\s+(?:você|voce|vc)"),
    "es": (r"gracias", r"mil\s+gracias", r"te\s+quiero", r"te\s+amo", r"grax"),
    "fr": (r"merci", r"mille\s+mercis", r"je\s+t'?aime", r"bisous"),
    "it": (r"grazie", r"ti\s+amo", r"ti\s+voglio\s+bene"),
    "de": (r"danke", r"vielen\s+dank", r"ich\s+liebe\s+dich", r"lieb(?:e|en)?\s+dank"),
    "nl": (r"bedankt", r"dank\s*(?:je|jewel|u)", r"ik\s+hou\s+van\s+je"),
    "sv": (r"tack", r"tusen\s+tack", r"jag\s+älskar\s+dig"),
    "da": (r"tak", r"tusind\s+tak", r"jeg\s+elsker\s+dig"),
    "nb": (r"takk", r"tusen\s+takk", r"jeg\s+elsker\s+deg"),
    "fi": (r"kiitos", r"kiitos\s+paljon", r"rakastan\s+sinua"),
    "pl": (r"dzi(?:ę|e)kuj(?:ę|e)?", r"dzi(?:ę|e)ki", r"kocham\s+ci(?:ę|e)"),
    "cs": (r"d(?:ě|e)kuji", r"d(?:í|i)ky", r"miluji\s+t(?:ě|e)"),
    "sk": (r"[ďd]akujem", r"v[ďd]aka"),
    "hu": (r"k(?:ö|o)sz(?:ö|o)n(?:ö|o)m", r"k(?:ö|o)sz(?:ö|o)nj(?:ü|u)k", r"k(?:ö|o)sz(?:i|í)"),
    "ro": (r"mul[țţt]umesc", r"mersi", r"recuno[șs]tin(?:ț|t)(?:ă|a)"),
    "el": (r"ε(?:υ|y)χαριστ(?:ώ|ω)", r"ef(?:ch|h)aristo", r"να\s+σαι\s+καλά"),
    "ru": (r"спасибо", r"благодарю", r"spasibo", r"люблю\s+тебя"),
    "uk": (r"дякую", r"спасибі", r"люблю\s+тебе"),
    "tr": (r"te(?:ş|s)ekk(?:ü|u)r(?:ler)?", r"te(?:ş|s)ekk(?:ü|u)r\s+ederim", r"sa(?:ğ|g)ol(?:un)?"),
    "ar": (r"شكرا", r"شكراً", r"متشكر", r"أحبك", r"بحبك"),
    "he": (r"תודה", r"אני\s+אוהב\s+אותך", r"אוהב\s+אותך"),
    "fa": (r"ممنون", r"مرسی", r"سپاس(?:گزارم)?", r"دوستت\s+دارم"),
    "hi": (r"धन्यवाद", r"शुक्रिया", r"थैंक्स", r"प्यार"),
    "bn": (r"ধন্যবাদ", r"শুকরিয়া", r"ভালোবাসি"),
    "ur": (r"شکریہ", r"شکر\s+گزار", r"محبت"),
    "id": (r"terima\s+kasih", r"makasih", r"trims", r"aku\s+cinta\s+kamu"),
    "ms": (r"terima\s+kasih", r"makasih"),
    "vi": (r"c(?:ả|a|á)m\s+(?:ơ|o|ó)n", r"yêu\s+(?:bạn|em|anh)"),
    "th": (r"ขอบคุณ", r"ขอบใจ", r"รักนะ"),
    "ja": (r"ありがとう", r"ありがと", r"どうも", r"大好き", r"好きだよ"),
    "ko": (r"감사합니다", r"감사해요", r"고마워(?:요)?", r"사랑해(?:요)?"),
    "zh": (r"谢谢", r"謝謝", r"多谢", r"多謝", r"感[谢謝]", r"爱你", r"愛你"),
}

#: Scripts that do not delimit words with spaces (CJK, Thai) and scripts whose
#: combining marks make ``\b`` fail at the end of a word (Devanagari, Bengali,
#: Arabic, Hebrew, Persian): their terms are tested as plain substrings.
_NO_WORD_BOUNDARY = frozenset({"ja", "zh", "th", "hi", "bn", "ur", "ar", "he", "fa"})

#: Hearts + affection faces (❤ ♥ 🥰 😍 😘 💕 💖 💗 💞 💛 💜 💚 💙 💓 💘 💝 🩷).
_HEARTS = (
    r"[\u2764\u2665"
    r"\U0001F970\U0001F60D\U0001F618"
    r"\U0001F495\U0001F496\U0001F497\U0001F49E"
    r"\U0001F49B\U0001F49C\U0001F49A\U0001F499"
    r"\U0001F493\U0001F498\U0001F49D\U0001FA77]"
)


def _compile_vibe_pattern() -> re.Pattern[str]:
    parts = [
        rf"\b(?:{term})\b"
        for language, terms in _AFFECTION_TERMS.items()
        if language not in _NO_WORD_BOUNDARY
        for term in terms
    ]
    parts.extend(
        term
        for language, terms in _AFFECTION_TERMS.items()
        if language in _NO_WORD_BOUNDARY
        for term in terms
    )
    parts.extend((r"<3+", _HEARTS))  # <3, <33 … but not </3
    return re.compile("|".join(parts), re.IGNORECASE)


_VIBE_RE = _compile_vibe_pattern()


def detect_reaction(text: str | None) -> str | None:
    """Return the reaction kind for *text* (currently :data:`VIBE`), or ``None``."""
    return VIBE if text and _VIBE_RE.search(text) else None

"""Pure-text helpers for voice mode: Whisper hallucination filter, voice-chat
stop phrases, and the TTS self-echo guard. No audio dependencies."""

import difflib
import re
import unicodedata
from contextlib import suppress
from typing import Optional


def _voice_config() -> dict:
    """``voice`` section of config.yaml, or ``{}`` when missing, malformed, or the
    config system can't be imported (broken config mid-install)."""
    with suppress(Exception):
        from hermes_cli.config import load_config
        voice_cfg = load_config().get("voice", {})
        return voice_cfg if isinstance(voice_cfg, dict) else {}
    return {}


# Whisper commonly hallucinates these phrases on silent/near-silent audio
# (matched with trailing '.'/'!' stripped, so the bare form suffices).
WHISPER_HALLUCINATIONS = {
    "thank you", "thanks for watching", "subscribe to my channel", "like and subscribe",
    "please subscribe", "thank you for watching", "bye", "you", "the end",
    # Non-English hallucinations (common on silence)
    "продолжение следует", "sous-titres", "sous-titres réalisés par la communauté d'amara.org",
    "sottotitoli creati dalla comunità amara.org", "untertitel von stephanie geiges",
    "amara.org", "www.mooji.org", "ご視聴ありがとうございました",
    # Korean hallucinations on silence
    "안녕하세요", "감사합니다", "다음 영상에서 만나요", "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다", "구독과 좋아요", "구독과 좋아요 부탁드립니다",
    "mbc 뉴스", "mbc 뉴스 이덕영입니다", "mbc 뉴스 김성현입니다", "kbs 뉴스", "sbs 뉴스",
    "이 시각 세계였습니다", "말씀 좀 더 매일 작성합니다",
}

# Nothing but fillers ("Thank you. Thank you.", but one "Okay." is an answer), the sign-off chats received for silence ("All right,
# thank you so much. Bye. Bye."), or nothing but a sound caption ("**BEEP**", "[music]",
# "==== Transcribed by ... ===="): marks nobody can say. "All right, thank you." and "Thank you very
# much." are answers.
# Shipped to the Desktop as a JS regex (speech/voice/client_config.py): keep the syntax common. A run
# of marks is taken whole (the lookaheads), so a text has one reading and a mismatch is found in one pass.
_HALLUCINATION_REPEAT_RE = re.compile(
    r'^(?!ok(?:ay)?[.,!\s]*$)(?:thank you|thanks|bye|you|ok|okay|beep|the end|[.,!\s])+$'
    r'|^(?:all ?right[\s.,!]+)?thank you so much(?:[\s.,!]+bye)+[\s.,!]*$'
    r'|^(?:\*{1,3}(?!\*)[^*]+\*{1,3}(?!\*)|\[[^\[\]]+\]|\([^()]+\)|={2,}(?!=)[^=]+={2,}(?!=)|\u266a[^\u266a]*|\s)+$',
    flags=re.IGNORECASE)
# What may trail a known phrase without making it a different one (an emoji: "Thanks for watching 👍").
_TRAILING_MARKS_RE = re.compile("[.!\\s\u2600-\u27bf\ufe0f\U0001f300-\U0001faff]+$")


def is_whisper_hallucination(transcript: str, model: Optional[str] = None) -> bool:
    """Check if a transcript is empty or a known Whisper hallucination on silence. *model*: the result's
    ``model``. TinyASR writes nothing for a clip without speech, so its "Okay." and "Thank you." were said."""
    cleaned = transcript.strip().lower()
    if cleaned and model == "tinyasr":
        return False
    return (not cleaned or _TRAILING_MARKS_RE.sub("", cleaned) in WHISPER_HALLUCINATIONS
            or bool(_HALLUCINATION_REPEAT_RE.match(cleaned)))


DEFAULT_VOICE_STOP_PHRASES = ("stop",)


def _load_voice_stop_phrases() -> tuple:
    """Configured ``voice.stop_phrases`` (default ``("stop",)``); an empty tuple disables
    the feature. Malformed config (dict, list of non-strings) falls back to the default
    rather than crashing the voice loop."""
    with suppress(Exception):
        raw = _voice_config().get("stop_phrases", DEFAULT_VOICE_STOP_PHRASES)
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, (list, tuple)):
            return tuple(str(p).strip().lower() for p in raw if isinstance(p, (str, int, float)) and str(p).strip())
    return DEFAULT_VOICE_STOP_PHRASES


# How people address Hermes before a stop phrase ("hey Hermes, stop"); longest first.
_ADDRESS_PREFIXES = ("hey hermes ", "hermes ", "okay ", "ok ", "hey ")


def _spoken_words(text: str) -> str:
    """Composed, lowercased, punctuation of any script as spaces: "«Отбой», стоп!" -> "отбой стоп"."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return " ".join("".join(" " if unicodedata.category(ch)[0] == "P" else ch for ch in folded).split())


def _after_phrase(words: str, phrase: str) -> Optional[str]:
    """What follows *phrase* at the start of *words*; None when it is not there as words of its own
    ("bonbon" is not "bon"). Scripts without capital letters may write no space ("停止停止")."""
    rest = words.removeprefix(phrase)
    if rest == words or (rest and rest[0] != " " and phrase != phrase.upper()):
        return None
    return rest.removeprefix(" ")


def _only_repeats(words: str, phrase: str) -> bool:
    """True when *words* is *phrase* one or more times, each time optionally addressed to Hermes."""
    rest: Optional[str] = words
    while rest:
        address = next((a for a in _ADDRESS_PREFIXES if rest.startswith(a)), "")
        bare = _after_phrase(rest, phrase)
        rest = _after_phrase(rest[len(address):], phrase) if bare is None else bare
    return rest == ""


def is_voice_stop_phrase(transcript: str, stop_phrases: Optional[tuple] = None) -> bool:
    """True when *transcript* is nothing but a configured stop phrase, said once or repeated ("Stop.
    Stop."). Deliberately strict: one other word and it reaches the agent ("stop doing that and try
    again"). ``voice.stop_phrases: []`` disables. The Desktop twin is ``isVoiceStopCommand``
    (apps/desktop/src/lib/voice-stop-word.ts); tests/fixtures/voice_stop_phrases.json holds both to
    the same answers."""
    words = _spoken_words(transcript) if transcript else ""
    if not words or transcript.lstrip().startswith("/"):  # a typed "/stop" is the command, not the phrase
        return False
    phrases = map(_spoken_words, _load_voice_stop_phrases() if stop_phrases is None else stop_phrases)
    return any(phrase and _only_repeats(words, phrase) for phrase in phrases)


# Similarity ratio (difflib.SequenceMatcher) above which a playback-phase barge transcript
# is treated as a self-capture of Hermes' own TTS: the full-duplex listener has no echo
# cancellation, so speaker bleed can be transcribed near-verbatim (TTS -> STT -> TTS loop).
DEFAULT_TTS_ECHO_SIMILARITY_THRESHOLD = 0.6

# Minimum normalized-transcript length before the sliding-window fallback runs. Below
# this a genuine one-word barge-in ("yes") landing verbatim inside a longer reply would
# score a trivial 1.0; a real self-capture spans pre-roll plus time-to-silence, so it is longer.
# See #75792.
MIN_FRAGMENT_LENGTH_FOR_ECHO = 10


def _normalize_for_echo_compare(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_tts_echo(transcript: str, spoken_text: str,
                threshold: float = DEFAULT_TTS_ECHO_SIMILARITY_THRESHOLD) -> bool:
    """True when *transcript* looks like a self-capture of *spoken_text*. Character-level similarity
    (language-agnostic): a genuine interjection rarely matches Hermes' own words, so a high ratio signals
    speaker-bleed (fail-closed guard for the playback-phase listener). Playback capture spans only pre-roll
    plus time-to-silence, so for long replies the transcript is a FRAGMENT and the whole-string ratio dilutes
    toward 0; when it misses, a transcript-sized window slides across `spoken_text`. Transcripts shorter than
    `MIN_FRAGMENT_LENGTH_FOR_ECHO` skip the fallback (a short interjection trivially matches a short window)."""
    a, b = _normalize_for_echo_compare(transcript or ""), _normalize_for_echo_compare(spoken_text or "")
    if not a or not b:
        return False

    def _similar(x: str, y: str) -> bool:
        return difflib.SequenceMatcher(None, x, y).ratio() >= threshold

    if _similar(a, b):
        return True
    if len(a) < MIN_FRAGMENT_LENGTH_FOR_ECHO or len(a) >= len(b):
        return False
    return any(_similar(a, b[start : start + len(a)]) for start in range(len(b) - len(a) + 1))


def voice_stop_hint() -> str:
    """One-line 'Say "stop" to end the voice chat.' hint for voice-mode start, using the first
    ``voice.stop_phrases`` entry ("" when disabled). Every surface announcing voice-mode start
    (CLI, TUI, desktop) uses this one owner instead of hardcoding the wording."""
    phrases = _load_voice_stop_phrases()
    return f'Say "{phrases[0]}" to end the voice chat.' if phrases else ""

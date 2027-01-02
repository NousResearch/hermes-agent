"""Stand-ins for the ElevenLabs Default voices, which ElevenLabs stops serving after 2026-12-31.

Hermes' default voice (Adam) is one of them, and so are the ids most configs copied from a voice
list. The configured voice is always asked for first, so nothing changes while ElevenLabs still
serves it; once it refuses that voice, the same line is spoken again with the replacement and the
process keeps using it. The Desktop, which calls ElevenLabs itself, gets the stand-in with its voice
config and does the same (``voice-client-direct.ts``). The stand-ins are Voice Library voices, which need a paid ElevenLabs plan.

https://elevenlabs.io/docs/help-center/product/voices/my-voices/what-are-default-voices
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Callable

from speech.elevenlabs_error import elevenlabs_error_detail

logger = logging.getLogger("tools.tts_tool")

EXPIRED_VOICE_STAND_INS = {
    "CwhRBWXzGAHq8TQ4Fs17": "gOupLcAkjEnguROwi4oS",  # Roger -> Darian
    "EXAVITQu4vr4xnSDxMaL": "OZ0L6eISlOejga3XjDFt",  # Sarah -> Talia
    "FGY2WhTYpPnrIDTdsKH5": "WQP7cQUF5aAS6Axh5yaa",  # Laura -> Elara
    "IKne3meq5aSn9XLyUdCD": "jSuBIjxMKhqIfb0wCK1F",  # Charlie -> Baxter
    "JBFqnCBsd6RMkjVDRZzb": "6WwXjDDEMyNmFG95zycZ",  # George -> Eldrin
    # ElevenLabs' page names fs2OqxduwXgp9foh2xjK, which its API answers with voice_not_found.
    "N2lVS1w4EtoT3dr4eOWO": "5OSluWlAJntR1KG2pWaB",  # Callum -> Callum
    "SAz9YHcvj6GT2YYXdXww": "dvbL7qkNGZY1IqPGZAjM",  # River -> Elowen
    "SOYHLrjzK2X1ezoPC6cr": "10NkTYmU7tSz3Kkl3Lex",  # Harry -> Kaelen
    "TX3LPaxmHKxFdv7VOQHJ": "ktkP7Nsj67dw2zcplQYt",  # Liam -> Lawrence
    "Xb7hH8MSUJpSbSDYk0k2": "BFd5oBc2DDna33pSi4Gf",  # Alice -> Alicia
    "XrExE9yKIg1WjnnlVkGX": "QtY3JBOUKEB5xzrRfOKc",  # Matilda -> Maisie
    "bIHbv24MWmeRgasZH58o": "7QN34D2r3hCNwbOYIeK0",  # Will -> Warren
    "cgSgspJ2msm6clMCkdW9": "g7LVvkPWALzPxOQbF6OE",  # Jessica -> Jade
    "cjVigY5qzO86Huf0OWal": "l7kNoIfnJKPg7779LI2t",  # Eric -> Eddie
    "iP95p4xoKVk53GoZ742B": "AaOhDHYJ1XLZk74lXhdE",  # Chris -> Caleb
    "nPczCjzI2devNBz1zQrb": "8dEUmyPMdDdK91vboYih",  # Brian -> Sawyer
    "onwK4e9ZLuTAKqWW03F9": "fnYMz3F5gMEDGMWcH1ex",  # Daniel -> Finley
    "pFZP5JQG7iQjIQuC4Bku": "22N9cF8z0o7y23njdyaY",  # Lily -> Florence
    "pqHfZKP75CvOlQylNhV4": "FrS6cKLB1wg4WYgPa9GW",  # Bill -> Wyatt
    # Missing from ElevenLabs' table; both were re-released in the Voice Library under new ids.
    "pNInz6obpgDQGcFmaJgB": "eGSd0uV8dNQnZuEEX9lu",  # Adam
    "hpp4J3VqNfWAUOO0d1Us": "dsigZNN9uZvzbZVKvb6a",  # Bella
}
_ACCOUNT_CODES = {"insufficient_credits", "quota_exceeded"}  # another voice would not help

# (api_key, configured voice) pairs ElevenLabs refused: per key, since what a key may use depends on its account.
_refused: set[tuple[str, str]] = set()


def _refuses_voice(exc: Exception) -> bool:
    """ElevenLabs turned the request down over its voice, not over the key, credits or the text."""
    if getattr(exc, "status_code", None) not in (400, 402, 403, 404):
        return False
    body: Any = getattr(exc, "body", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    codes = {detail.get("code"), detail.get("status")} if isinstance(detail, dict) else set()
    said = " ".join([*(str(c) for c in codes if c), elevenlabs_error_detail(body)]).lower()
    return not codes & _ACCOUNT_CODES and "voice" in said


def speak(convert: Callable[[str], Iterator[bytes]], api_key: str, voice_id: str) -> Iterator[bytes]:
    """Audio of ``convert(voice)``, asked again with the stand-in when a Default voice is refused."""
    stand_in = EXPIRED_VOICE_STAND_INS.get(voice_id)
    if stand_in and (api_key, voice_id) not in _refused:
        try:
            yield from convert(voice_id)
            return
        except Exception as exc:  # the SDK raises on the first chunk: nothing has been spoken yet
            if not _refuses_voice(exc):
                raise
        _refused.add((api_key, voice_id))
        logger.warning("ElevenLabs no longer serves the voice %s; speaking with its replacement %s instead. Set "
                       "tts.elevenlabs.voice_id to choose another one.", voice_id, stand_in)
    yield from convert(stand_in or voice_id)

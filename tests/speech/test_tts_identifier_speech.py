"""Identifier-to-speech normalization (#119207).

Both speech normalizers — speech/synthesis/text_normalize.py (gateway/CLI/TTS tool)
and apps/desktop/src/lib/speech-text.ts (Desktop read-aloud / auto-speak) —
must apply the same policy to identifier-dense tokens (filenames with
extensions, hashes, UUIDs, dense model/version IDs, paths): silence, never
hardcoded English placeholder words (#86602 — the reply may be in any
language). This suite pins the Python half against the shared corpus
(tests/fixtures/identifier_speech_corpus.json); the vitest suite in
apps/desktop runs the identical corpus, so the two implementations stay in
lockstep.
"""

import json
from pathlib import Path

from speech.synthesis.text_normalize import prepare_spoken_text

_CORPUS = Path(__file__).resolve().parent.parent / "fixtures" / "identifier_speech_corpus.json"


def _cases() -> dict:
    return json.loads(_CORPUS.read_text())


def test_identifier_tokens_become_silence_prose_survives():
    for text, must_not_contain, must_contain in _cases()["identifier_tokens"]:
        spoken = prepare_spoken_text(text)
        for needle in must_not_contain:
            assert needle not in spoken, f"{needle!r} leaked from {text!r} into {spoken!r}"
        for needle in must_contain:
            assert needle in spoken, f"{needle!r} lost from {text!r} -> {spoken!r}"


def test_ordinary_speech_passes_through():
    for text, _unused, must_contain in _cases()["pass_through_tokens"]:
        spoken = prepare_spoken_text(text)
        for needle in must_contain:
            assert needle in spoken, f"{needle!r} lost from {text!r} -> {spoken!r}"

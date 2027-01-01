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


def test_spoken_tokens_are_expanded_not_deleted():
    # VOICE-03: human-readable technical terms were silenced like machine
    # tokens, and a lone such token left nothing to synthesize ("Text is
    # empty after TTS cleanup"). They must be spoken in expanded form.
    for text, must_not_contain, must_contain in _cases()["spoken_tokens"]:
        spoken = prepare_spoken_text(text)
        for needle in must_not_contain:
            assert needle not in spoken, f"{needle!r} leaked verbatim from {text!r} into {spoken!r}"
        for needle in must_contain:
            assert needle in spoken, f"{needle!r} lost from {text!r} -> {spoken!r}"


def test_leading_dot_words_keep_their_space():
    # VOICE-03: smooth_whitespace glued a leading-dot word to the previous
    # word ("and .NET" -> "and.NET", "Use .gitignore" -> "Use.gitignore").
    for text, glued, needle in (
        ("C++ and C# and .NET are languages.", "and.NET", "NET"),
        ("Use .gitignore files.", "Use.gitignore", "git ignore"),
    ):
        spoken = prepare_spoken_text(text)
        assert glued not in spoken
        assert needle in spoken


def test_single_technical_tokens_do_not_normalize_to_empty():
    for token, must_contain in (
        ("Node.js", "Node JS"),
        ("v2.1.0-beta.3", "2.1.0"),
        (".env", "dot env"),
        ("24/7", "24/7"),
        ("Llama-3.3-70B-Instruct", "Instruct"),
    ):
        spoken = prepare_spoken_text(token)
        assert spoken, f"{token!r} normalized to empty"
        assert must_contain in spoken, f"{must_contain!r} lost from {token!r} -> {spoken!r}"

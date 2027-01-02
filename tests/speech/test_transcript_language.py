"""What a transcription says about the language it heard, from each vendor's documented response."""

from types import SimpleNamespace

import pytest

from hermes_cli.plugin_media import _transcript
from speech.transcription import chunking, cloud, transcriber
from speech.transcription.languages import PACK_OF, iso_language


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"RIFF")
    monkeypatch.setenv("XAI_API_KEY", "key")
    monkeypatch.setattr(transcriber, "_resolve_provider_key", lambda *_args: "key")
    monkeypatch.delenv("HERMES_LOCAL_STT_LANGUAGE", raising=False)
    return str(path)


def _heard(reply):
    transcript = _transcript(reply)
    return transcript.language, transcript.language_probability


def _answer(monkeypatch, body):
    monkeypatch.setattr("requests.post", lambda *_a, **_kw: SimpleNamespace(status_code=200, json=lambda: body))


def _gemini(*codes):
    notes = [{"type": "word_info", "text": "hola", "language_code": code} for code in codes]
    return {"steps": [{"type": "model_output", "content": [{"type": "text", "text": "hola", "annotations": notes}]}]}


@pytest.mark.parametrize(("provider", "body", "stt", "expected"), [
    ("elevenlabs", {"language_code": "spa", "language_probability": 0.98, "text": "hola"}, {}, ("es", 0.98)),
    ("elevenlabs", {"language_code": "spa", "language_probability": 1.0, "text": "hola"}, {"language": "es"}, ("es", None)),
    ("xai", {"text": "hola", "language": "es-mx", "duration": 1.0}, {}, ("es", None)),
    ("gemini", _gemini("es-ES", "es-MX"), {}, ("es", None)),
    ("gemini", _gemini("es-ES", "en-US"), {}, (None, None)),
    ("gemini", _gemini(), {}, (None, None)),
])
def test_cloud_answers(clip, monkeypatch, provider, body, stt, expected):
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: stt)
    _answer(monkeypatch, body)
    reply = getattr(cloud, f"_transcribe_{provider}")(clip, "model")
    assert reply["transcript"] == "hola"
    assert _heard(reply) == expected


@pytest.mark.parametrize(("languages", "expected"), [
    ([SimpleNamespace(code="fr")], "fr"), ([SimpleNamespace(code="fr"), SimpleNamespace(code="en")], None),
    (["fr"], "fr"), ([None], None),  # a compatible server's own shape never costs the transcript
    ([], None), (None, None)])
def test_openai_names_a_language_only_when_it_heard_one(clip, monkeypatch, languages, expected):
    answer = SimpleNamespace(text="salut", languages=languages)
    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **_kw: answer)))
    monkeypatch.setattr(cloud, "_with_openai_client", lambda _key, _url, _path, _label, body: body(client))
    monkeypatch.setattr(transcriber, "_load_stt_config", dict)
    reply = cloud._transcribe_openai(clip, "gpt-transcribe", api_key="key", base_url="https://example.invalid")
    assert _heard(reply) == (expected, None)


@pytest.mark.parametrize(("ranking", "expected"), [([("ja", 0.8)], ("ja", 0.8)), (None, ("ja", None))])
def test_whisper_probability_needs_a_detection_pass(clip, monkeypatch, ranking, expected):
    info = SimpleNamespace(language="ja", duration=1.0, language_probability=ranking[0][1] if ranking else 1,
                           all_language_probs=ranking)
    model = SimpleNamespace(transcribe=lambda *_a, **_kw: (iter([SimpleNamespace(text="hai")]), info))
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_get_or_load_local_model", lambda *_args: model)
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"local": {"model": "small"}})
    assert _heard(transcriber._transcribe_local(clip, "small")) == expected


@pytest.mark.parametrize(("parts", "expected"), [(("eng", "en"), "en"), (("en", "fr"), None), (("en", None), None)])
def test_a_split_recording_has_a_language_only_when_its_parts_agree(clip, monkeypatch, parts, expected):
    monkeypatch.setattr(chunking, "_find_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(chunking, "_transcode_audio_for_stt", lambda path, _dir: (path, None))
    monkeypatch.setattr(chunking, "_probe_audio_duration", lambda _path: 100.0)
    monkeypatch.setattr(chunking, "_silence_midpoints", lambda *_args: [])
    monkeypatch.setattr(chunking, "_split", lambda *_args: list(parts))
    reply = chunking.transcribe_oversized(clip, (10**6, 60.0), lambda part: {
        "success": True, "transcript": "a sentence", "provider": "openai", "language": part, "language_probability": 0.9})
    assert _heard(reply) == (expected, None)


def test_every_provider_code_becomes_one_short_form():
    assert {iso_language(code) for code in ("eng", "en-US", "EN", "en_GB")} == {"en"}
    assert {iso_language(code) for code in ("zh-Hant", "cmn-Hans-CN", "zho", "zh")} == {"zh"}
    assert {iso_language(code) for code in ("no-Bokm\u00e5l", "nb-NO", "nor")} == {"no"}
    assert [iso_language(code) for code in ("bak", "eus", "ger", "fre")] == ["ba", "eu", "de", "fr"]
    assert iso_language("yue") == "yue"
    assert [iso_language(value) for value in ("auto", "english", "und", "", None, 7)] == [None] * 6
    assert all(iso_language(code) for code in PACK_OF)


def test_silence_is_in_no_language():
    assert _heard({"success": True, "transcript": "", "provider": "local", "language": "en"}) == (None, None)


@pytest.mark.parametrize("probability", [True, "0.9", float("nan"), 1.5, -0.1, None])
def test_an_unusable_probability_is_left_out(probability):
    reply = {"success": True, "transcript": "hi", "provider": "mine", "language": "en", "language_probability": probability}
    assert _heard(reply) == ("en", None)

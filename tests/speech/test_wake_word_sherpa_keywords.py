"""The sherpa keyword list: one keyword per phrase the model can spell, never paired by position."""

import sys
import types
from pathlib import Path

import pytest

from speech.wake_word import engines, phrases
from speech.wake_word.phrases import NoHearablePhrase, UnheardPhrase, WakeRoutes

# What the gigaspeech model's text2token does: a text with a piece missing from tokens.txt is
# skipped silently, so a batch result is SHORTER than its input.
_SPELLED = {"HEY HERMES": ["▁HE", "Y", "▁HER", "ME", "S"], "HEY WORKER": ["▁HE", "Y", "▁WORK", "ER"]}


def _fake_sherpa(written: dict) -> types.SimpleNamespace:
    class KeywordSpotter:
        def __init__(self, **kwargs):
            written["keywords"] = Path(kwargs["keywords_file"]).read_text(encoding="utf-8").splitlines()

        def create_stream(self):
            return object()

    return types.SimpleNamespace(
        KeywordSpotter=KeywordSpotter,
        text2token=lambda texts, **_: [_SPELLED[t] for t in texts if t in _SPELLED],
    )


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "kws"
    model.mkdir()
    for name in ("tokens.txt", "bpe.model", "encoder-epoch.onnx", "decoder-epoch.onnx", "joiner-epoch.onnx"):
        (model / name).write_text("", encoding="utf-8")
    return model


def test_a_phrase_the_model_cannot_spell_is_dropped_not_shifted_onto_the_next(monkeypatch, tmp_path):
    # Paired by position, "${wp}" got "hey hermes"'s tokens and "hey hermes" got "hey worker"'s:
    # saying "hey hermes" opened work, "hey worker" opened Hermes.
    written: dict = {}
    routes = {"${wp}": "work", "hey hermes": "default", "hey worker": "work"}
    monkeypatch.setitem(sys.modules, "sherpa_onnx", _fake_sherpa(written))
    monkeypatch.setattr(phrases, "wake_phrase_routes", lambda cfg: WakeRoutes(routes))
    engine = engines._SherpaKwsEngine.__new__(engines._SherpaKwsEngine)

    engine._build({}, {"model_dir": str(_model(tmp_path))},
                  types.SimpleNamespace(_sensitivity=lambda cfg: 0.5, wake_phrase_routes=lambda cfg: routes))

    assert written["keywords"] == ["▁HE Y ▁HER ME S @HEY_HERMES", "▁HE Y ▁WORK ER @HEY_WORKER"]
    assert engine._display_to_profile == {"HEY_HERMES": "default", "HEY_WORKER": "work"}
    assert engine.unheard == (UnheardPhrase("${wp}", "work", "cannot_spell"),)


def test_no_phrase_it_can_spell_names_every_one_instead_of_a_bare_error(monkeypatch, tmp_path):
    taken = UnheardPhrase("hey team", "b", "taken_by", "a")
    routes = WakeRoutes({"hey josé": "default", "hey tëam": "a"}, (taken,))
    monkeypatch.setitem(sys.modules, "sherpa_onnx", _fake_sherpa({}))
    monkeypatch.setattr(phrases, "wake_phrase_routes", lambda cfg: routes)
    engine = engines._SherpaKwsEngine.__new__(engines._SherpaKwsEngine)

    with pytest.raises(NoHearablePhrase) as raised:
        engine._build({}, {"model_dir": str(_model(tmp_path))}, types.SimpleNamespace(_sensitivity=lambda cfg: 0.5))

    assert raised.value.unheard == (taken, UnheardPhrase("hey josé", "default", "cannot_spell"),
                                    UnheardPhrase("hey tëam", "a", "cannot_spell"))


def test_a_second_phrase_spelling_the_same_tokens_is_reported_as_taken(monkeypatch, tmp_path):
    monkeypatch.setitem(_SPELLED, "HEY  HERMES", _SPELLED["HEY HERMES"])
    routes = WakeRoutes({"hey hermes": "default", "hey  hermes": "work"})
    monkeypatch.setitem(sys.modules, "sherpa_onnx", _fake_sherpa({}))
    monkeypatch.setattr(phrases, "wake_phrase_routes", lambda cfg: routes)
    engine = engines._SherpaKwsEngine.__new__(engines._SherpaKwsEngine)

    engine._build({}, {"model_dir": str(_model(tmp_path))}, types.SimpleNamespace(_sensitivity=lambda cfg: 0.5))

    assert engine.unheard == (UnheardPhrase("hey  hermes", "work", "taken_by", "default"),)

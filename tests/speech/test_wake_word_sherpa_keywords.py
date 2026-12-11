"""The sherpa keyword list: one keyword per phrase the model can spell, never paired by position."""

import sys
import types
from pathlib import Path

from speech.wake_word import engines, phrases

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
    monkeypatch.setattr(phrases, "wake_phrase_routes", lambda cfg: routes)
    engine = engines._SherpaKwsEngine.__new__(engines._SherpaKwsEngine)

    engine._build({}, {"model_dir": str(_model(tmp_path))},
                  types.SimpleNamespace(_sensitivity=lambda cfg: 0.5, wake_phrase_routes=lambda cfg: routes))

    assert written["keywords"] == ["▁HE Y ▁HER ME S @HEY_HERMES", "▁HE Y ▁WORK ER @HEY_WORKER"]
    assert engine._display_to_profile == {"HEY_HERMES": "default", "HEY_WORKER": "work"}
    assert engine.unspellable == (("${wp}", "work"),)

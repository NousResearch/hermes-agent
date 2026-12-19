"""A managed-scope provider pin is a selection, like one written in the user's ``config.yaml``.

``read_selection()`` decides whether a capability was ever configured from the raw user file. A provider that
only the managed scope sets was therefore "never configured", and voice transcription went to the Nous
gateway only (#171794).
"""
from unittest.mock import patch

import pytest

from hermes_cli import managed_scope
from tools.tool_backend_helpers import read_selection, read_web_capability_selection


@pytest.fixture
def managed(tmp_path, monkeypatch):
    """Write the managed config.yaml (HERMES_MANAGED_DIR) and drop its cache."""
    md = tmp_path / "managed"
    md.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(md))

    def write(text: str) -> None:
        (md / "config.yaml").write_text(text, encoding="utf-8")
        managed_scope.invalidate_managed_cache()

    yield write
    managed_scope.invalidate_managed_cache()


def _user(config: dict):
    return patch("hermes_cli.config.read_raw_config_readonly", return_value=config)


@pytest.mark.parametrize("section", ["stt", "tts"])
def test_a_managed_provider_is_the_selection(managed, section):
    managed(f"{section}:\n  provider: openai\n")
    with _user({}):
        assert read_selection(section) == "openai"


def test_a_managed_provider_beats_the_users_choice(managed):
    managed("stt:\n  provider: openai\n")
    with _user({"stt": {"provider": "groq", "use_gateway": True}}):
        assert read_selection("stt") == "openai"


def test_managed_web_capability_pins_are_read(managed):
    managed("web:\n  search_backend: searxng\n")
    with _user({"web": {"backend": "tavily"}}):
        assert read_web_capability_selection("search") == "searxng"
        assert read_web_capability_selection("extract") == "tavily"


def test_without_a_managed_provider_the_users_choice_stands(managed):
    managed("stt:\n  language: hu\n")
    with _user({"stt": {"provider": "groq"}}):
        assert read_selection("stt") == "groq"
    with _user({}):
        assert read_selection("stt") is None

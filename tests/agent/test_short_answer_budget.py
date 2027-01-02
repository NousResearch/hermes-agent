"""A model that thinks before it answers still has room for the answer in the short helper calls (#177827)."""
import json
from types import SimpleNamespace

import pytest

from hermes_cli import profile_describer, profiles
from plugins.memory.query_rewrite import rewrite_memory_query


@pytest.fixture
def thinking_model(monkeypatch):
    """The provider charges 900 tokens of thinking to ``max_tokens``; a smaller limit returns no text."""
    def install(answer: str) -> None:
        def call_llm(*, max_tokens, **_kwargs):
            cut = max_tokens <= 900
            message = SimpleNamespace(content="" if cut else answer)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length" if cut else "stop")])
        monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    return install


def test_memory_query_rewrite_gets_its_question(thinking_model):
    thinking_model("What does the user prefer for travel?")
    assert rewrite_memory_query("book me a flight") == "What does the user prefer for travel?"


def test_profile_description_is_written(thinking_model, tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: tmp_path)
    thinking_model(json.dumps({"description": "writes Python"}))
    outcome = profile_describer.describe_profile("coder")
    assert (outcome.ok, outcome.description) == (True, "writes Python"), outcome.reason

"""A rejected-credential copy names the ENDPOINT — and, where the profile reached a public endpoint by
omission, the variable and file that would have chosen the other one.

Regression for the 2026-11-30 fleet outage: 55 cards blocked with "Ollama Cloud rejected your API
key" while the key was valid for the local daemon and only the URL was wrong. The copy named neither
the URL nor ``OLLAMA_BASE_URL``, so a misroute read as a credential problem for weeks.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason

HOME = "~/.hermes"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A throwaway ``HERMES_HOME`` so the copy judges a profile that is not this one."""
    root = tmp_path / ".hermes"
    root.mkdir()
    (root / "config.yaml").write_text("model:\n  default: m\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    return root


def _copy(provider, base_url):
    from agent.turn_failure_copy import nonretryable_copy

    classified = SimpleNamespace(is_auth=True, reason=FailoverReason.auth_permanent)
    return nonretryable_copy(classified, provider=provider, model="m", summary="HTTP 401: Unauthorized",
                             base_url=base_url)


def test_an_auth_rejection_names_the_url_the_request_actually_used(home):
    """Every rejected credential says where it was sent: that is the one fact a misroute needs."""
    copy = _copy("xai", "https://api.x.ai/v1")
    assert "The request went to https://api.x.ai/v1." in copy
    assert "rejected your API key" in copy
    assert "Provider said: HTTP 401: Unauthorized" in copy


def test_a_public_endpoint_reached_by_omission_names_the_variable_and_the_file(home):
    """The exact 2026-11-30 copy: no ``OLLAMA_BASE_URL``, so the registry's public override wins. The
    reader has to be told which variable and file choose the destination, not just that the key was
    rejected."""
    copy = _copy("ollama-cloud", "https://ollama.com/v1")
    assert "https://ollama.com/v1" in copy
    assert "OLLAMA_BASE_URL is not set in" in copy
    assert f"{HOME}/.env" in copy                 # the file, not a bare variable name
    assert "model.base_url" in copy               # the other way to state the endpoint


def test_the_omission_sentence_is_dropped_once_the_endpoint_is_stated(home, monkeypatch):
    """A profile that DID state the endpoint is told where the request went and nothing more: copy
    that keeps blaming a variable which is set is how an operator learns to ignore the message.
    (``get_secret_str`` is what the runtime itself resolves — the loaded profile env, not the raw
    file — so that is what the copy must consult.)"""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    copy = _copy("ollama-cloud", "http://127.0.0.1:11434/v1")
    assert "The request went to http://127.0.0.1:11434/v1." in copy
    assert "OLLAMA_BASE_URL is not set" not in copy


def test_a_non_auth_failure_is_not_told_about_endpoints():
    """Model-not-found and TLS copy keep their own remedy: the endpoint sentence belongs to a
    rejected CREDENTIAL only."""
    from agent.turn_failure_copy import nonretryable_copy

    classified = SimpleNamespace(is_auth=False, reason=FailoverReason.model_not_found)
    copy = nonretryable_copy(classified, provider="ollama-cloud", model="deepseek-v4.1-flash:1017",
                             summary="HTTP 404: model not found", base_url="https://ollama.com/v1")
    assert "The request went to" not in copy
    assert "OLLAMA_BASE_URL" not in copy

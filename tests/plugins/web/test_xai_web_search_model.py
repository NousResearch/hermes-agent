"""Which model an xAI web search asks for, and how a saved pick that left the xAI API is found."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from hermes_cli.config import load_config
from hermes_cli.models_catalog_static import _XAI_STATIC_FALLBACK
from hermes_cli.xai_retirement import apply_migration, find_retired_xai_refs
from plugins.web.xai.provider import DEFAULT_MODEL, XAIWebSearchProvider


def _config(text: str) -> Path:
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("config, model", [
    ("web:\n  backend: xai\n", DEFAULT_MODEL),
    ("web:\n  backend: xai\n  xai:\n    model: grok-4.3\n", "grok-4.3"),
    # A retired pick is reported by doctor and rewritten by `hermes migrate xai`, never swapped mid-search.
    ("web:\n  backend: xai\n  xai:\n    model: grok-build-0.1\n", "grok-build-0.1"),
])
def test_search_sends_the_users_model_and_only_defaults_when_unset(monkeypatch, config, model):
    _config(config)
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
    sent = []

    def post(url, *, json, **_kw):
        sent.append(json)
        return httpx.Response(200, json={"output": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    assert XAIWebSearchProvider().search("anything")["success"] is True
    assert [body["model"] for body in sent] == [model]


def test_the_default_is_not_a_model_hermes_calls_retired():
    assert not find_retired_xai_refs({"web": {"xai": {"model": DEFAULT_MODEL}}})
    assert "grok-build-0.1" not in _XAI_STATIC_FALLBACK


def test_migration_rewrites_the_search_pick_and_no_other_providers_model():
    path = _config(
        "web:\n  xai:\n    model: grok-build-0.1  # mine\n"
        "auxiliary:\n  compression:\n    provider: opencode-zen\n    model: grok-build-0.1\n")
    issues = find_retired_xai_refs(load_config())
    assert [(issue.config_path, issue.replacement) for issue in issues] == [("web.xai.model", DEFAULT_MODEL)]
    assert apply_migration(path, issues).config_changed
    saved = load_config()
    assert saved["web"]["xai"]["model"] == DEFAULT_MODEL
    assert saved["auxiliary"]["compression"]["model"] == "grok-build-0.1"
    assert find_retired_xai_refs(saved) == []


@pytest.mark.parametrize("own", ["web:\n  xai:\n    model: grok-4.3\n", "web:\n  xai:\n    timeout: 60\n"])
def test_a_pick_from_a_managed_config_never_changes_the_users_file(own):
    path = _config(own)
    issues = find_retired_xai_refs({"web": {"xai": {"model": "grok-build-0.1"}}})  # what the merged config says
    assert issues and not apply_migration(path, issues).config_changed
    assert path.read_text(encoding="utf-8") == own

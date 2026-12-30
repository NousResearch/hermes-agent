"""Tests for the data-training-tier selection guard."""

from hermes_cli.config import get_config_path, load_config
from hermes_cli.model_data_policy_guard import (
    DataTrainingWarning,
    data_training_warning,
)
from tui_gateway import server


def test_fires_on_meta_contributor():
    w = data_training_warning("muse-spark-1.2-contributor", provider="meta-ai")
    assert isinstance(w, DataTrainingWarning)
    assert w.model == "muse-spark-1.2-contributor"
    assert w.message


def test_silent_on_non_contributor_muse():
    assert data_training_warning("muse-spark-1.2", provider="meta-ai") is None
    assert data_training_warning("muse-spark-1.1", provider="meta-ai") is None


def test_silent_on_unrelated_models():
    for m in ("anthropic/claude-opus-4.8", "gpt-5.6-sol", "deepseek-v4-pro", ""):
        assert data_training_warning(m, provider="anthropic") is None


def test_fires_regardless_of_provider_string():
    # id-keyed: must fire even if selected via custom/gateway (no meta-ai provider)
    assert data_training_warning("muse-spark-1.2-contributor", provider="custom") is not None
    assert data_training_warning("muse-spark-1.2-contributor") is not None


def test_case_insensitive():
    assert data_training_warning("MUSE-SPARK-1.2-CONTRIBUTOR", provider="meta-ai") is not None


def test_draft_picker_reports_training_tiers_without_switching(monkeypatch):
    guarded, standard = "muse-spark-1.2-contributor", "muse-spark-1.2"
    # The last id is dropped from the list (an id with a space is never offered), so it gets no warning either.
    row = {"slug": "meta-ai", "name": "Meta", "models": [guarded, standard, "not offered-contributor"]}
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", lambda **kw: [row])
    monkeypatch.setattr("hermes_cli.inventory._prewarm_pricing_async", lambda *a, **kw: None)
    load_config()
    config = get_config_path()
    before = config.read_bytes() if config.exists() else None
    sessions = dict(server._sessions)

    result = server._methods["model.options"]("draft", {})["result"]
    provider = next(p for p in result["providers"] if p["slug"] == "meta-ai")
    assert provider["models"] == [guarded, standard]
    assert provider["selection_warnings"] == {guarded: data_training_warning(guarded).message}
    assert all("selection_warnings" not in p for p in result["providers"] if p["slug"] != "meta-ai")
    assert server._sessions == sessions
    assert (config.read_bytes() if config.exists() else None) == before


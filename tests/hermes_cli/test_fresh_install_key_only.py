"""A fresh install needs a credential and nothing else: the installer's starter config must neither look
configured on its own nor pin a model the user's provider does not serve, and ``hermes setup`` offers
the key that is already there instead of walking every section."""

from argparse import Namespace
from unittest.mock import patch

import pytest


@pytest.fixture
def seeded_home(tmp_path, monkeypatch):
    """What the installers leave behind: config.yaml copied from cli-config.yaml.example, no provider key."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.config import get_config_path, seed_config_file

    for row in PROVIDER_REGISTRY.values():
        for name in row.api_key_env_vars:
            monkeypatch.delenv(name, raising=False)
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "HERMES_INFERENCE_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    assert seed_config_file(get_config_path())


def test_the_starter_config_alone_does_not_count_as_configured(seeded_home, monkeypatch):
    from hermes_cli.main import _has_any_provider_configured

    monkeypatch.setattr("hermes_cli.auth.get_auth_status", lambda *_a, **_k: {})
    assert not _has_any_provider_configured()


@pytest.mark.parametrize("env_var, key, provider", [
    ("OPENROUTER_API_KEY", "sk-or-v1-0123456789abcdef0123456789abcdef", "openrouter"),
    ("ANTHROPIC_API_KEY", "sk-ant-api03-0123456789abcdef0123456789abcdef", "anthropic"),
])
def test_first_setup_offers_the_key_already_set_and_enter_accepts_it(seeded_home, monkeypatch, env_var, key, provider):
    from hermes_cli.config import load_config
    from hermes_cli.models import _is_anthropic_frontier_tier, get_default_model_for_provider, provider_label
    from hermes_cli.setup import run_setup_wizard
    from hermes_cli.web_routers.models import get_model_info

    monkeypatch.setenv(env_var, key)
    shown = get_model_info()  # the Desktop model label, before any setup
    assert (shown["provider"], shown["model"]) == (provider, get_default_model_for_provider(provider))
    menus = []

    def enter(question, choices, default=0, description=None):
        menus.append(choices)
        return default

    with patch("hermes_cli.setup.is_interactive_stdin", return_value=True), \
            patch("hermes_cli.setup.offer_agent_import", return_value=""), \
            patch("hermes_cli.setup.prompt_choice", side_effect=enter), \
            patch("hermes_cli.setup._run_full_setup", side_effect=AssertionError("every section was walked")), \
            patch("hermes_cli.setup._record_setup_completed"):
        run_setup_wizard(Namespace(non_interactive=False, section=None, reset=False, reconfigure=False, quick=False))

    config = load_config()
    assert len(menus) == 1 and provider_label(provider) in menus[0][0]
    assert (config["model"]["provider"], config["model"]["default"]) == (provider, get_default_model_for_provider(provider))
    assert not _is_anthropic_frontier_tier(config["model"]["default"])  # nobody chose the priciest tier
    assert config["agent"]["max_turns"] is None  # setup writes no second default over the built-in one

    # Now a model is chosen: running setup again reconfigures it instead of starting over (#13024).
    with patch("hermes_cli.setup.is_interactive_stdin", return_value=True), \
            patch("hermes_cli.setup.offer_agent_import", side_effect=AssertionError("treated as a new install")), \
            patch("hermes_cli.setup._run_full_setup") as full, \
            patch("hermes_cli.setup._print_setup_summary"), patch("hermes_cli.setup._record_setup_completed"):
        run_setup_wizard(Namespace(non_interactive=False, section=None, reset=False, reconfigure=False, quick=False))
    assert full.call_args.kwargs["is_existing"] is True


@pytest.mark.parametrize("env_var, listed, expected", [
    ("OPENAI_API_KEY", None, "openai-api"),
    ("DEEPINFRA_API_KEY", ["anthropic/claude-opus-4-9", "deepseek-ai/DeepSeek-V4-Flash"], "deepinfra"),
])
def test_a_key_only_start_records_a_model_every_reader_sees(seeded_home, monkeypatch, env_var, listed, expected):
    """Chat resolved the key per turn while cron, reading ``model.default``, refused every job."""
    from cron.scheduler import _load_cron_job_config
    from hermes_cli.config import load_config
    from hermes_cli.key_only_route import adopt_key_only_model

    monkeypatch.setenv(env_var, "sk-0123456789abcdef0123456789abcdef")
    if listed:
        monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda *_a, **_k: listed)
    assert _load_cron_job_config({}, "j", "job").model  # a job that fires before anything recorded the model
    assert expected.split("-")[0] in adopt_key_only_model().lower()

    model = load_config()["model"]
    assert model["provider"] == expected and model["default"]
    assert listed is None or model["default"] == listed[1]  # not the Opus the list starts with
    assert _load_cron_job_config({}, "j", "job").model == model["default"]
    assert adopt_key_only_model() == ""  # once


def test_the_provider_variable_picks_between_two_keys_and_is_not_written_over(seeded_home, monkeypatch):
    from hermes_cli.config import load_config
    from hermes_cli.key_only_route import adopt_key_only_model, detected_key_route

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-not-a-real-key")
    monkeypatch.setenv("HERMES_INFERENCE_PROVIDER", "deepseek")

    assert detected_key_route()[0] == "deepseek"
    assert adopt_key_only_model() == ""
    assert not load_config()["model"].get("provider")


def test_a_launch_that_names_a_provider_saves_nothing(seeded_home, monkeypatch):
    from hermes_cli.config import load_config
    from hermes_cli.key_only_route import adopt_and_tell

    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    adopt_and_tell(Namespace(model=None, provider="deepseek"))
    assert not load_config()["model"].get("default")
    adopt_and_tell(Namespace(model=None, provider=None))
    assert load_config()["model"]["default"]


def test_a_detected_key_is_never_paired_with_another_routes_endpoint(seeded_home, monkeypatch):
    """The key would be sent to that address."""
    from hermes_cli.key_only_route import set_model
    from hermes_cli.setup_quick import first_run_power_rows

    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-not-a-real-key")
    assert "detected" in dict(first_run_power_rows({"model": {"default": ""}}))
    own_server = {"model": {"provider": "auto", "base_url": "http://127.0.0.1:9/v1"}}
    assert "detected" not in dict(first_run_power_rows(own_server))
    stale = {"model": {"base_url": "https://openrouter.ai/api/v1", "api_key": "x", "api_mode": "codex_responses"}}
    set_model(stale, "deepseek", "deepseek-flash")
    assert stale["model"] == {"provider": "deepseek", "default": "deepseek-flash"}


@pytest.mark.parametrize("model, configured", [
    ({"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "default": "m"}, True),
    ({"provider": "bedrock", "default": "m"}, True),
    ({"provider": "auto", "base_url": "https://openrouter.ai/api/v1", "default": "anthropic/claude-opus-4.6"}, False),
])
def test_setup_recognises_a_configured_route_without_an_environment_key(seeded_home, model, configured):
    from hermes_cli.key_only_route import model_route_configured

    assert model_route_configured({"model": model}) is configured


def test_a_job_pinned_to_another_provider_gets_no_foreign_model(seeded_home, monkeypatch):
    from cron.scheduler import _load_cron_job_config

    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-not-a-real-key")
    assert _load_cron_job_config({"provider": "deepseek"}, "j", "job").model
    with pytest.raises(RuntimeError, match="no model configured"):
        _load_cron_job_config({"provider": "xai"}, "j", "job")


def test_a_model_named_in_the_environment_is_not_saved_over(seeded_home, monkeypatch):
    from hermes_cli.key_only_route import adopt_key_only_model

    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    monkeypatch.setenv("HERMES_MODEL", "gpt-4.1-mini")
    assert adopt_key_only_model() == ""

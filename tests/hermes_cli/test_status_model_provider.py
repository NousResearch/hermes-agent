"""Tests for hermes_cli.status model/provider display."""

from types import SimpleNamespace

from hermes_cli.nous_account import NousPaidServiceAccessInfo, NousPortalAccountInfo
from hermes_cli.nous_subscription import NousFeatureState, NousSubscriptionFeatures
import subprocess


def _patch_common_status_deps(monkeypatch, status_mod, tmp_path, *, openai_base_url=""):
    import hermes_cli.auth as auth_mod

    monkeypatch.setattr(status_mod, "get_env_path", lambda: tmp_path / ".env", raising=False)
    monkeypatch.setattr(status_mod, "get_hermes_home", lambda: tmp_path, raising=False)

    def _get_env_value(name: str):
        if name == "OPENAI_BASE_URL":
            return openai_base_url
        return ""

    monkeypatch.setattr(status_mod, "get_env_value", _get_env_value, raising=False)
    monkeypatch.setattr(auth_mod, "get_nous_auth_status", dict, raising=False)
    monkeypatch.setattr(
        auth_mod, "get_nous_auth_status_local", dict, raising=False
    )
    monkeypatch.setattr(auth_mod, "get_codex_auth_status", dict, raising=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="inactive\n", returncode=3),
    )


def test_show_status_displays_configured_dict_model_and_provider_label(monkeypatch, capsys, tmp_path):
    from hermes_cli import status as status_mod

    _patch_common_status_deps(monkeypatch, status_mod, tmp_path)
    monkeypatch.setattr(
        status_mod,
        "load_config",
        lambda: {"model": {"default": "anthropic/claude-sonnet-4", "provider": "anthropic"}},
        raising=False,
    )
    monkeypatch.setattr(status_mod, "resolve_requested_provider", lambda requested=None: "anthropic", raising=False)
    monkeypatch.setattr(status_mod, "resolve_provider", lambda requested=None, **kwargs: "anthropic", raising=False)
    monkeypatch.setattr(status_mod, "provider_label", lambda provider: "Anthropic", raising=False)

    status_mod.show_status(SimpleNamespace(full=True, deep=False))

    out = capsys.readouterr().out
    assert "Model:        anthropic/claude-sonnet-4" in out
    assert "Provider:     Anthropic" in out


def test_show_status_reports_empty_lmstudio_listing_as_reachable(monkeypatch, capsys, tmp_path):
    from hermes_cli import status as status_mod

    _patch_common_status_deps(monkeypatch, status_mod, tmp_path)
    monkeypatch.setattr(
        status_mod,
        "load_config",
        lambda: {
            "model": {
                "default": "qwen/qwen3-coder-30b",
                "provider": "lmstudio",
                "base_url": "http://127.0.0.1:1234/v1",
            }
        },
        raising=False,
    )
    monkeypatch.setattr(status_mod, "resolve_requested_provider", lambda requested=None: "lmstudio", raising=False)
    monkeypatch.setattr(status_mod, "resolve_provider", lambda requested=None, **kwargs: "lmstudio", raising=False)
    monkeypatch.setattr(status_mod, "provider_label", lambda provider: "LM Studio", raising=False)
    monkeypatch.setattr(
        "hermes_cli.models_local.probe_lmstudio_models",
        lambda api_key=None, base_url=None, timeout=5.0: [],
    )

    status_mod.show_status(SimpleNamespace(full=True, deep=False))

    out = capsys.readouterr().out
    assert "LM Studio" in out
    assert "reachable (0 model(s)) at http://127.0.0.1:1234/v1" in out


def test_lmstudio_probe_runs_when_lmstudio_has_a_user_label(monkeypatch, capsys, tmp_path):
    # The LM Studio reachability row keys on the provider id, not its display label (#158907).
    from hermes_cli import status as status_mod

    _patch_common_status_deps(monkeypatch, status_mod, tmp_path)
    monkeypatch.setattr(status_mod, "load_config", lambda: {
        "model": {"default": "q", "provider": "lmstudio", "base_url": "http://127.0.0.1:1234/v1"},
        "providers": {"lmstudio": {"label": "Local LM"}}}, raising=False)
    monkeypatch.setattr(status_mod, "resolve_requested_provider", lambda requested=None: "lmstudio", raising=False)
    monkeypatch.setattr(status_mod, "resolve_provider", lambda requested=None, **kwargs: "lmstudio", raising=False)
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_models",
                        lambda api_key=None, base_url=None, timeout=5.0: [])

    status_mod.show_status(SimpleNamespace(full=True, deep=False))

    out = capsys.readouterr().out
    assert "Local LM" in out
    assert "reachable (0 model(s)) at http://127.0.0.1:1234/v1" in out


def test_labelled_lmstudio_probe_skipped_for_a_profile_run_elsewhere(monkeypatch, capsys, tmp_path):
    # Keying the probe on the provider id keeps main's guard: no probe for a profile a plugin runs elsewhere.
    from hermes_cli import status as status_mod

    _patch_common_status_deps(monkeypatch, status_mod, tmp_path)
    monkeypatch.setattr(status_mod, "load_config", lambda: {
        "model": {"default": "q", "provider": "lmstudio", "base_url": "http://127.0.0.1:1234/v1"},
        "providers": {"lmstudio": {"label": "Local LM"}}}, raising=False)
    monkeypatch.setattr(status_mod, "resolve_requested_provider", lambda requested=None: "lmstudio", raising=False)
    monkeypatch.setattr(status_mod, "resolve_provider", lambda requested=None, **kwargs: "lmstudio", raising=False)
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.home_runs_elsewhere", lambda home: True)
    probed = []
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_models",
                        lambda api_key=None, base_url=None, timeout=5.0: probed.append(base_url) or [])

    status_mod.show_status(SimpleNamespace(full=True, deep=False))

    assert probed == []
    assert "reachable (0 model(s))" not in capsys.readouterr().out

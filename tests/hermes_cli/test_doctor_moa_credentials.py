"""Regression tests for ``hermes doctor`` credential checks with ``model.provider: moa`` (#177673)."""

from __future__ import annotations

import contextlib
import io
import json

import pytest

import hermes_yaml as yaml

from hermes_cli import auth as auth_mod
from hermes_cli import doctor as doctor_mod
from hermes_cli import doctor_config

_ENV_KEYS_TO_CLEAR = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "XAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_TOKEN",
    "LM_API_KEY",
    "MYLOCAL_API_KEY",
)


def _run_env_check(
    monkeypatch,
    tmp_path,
    config: dict,
    env_vars: dict[str, str] | None = None,
    *,
    pool: dict | None = None,
    nous_logged_in: bool = False,
) -> tuple[str, list[str]]:
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    env_map = env_vars or {}
    env_lines = [f"{k}={v}" for k, v in env_map.items()] or ["TERMINAL_TIMEOUT=60"]
    (home / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    if pool is not None:
        (home / "auth.json").write_text(
            json.dumps({"version": 1, "credential_pool": pool}),
            encoding="utf-8",
        )
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in _ENV_KEYS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)
    for key, val in env_map.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    monkeypatch.setattr(doctor_mod, "_DHH", str(home))
    for getter in (
        "get_codex_auth_status",
        "get_minimax_oauth_auth_status",
        "get_xai_oauth_auth_status",
    ):
        monkeypatch.setattr(auth_mod, getter, dict)
    monkeypatch.setattr(
        auth_mod,
        "get_nous_auth_status_local",
        lambda: {"logged_in": nous_logged_in},
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        finding = doctor_config._check_env_file(False)
    return buf.getvalue(), list(finding.issues)


def _issue_177673_config() -> dict:
    return {
        "model": {"provider": "moa", "default": "default"},
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [
                        {
                            "provider": "openrouter",
                            "model": "nvidia/nemotron-3.5-lightning:free",
                        }
                    ],
                    "aggregator": {
                        "provider": "openrouter",
                        "model": "nvidia/nemotron-3.5-lightning:free",
                    },
                }
            },
        },
    }


def test_moa_repro_reports_openrouter_credential_configured(monkeypatch, tmp_path):
    out, issues = _run_env_check(
        monkeypatch,
        tmp_path,
        _issue_177673_config(),
        {"OPENROUTER_API_KEY": "sk-or-v1-dummy0000000000000000"},
    )
    assert "API key or custom endpoint configured" in out
    assert "(for provider 'openrouter')" in out
    assert issues == []


def test_moa_missing_key_warns(monkeypatch, tmp_path):
    out, issues = _run_env_check(
        monkeypatch,
        tmp_path,
        _issue_177673_config(),
    )
    assert "No API key found" in out
    assert "Run 'hermes setup' to configure API keys" in issues


def test_moa_wrong_provider_key_still_warns(monkeypatch, tmp_path):
    cfg = {
        "model": {"provider": "moa", "default": "default"},
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [
                        {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"}
                    ],
                    "aggregator": {"provider": "xai", "model": "grok-4"},
                }
            },
        },
    }
    out, issues = _run_env_check(
        monkeypatch,
        tmp_path,
        cfg,
        {"OPENROUTER_API_KEY": "sk-or-v1-dummy0000000000000000"},
    )
    assert "No API key found" in out
    assert "Run 'hermes setup' to configure API keys" in issues


@pytest.mark.parametrize(
    ("provider", "default_model"),
    [
        ("moa", "fast"),
        ("moa", "moa:fast"),
        ("auto", "moa:fast"),
        ("", "moa:fast"),
    ],
    ids=["moa-fast", "moa-prefixed-fast", "auto-moa-fast", "unset-moa-fast"],
)
def test_moa_selects_non_default_preset(monkeypatch, tmp_path, provider, default_model):
    model_cfg = {"default": default_model}
    if provider:
        model_cfg["provider"] = provider
    cfg = {
        "model": model_cfg,
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [
                        {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"}
                    ],
                    "aggregator": {"provider": "openrouter", "model": "m-default"},
                },
                "fast": {
                    "reference_models": [
                        {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"}
                    ],
                    "aggregator": {"provider": "xai", "model": "grok-4"},
                },
            },
        },
    }
    out_wrong, issues_wrong = _run_env_check(
        monkeypatch,
        tmp_path / "wrong",
        cfg,
        {"OPENROUTER_API_KEY": "sk-or-v1-dummy0000000000000000"},
    )
    assert "No API key found" in out_wrong
    assert "Run 'hermes setup' to configure API keys" in issues_wrong

    out_ok, issues_ok = _run_env_check(
        monkeypatch,
        tmp_path / "ok",
        cfg,
        {"XAI_API_KEY": "xai-dummy"},
    )
    assert "API key or custom endpoint configured" in out_ok
    assert "(for provider 'xai')" in out_ok
    assert issues_ok == []


def test_moa_omitted_default_uses_default_preset(monkeypatch, tmp_path):
    cfg = {
        "model": {"provider": "moa"},
        "moa": {
            "default_preset": "alt",
            "presets": {
                "default": {
                    "reference_models": [
                        {"provider": "openrouter", "model": "m-ref"}
                    ],
                    "aggregator": {"provider": "openrouter", "model": "m-agg"},
                },
                "alt": {
                    "reference_models": [
                        {"provider": "openrouter", "model": "m-ref"}
                    ],
                    "aggregator": {"provider": "xai", "model": "grok-4"},
                },
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg, {"XAI_API_KEY": "xai-dummy"})
    assert "API key or custom endpoint configured" in out
    assert "(for provider 'xai')" in out
    assert issues == []


def test_moa_omitted_section_uses_builtin_default_aggregator(monkeypatch, tmp_path):
    cfg = {"model": {"provider": "moa"}}
    out, issues = _run_env_check(
        monkeypatch,
        tmp_path,
        cfg,
        {"OPENROUTER_API_KEY": "sk-or-v1-dummy0000000000000000"},
    )
    assert "API key or custom endpoint configured" in out
    assert "(for provider 'openrouter')" in out
    assert issues == []


def test_moa_unknown_preset_falls_back_to_default_preset(monkeypatch, tmp_path):
    cfg = {
        "model": {"provider": "moa", "default": "missing-preset"},
        "moa": {
            "default_preset": "alt",
            "presets": {
                "alt": {
                    "reference_models": [{"provider": "openrouter", "model": "m-ref"}],
                    "aggregator": {"provider": "xai", "model": "grok-4"},
                }
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg, {"XAI_API_KEY": "xai-dummy"})
    assert "API key or custom endpoint configured" in out
    assert "(for provider 'xai')" in out
    assert issues == []


@pytest.mark.parametrize("logged_in", [True, False], ids=["nous-in", "nous-out"])
def test_moa_oauth_aggregator(monkeypatch, tmp_path, logged_in):
    cfg = {
        "model": {"provider": "moa", "default": "default"},
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [{"provider": "openrouter", "model": "m-ref"}],
                    "aggregator": {"provider": "nous", "model": "hermes-4"},
                }
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg, nous_logged_in=logged_in)
    assert ("API key or custom endpoint configured" in out) is logged_in
    assert ("(for provider 'nous')" in out) is logged_in
    assert ("Run 'hermes setup' to configure API keys" in issues) is not logged_in


def test_moa_pool_only_aggregator(monkeypatch, tmp_path):
    pool = {
        "openrouter": [
            {
                "id": "a1",
                "label": "k",
                "auth_type": "api_key",
                "priority": 0,
                "source": "manual",
                "access_token": "sk-or-v1-" + "a" * 40,
            }
        ]
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, _issue_177673_config(), pool=pool)
    assert "API key or custom endpoint configured" in out
    assert "(for provider 'openrouter')" in out
    assert issues == []


@pytest.mark.parametrize(
    ("env_vars", "configured"),
    [
        ({"OPENAI_API_KEY": "sk-test-x"}, True),
        ({"OPENROUTER_API_KEY": "sk-or-v1-dummy0000000000000000"}, False),
    ],
    ids=["openai-key", "other-key"],
)
def test_moa_direct_rest_alias_aggregator(monkeypatch, tmp_path, env_vars, configured):
    cfg = {
        "model": {"provider": "moa", "default": "default"},
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [{"provider": "openrouter", "model": "m-ref"}],
                    "aggregator": {"provider": "openai", "model": "gpt-5"},
                }
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg, env_vars)
    assert ("API key or custom endpoint configured" in out) is configured
    assert ("(for provider 'openai')" in out) is configured
    assert ("Run 'hermes setup' to configure API keys" in issues) is not configured


def test_moa_named_custom_provider_aggregator(monkeypatch, tmp_path):
    cfg = {
        "model": {"provider": "moa", "default": "default"},
        "providers": {
            "mylocal": {
                "base_url": "https://my.example/v1",
                "api_key": "inline-secret",
            }
        },
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [{"provider": "openrouter", "model": "m-ref"}],
                    "aggregator": {"provider": "custom:mylocal", "model": "m1"},
                }
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg)
    assert "API key or custom endpoint configured" in out
    assert "from provider 'custom:mylocal' in config.yaml" in out
    assert issues == []


def test_moa_keyless_lmstudio_aggregator(monkeypatch, tmp_path):
    cfg = {
        "model": {"provider": "moa", "default": "default"},
        "moa": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "reference_models": [{"provider": "openrouter", "model": "m-ref"}],
                    "aggregator": {"provider": "lmstudio", "model": "local-model"},
                }
            },
        },
    }
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg)
    assert "API key or custom endpoint configured" in out
    assert "(local lmstudio endpoint)" in out
    assert issues == []


def test_moa_ignores_stale_model_api_key(monkeypatch, tmp_path):
    cfg = _issue_177673_config()
    cfg["model"]["api_key"] = "stale-inline-key"
    out, issues = _run_env_check(monkeypatch, tmp_path, cfg)
    assert "No API key found" in out
    assert "Run 'hermes setup' to configure API keys" in issues

"""Regression tests for #174080: skip-secret-source commands must not warn on secret-backed ``${env:VAR}`` refs.

Commands that deliberately skip external secret sources (``hermes update``,
``load_hermes_dotenv(..., load_external_secrets=False)``, and the ``hermes --version``
fast path) must keep unresolved placeholders verbatim without emitting false
``Config ref '${env:VAR}': VAR is not set`` warnings for secret-backed refs, while
genuinely missing refs on normal paths keep warning.
"""

from __future__ import annotations

import logging
import textwrap

import pytest

from hermes_cli import _startup_fast
from hermes_cli.config import _LOAD_CONFIG_CACHE, load_config, load_config_readonly
from hermes_cli.config_effective import _EFFECTIVE_CACHE, load_user_config_effective
from hermes_cli.env_loader import load_hermes_dotenv, reset_secret_source_cache


def _write_config(home, body: str) -> None:
    (home / "config.yaml").write_text(textwrap.dedent(body), encoding="utf-8")


def _clear_caches() -> None:
    _LOAD_CONFIG_CACHE.clear()
    _EFFECTIVE_CACHE.clear()


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    (h / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.delenv("MY_SECRET_TOKEN", raising=False)
    monkeypatch.delenv("GENUINELY_MISSING_VAR", raising=False)
    _clear_caches()
    reset_secret_source_cache()
    yield h
    _clear_caches()
    reset_secret_source_cache()


def _config_ref_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and "Config ref" in r.getMessage()
    ]


def test_update_skips_warning_for_mapped_secret_source_but_warns_for_unmapped(home, monkeypatch, caplog):
    _write_config(
        home,
        """\
        secrets:
          onepassword:
            enabled: true
            env:
              MY_SECRET_TOKEN: op://Vault/Item/token
        a2a:
          peers:
            - name: peer-1
              token: "${env:MY_SECRET_TOKEN}"
        custom_token: "${env:GENUINELY_MISSING_VAR}"
        """,
    )
    monkeypatch.setattr("sys.argv", ["hermes", "update"])

    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        cfg = load_config()
        eff = load_user_config_effective(home / "config.yaml")

    assert cfg["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    assert eff["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    warnings = _config_ref_warnings(caplog)
    assert not any("MY_SECRET_TOKEN" in msg for msg in warnings), warnings
    assert any("GENUINELY_MISSING_VAR" in msg for msg in warnings), warnings


@pytest.mark.parametrize(
    "source_yaml",
    [
        "bitwarden:\n  enabled: true\n  project_id: 00000000-0000-0000-0000-000000000001\n",
        "command:\n  enabled: true\n  command: 'true'\n",
    ],
)
def test_update_skips_warning_when_bulk_secret_source_is_enabled(home, monkeypatch, caplog, source_yaml):
    indented = textwrap.indent(source_yaml, "  ")
    _write_config(
        home,
        f"secrets:\n{indented}a2a:\n  peers:\n    - token: '${{env:MY_SECRET_TOKEN}}'\n",
    )
    monkeypatch.setattr("sys.argv", ["hermes", "update"])

    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        cfg = load_config()
        eff = load_user_config_effective(home / "config.yaml")

    assert cfg["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    assert eff["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    assert _config_ref_warnings(caplog) == []


def test_normal_command_still_warns_when_secret_backed_ref_is_unset(home, monkeypatch, caplog):
    _write_config(
        home,
        """\
        secrets:
          onepassword:
            enabled: true
            env:
              MY_SECRET_TOKEN: op://Vault/Item/token
        a2a:
          peers:
            - token: "${env:MY_SECRET_TOKEN}"
        """,
    )
    monkeypatch.setattr("sys.argv", ["hermes", "chat"])

    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        cfg = load_config()

    assert cfg["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    warnings = _config_ref_warnings(caplog)
    assert any("MY_SECRET_TOKEN" in msg for msg in warnings), warnings


def test_dotenv_with_load_external_secrets_false_suppresses_secret_backed_warning(home, monkeypatch, caplog):
    _write_config(
        home,
        """\
        secrets:
          onepassword:
            enabled: true
            env:
              MY_SECRET_TOKEN: op://Vault/Item/token
        a2a:
          peers:
            - token: "${env:MY_SECRET_TOKEN}"
        """,
    )
    monkeypatch.setattr("sys.argv", ["hermes", "status"])
    load_hermes_dotenv(hermes_home=home, project_env=home / "absent.env", load_external_secrets=False)
    _clear_caches()

    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        cfg = load_config()

    assert cfg["a2a"]["peers"][0]["token"] == "${env:MY_SECRET_TOKEN}"
    assert _config_ref_warnings(caplog) == []


def test_fast_version_with_update_available_emits_no_config_ref_warnings(home, monkeypatch, caplog, capsys):
    _write_config(
        home,
        """\
        secrets:
          onepassword:
            enabled: true
            env:
              MY_SECRET_TOKEN: op://Vault/Item/token
        a2a:
          peers:
            - token: "${env:MY_SECRET_TOKEN}"
        """,
    )
    monkeypatch.setattr("sys.argv", ["hermes", "--version"])
    monkeypatch.setattr(_startup_fast, "container_mode_may_be_active", lambda: False)

    def _fake_check_for_updates(*, passive: bool = False):
        # Reproduce the _hold_refused_release -> _provider_for_home -> load_config_readonly path.
        load_config_readonly()
        return {"behind": 1, "updateAvailable": True}

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", _fake_check_for_updates)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        handled = _startup_fast.try_fast_version(["--version"])

    assert handled is True
    out = capsys.readouterr().out
    assert out.startswith("Hermes Agent ")
    assert _config_ref_warnings(caplog) == []

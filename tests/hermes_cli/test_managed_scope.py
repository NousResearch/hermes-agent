"""Unit tests for hermes_cli.managed_scope (resolver + loaders + key helpers)."""
import logging
import textwrap

import pytest

# ── Directory resolver ───────────────────────────────────────────────────────

def test_windows_has_no_default_managed_dir():
    """On Windows ``/etc/hermes`` is ``<drive>:\\etc\\hermes``, a folder any local account may
    create, so only an explicit ``HERMES_MANAGED_DIR`` names a managed scope there."""
    from pathlib import Path

    from hermes_cli.managed_scope import default_managed_dir

    assert default_managed_dir("win32") is None
    assert default_managed_dir("linux") == Path("/etc/hermes")
    assert default_managed_dir("darwin") == Path("/etc/hermes")


# ── Loaders + key helpers ────────────────────────────────────────────────────

def _write_managed(tmp_path, monkeypatch, *, config=None, env=None):
    from hermes_cli import managed_scope

    managed = tmp_path / "managed"
    managed.mkdir(exist_ok=True)
    if config is not None:
        (managed / "config.yaml").write_text(textwrap.dedent(config), encoding="utf-8")
    if env is not None:
        (managed / ".env").write_text(textwrap.dedent(env), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    return managed


@pytest.mark.platforms("windows")
def test_windows_resolver_reads_only_an_explicit_managed_dir(tmp_path, monkeypatch):
    from hermes_cli import managed_scope

    monkeypatch.setattr(managed_scope, "_under_pytest", lambda: False)  # the production default path
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    managed_scope.invalidate_managed_cache()
    assert managed_scope.get_managed_dir() is None
    assert managed_scope.load_managed_config(strict=True) == {}

    managed = _write_managed(tmp_path, monkeypatch, config="display:\n  skin: org\n")
    assert managed_scope.get_managed_dir() == managed
    assert managed_scope.load_managed_config(strict=True) == {"display": {"skin": "org"}}


def test_load_managed_env_and_is_env_managed(tmp_path, monkeypatch):
    from hermes_cli import managed_scope

    _write_managed(
        tmp_path, monkeypatch, env="OPENAI_API_BASE=https://org.example/v1\n"
    )
    assert managed_scope.load_managed_env() == {
        "OPENAI_API_BASE": "https://org.example/v1"
    }
    assert managed_scope.is_env_managed("OPENAI_API_BASE") is True
    assert managed_scope.is_env_managed("OTHER") is False


_SENTINEL = "hunter2-managed-sentinel"

_malformed_configs = pytest.mark.parametrize(
    "config, where",
    [
        (f"model: x\nldap_password: {_SENTINEL}: oops\n", "line 2"),
        (f"token: {_SENTINEL}-old\ntoken: {_SENTINEL}\n", "line 2"),
        (f"timeout: !!timestamp {_SENTINEL}\n", "line 1"),
        (f"port: !!int {_SENTINEL}\n", None),
    ],
    ids=["secret-on-bad-line", "duplicate-key", "bad-timestamp", "bad-int"],
)


@_malformed_configs
def test_malformed_managed_config_warns_without_its_contents(tmp_path, monkeypatch, caplog, config, where):
    from hermes_cli import managed_scope

    managed = _write_managed(tmp_path, monkeypatch, config=config)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.managed_scope"):
        assert managed_scope.load_managed_config() == {}

    warnings = [r.getMessage() for r in caplog.records if r.name == "hermes_cli.managed_scope"]
    assert len(warnings) == 1
    assert str(managed / "config.yaml") in warnings[0]
    assert "IGNORING" in warnings[0]
    assert "Error" in warnings[0]  # the class of the parse error
    if where:
        assert where in warnings[0]
    assert _SENTINEL not in warnings[0]


@_malformed_configs
def test_strict_read_of_a_malformed_managed_config_keeps_its_contents_out_of_the_log(
    tmp_path, monkeypatch, caplog, config, where):
    """The strict callers log the error with its traceback; the child-environment policy is one of them."""
    from terminal_backends import local_env_policy

    _write_managed(tmp_path, monkeypatch, config=config)
    with caplog.at_level(logging.WARNING):
        local_env_policy._managed_declared_key_env()

    assert "Traceback" in caplog.text
    assert "managed config.yaml: " in caplog.text
    if where:
        assert where in caplog.text
    assert _SENTINEL not in caplog.text


def test_strict_read_still_raises_an_os_error(tmp_path, monkeypatch):
    """Callers retry an unreadable file and treat any other error as malformed content."""
    from hermes_cli import managed_scope

    managed = _write_managed(tmp_path, monkeypatch)
    (managed / "config.yaml").mkdir()
    with pytest.raises(OSError):
        managed_scope.load_managed_config(strict=True)

"""Unit tests for hermes_cli.managed_scope (resolver + loaders + key helpers)."""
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


@pytest.mark.platforms("windows")
def test_windows_host_reads_no_default_managed_dir():
    from hermes_cli.managed_scope import default_managed_dir

    assert default_managed_dir() is None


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

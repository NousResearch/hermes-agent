"""Honcho's wizard must use the current PM dependency path."""

import builtins
from pathlib import Path

import pm
import pytest
from hermes_cli import memory_provider_migration
from plugins.memory.honcho import cli


def test_missing_sdk_prepares_provider_and_requests_restart(monkeypatch, capsys):
    original_import = builtins.__import__

    def without_honcho(name, *args, **kwargs):
        if name == "honcho":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    calls = []
    monkeypatch.setattr(builtins, "__import__", without_honcho)
    monkeypatch.setattr(cli, "_prompt", lambda *args, **kwargs: "y")
    monkeypatch.setattr(
        pm, "sync_venv",
        lambda *, explicit, plugins: calls.append((explicit, plugins)),
    )

    assert cli._ensure_sdk_installed() is False
    assert len(calls) == 1
    assert calls[0][0] is True
    assert calls[0][1].dirs == [cli.Path(cli.__file__).resolve().parent]
    assert "Restart Hermes" in capsys.readouterr().out


def test_declining_dependency_preparation_does_not_call_pm(monkeypatch):
    original_import = builtins.__import__

    def without_honcho(name, *args, **kwargs):
        if name == "honcho":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_honcho)
    monkeypatch.setattr(cli, "_prompt", lambda *args, **kwargs: "n")
    monkeypatch.setattr(
        pm, "sync_venv",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("unexpected install")),
    )

    assert cli._ensure_sdk_installed() is False


def test_dependency_preparation_reports_pm_install_failure(monkeypatch, capsys):
    original_import = builtins.__import__

    def without_honcho(name, *args, **kwargs):
        if name == "honcho":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    def fail_sync(**kwargs):
        raise pm.InstallError("honcho", "dependency preparation failed")

    monkeypatch.setattr(builtins, "__import__", without_honcho)
    monkeypatch.setattr(cli, "_prompt", lambda *args, **kwargs: "y")
    monkeypatch.setattr(pm, "sync_venv", fail_sync)

    assert cli._ensure_sdk_installed() is False
    assert "Cannot prepare Honcho dependencies" in capsys.readouterr().out


def test_unexpected_dependency_preparation_failure_is_not_hidden(monkeypatch):
    original_import = builtins.__import__

    def without_honcho(name, *args, **kwargs):
        if name == "honcho":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    class UnexpectedFailure(Exception):
        pass

    def fail_sync(**kwargs):
        raise UnexpectedFailure("unexpected failure")

    monkeypatch.setattr(builtins, "__import__", without_honcho)
    monkeypatch.setattr(cli, "_prompt", lambda *args, **kwargs: "y")
    monkeypatch.setattr(pm, "sync_venv", fail_sync)

    with pytest.raises(UnexpectedFailure):
        cli._ensure_sdk_installed()


def test_migration_seeds_utf8_bom_text_without_the_marker(tmp_path):
    source = tmp_path / "SOUL.md"
    source.write_text("Mémoire", encoding="utf-8-sig")
    captured = []

    class Manager:
        def seed_ai_identity(self, session, content, *, source):
            captured.append((session, content, source))
            return True

    cli._migrate_seed(Manager(), "test-session", [source])
    assert captured == [("test-session", "Mémoire", "SOUL.md")]


def test_update_keeps_bundled_honcho_without_catalog_install(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("memory:\n  provider: honcho\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calls = []

    result = memory_provider_migration.migrate_home(
        home, install=lambda name: calls.append(name), say=lambda message: None
    )

    assert result is None
    assert calls == []
    assert memory_provider_migration.provider_present("honcho", home)

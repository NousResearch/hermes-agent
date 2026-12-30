"""Each standalone config loader (gateway, TUI/desktop, cron) must honor managed scope.

These loaders build their own config dict instead of routing through
hermes_cli.config.load_config, so the managed overlay has to be wired into each.
This is the regression guard for the whole bug class (a managed display.skin was
silently ignored by the TUI; the same gap existed in the gateway and cron).
"""
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import managed_scope
from hermes_cli.config_backend import get_config_backend


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    import hermes_cli.config as cfg

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()
    return home, managed


def _seed(home, managed, *, user, mgd):
    (home / "config.yaml").write_text(textwrap.dedent(user), encoding="utf-8")
    (managed / "config.yaml").write_text(textwrap.dedent(mgd), encoding="utf-8")
    import hermes_cli.config as cfg

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()








def test_timezone_honors_managed(homes, monkeypatch):
    home, managed = homes
    # hermes_time checks an env override first; ensure it's unset so config wins.
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    monkeypatch.delenv("TZ", raising=False)
    _seed(home, managed, user="timezone: America/New_York\n", mgd="timezone: Asia/Tokyo\n")
    import hermes_time

    assert hermes_time._resolve_timezone_name() == "Asia/Tokyo"


@pytest.mark.parametrize("failure", ["directory", "file", "nonmapping", "tag"])
def test_managed_config_problem(homes, monkeypatch, failure):
    _, managed = homes
    path = managed / "config.yaml"
    path.write_text("!private_value data" if failure == "tag" else "[]", encoding="utf-8")
    stat = Path.stat

    def checked_stat(self, *args, **kwargs):
        if self == {"directory": managed, "file": path}.get(failure):
            raise PermissionError("access denied")
        return stat(self, *args, **kwargs)

    if failure == "directory":
        monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: None)
    monkeypatch.setattr(Path, "stat", checked_stat)
    message = managed_scope.managed_config_problem()
    assert str(path) in message and "private_value" not in message
    reason = {"nonmapping": "mapping", "tag": "YAML"}.get(failure, "access denied")
    assert reason in message


def test_managed_config_check_reuses_parse_and_respects_backend(homes, monkeypatch):
    _, managed = homes
    path = managed / "config.yaml"
    path.write_text("display: {}", encoding="utf-8")
    with patch.object(managed_scope, "fast_safe_load", wraps=managed_scope.fast_safe_load) as parse:
        assert managed_scope.load_managed_config() == {"display": {}}
        assert managed_scope.managed_config_problem() is None
        assert parse.call_count == 1
    path.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(get_config_backend(), "honors_managed_config", lambda: False)
    assert managed_scope.managed_config_problem() is None

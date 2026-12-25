"""Startup platform-plugin offers must never name a plugin the installer would refuse.

Regression: a catalog platform entry pinned to ``platforms: [windows]`` was offered on every
darwin gateway start that had the entry's env vars set, even though ``hermes plugins install``
refuses it on the spot ("Plugin 'x' is unavailable on darwin"). The offer path now applies the
installer's own platform check, so an unsupported entry is never named.

Platform vocabulary: catalog names normalize to sys.platform values via
``_PLATFORM_ALIASES`` (windows -> win32, macos -> darwin); ``os_family()`` returns sys.platform.
"""
from pathlib import Path
from types import SimpleNamespace

import hermes_cli.catalog_platforms as cp


def _entry(name, platforms, env=("ATHENA_TOKEN",)):
    return SimpleNamespace(
        name=name, title=name.title(), category="platform", platforms=platforms,
        capabilities=SimpleNamespace(requires_env=list(env)),
    )


def _home(tmp_path):
    return tmp_path / "home"


def test_platform_supported_matches_installer_check(monkeypatch):
    from hermes_platform.host import facts
    from hermes_cli.plugins_cmd_catalog import normalized_platforms

    monkeypatch.setattr(facts, "os_family", lambda: "darwin")
    assert normalized_platforms(["windows"]) == {"win32"}
    assert cp._platform_supported(_entry("win-only", ["windows"])) is False
    assert cp._platform_supported(_entry("mac-ok", ["macos"])) is True
    assert cp._platform_supported(_entry("everywhere", [])) is True


def _patch_pending(monkeypatch, host="darwin"):
    from hermes_platform.host import facts
    import hermes_cli.default_plugins as dp
    import hermes_cli.left_core_migration as lcm
    from hermes_cli.left_core_migration import homes
    import hermes_cli.plugin_identity as pi

    monkeypatch.setattr(facts, "os_family", lambda: host)
    monkeypatch.setattr(dp, "_installed_dir", lambda home, entry: None)
    monkeypatch.setattr(dp, "_recorded", lambda home, **kw: set())
    monkeypatch.setattr(dp, "fetch_allowed", lambda home: False)
    monkeypatch.setattr(lcm, "LEFT_CORE", [])
    monkeypatch.setattr(homes, "_plugins_listed", lambda *a, **k: (None, False))
    monkeypatch.setattr(pi, "plugin_identity", lambda *a, **k: a[0] if a else k["name"])
    monkeypatch.setattr(cp, "_configured", lambda entry, home: True)


def test_pending_entries_skips_unsupported_platform(monkeypatch, tmp_path):
    _patch_pending(monkeypatch, host="darwin")
    win_only = _entry("win-only", ["windows"])
    portable = _entry("portable", [])
    out = cp.pending_entries(_home(tmp_path), _catalog=[win_only, portable])
    assert [e.name for e in out] == ["portable"]


def test_pending_entries_keeps_supported_platform(monkeypatch, tmp_path):
    _patch_pending(monkeypatch, host="win32")
    win_only = _entry("win-only", ["windows"])
    out = cp.pending_entries(_home(tmp_path), _catalog=[win_only])
    assert [e.name for e in out] == ["win-only"]

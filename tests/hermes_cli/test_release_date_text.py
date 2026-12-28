"""Version labels use runtime provenance instead of the frozen legacy date."""

from datetime import UTC, datetime
from types import SimpleNamespace

import hermes_cli


def test_release_date_text_uses_commit_date(monkeypatch):
    from hermes_cli.version_info import release_date_text

    info = SimpleNamespace(
        commit_date=int(datetime(2026, 12, 12, 12, 0, tzinfo=UTC).timestamp())
    )
    monkeypatch.setattr("hermes_cli.version_info.get_version_info", lambda: info)
    monkeypatch.setattr(hermes_cli, "__release_date__", "2026.9.24")

    assert release_date_text() == "2026.12.12"


def test_release_date_text_falls_back_without_commit_date(monkeypatch):
    from hermes_cli.version_info import release_date_text

    monkeypatch.setattr("hermes_cli.version_info.get_version_info", lambda: SimpleNamespace(commit_date=None))
    monkeypatch.setattr(hermes_cli, "__release_date__", "2026.9.24")

    assert release_date_text() == "2026.9.24"


def test_banner_uses_runtime_release_date(monkeypatch):
    from hermes_cli import banner
    from hermes_cli.version_info import VersionInfo

    info = VersionInfo(
        "1.0.3",
        "1.0.3+4.gabcdef0",
        4,
        "a" * 40,
        "main",
        "git",
        False,
        int(datetime(2026, 12, 12, 12, 0, tzinfo=UTC).timestamp()),
    )
    monkeypatch.setattr("hermes_cli.version_info.get_version_info", lambda: info)
    monkeypatch.setattr(banner, "get_version_info", lambda: info)
    monkeypatch.setattr("hermes_cli.steward.read_install_stamp", lambda _root: {})
    monkeypatch.setattr("hermes_cli.update_channel.read_channel_config", dict)
    monkeypatch.setattr("hermes_cli.update_channel.resolve_update_channel", lambda *_args: "main")
    monkeypatch.setattr(banner, "get_git_banner_state", lambda _root=None: None)
    monkeypatch.setattr(hermes_cli, "__release_date__", "2026.9.24")

    assert "Hermes Agent v1.0.3+4.gabcdef0 (2026.12.12)" in banner.format_banner_version_label()

"""Runtime identity contract for TUI gateway machine protocol fields."""

from types import SimpleNamespace

import hermes_cli
from tui_gateway import server

# 2026-12-02T04:20:31Z — the commit date an install stamp carries for a real release.
COMMIT_DATE = 1796185231


def test_session_info_advertises_base_version_and_release_date(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: SimpleNamespace(
            base_version="1.2.3", derived_version="1.2.3+4.gabcdef0", commit_date=COMMIT_DATE),
    )
    # The hand-edited literal must not win while the checkout knows its commit date.
    monkeypatch.setattr(hermes_cli, "__release_date__", "2026.9.23")

    info = server._session_info(None, {})

    assert info["version"] == "1.2.3"
    assert info["release_date"] == "2026.12.2"


def test_release_date_label_falls_back_to_the_literal_without_provenance(monkeypatch):
    from hermes_cli.version_info import release_date_label

    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: SimpleNamespace(base_version="1.2.3", derived_version="1.2.3", commit_date=None),
    )
    monkeypatch.setattr(hermes_cli, "__release_date__", "2026.9.23")

    assert release_date_label() == "2026.9.23"

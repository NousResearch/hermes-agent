"""Tests for repeatable ``--exclude-source`` on ``hermes sessions list`` and ``browse``.

Exercises the real production parser (``build_sessions_parser``) and real persistence-backed
``SurfaceLabelReader`` / SQLite listing path end to end: default automated-source exclusions,
repeated ``--exclude-source``, ``--all``, ``--source`` interaction, local-created surface
expansion/inversion, and pre-``created_source`` read-only stores.
"""

from __future__ import annotations

import argparse
import pytest

from hermes_cli import sessions_cmd
from hermes_cli.gateway_session_store import SurfaceLabelReader
from hermes_cli.subcommands.sessions import build_sessions_parser
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_sessions_parser(subparsers, cmd_sessions=sessions_cmd.cmd_sessions)
    return parser.parse_args(["sessions", *argv])


@pytest.fixture
def seeded_home(tmp_path, monkeypatch):
    msg = {"role": "user", "content": "hello"}
    with open_persistence(profile_scope(home=tmp_path)) as store:
        # Visible human conversations across platforms and local-created surfaces
        for sid, src, title in [
            ("tg-1", "telegram", "Telegram chat"),
            ("dc-1", "discord", "Discord chat"),
            ("direct-cli", "cli", "Direct CLI"),
            ("local-cli", "local", "Local CLI"),
            ("local-desktop", "local", "Local Desktop"),
            ("direct-gui", "gui", "Direct GUI"),
            ("local-tui", "local", "Local TUI"),
            ("local-null", "local", "Local Unlabelled"),
            ("local-unknown", "local", "Local Unknown"),
        ]:
            seed_session(store, sid, src, title=title)
            seed_messages(store, sid, msg)

        # Six default-hidden automated sources (with messages) + one empty human row
        for sid, src in [
            ("auto-cron", "cron"),
            ("auto-webhook", "webhook"),
            ("auto-push", "push"),
            ("auto-kanban", "kanban"),
            ("auto-tool", "tool"),
            ("auto-oneshot", "oneshot"),
        ]:
            seed_session(store, sid, src, title=f"Auto {src}")
            seed_messages(store, sid, msg)
        seed_session(store, "empty-cli", "cli", title="Empty CLI")

        raw_holder(store)._execute_write(lambda conn: (
            conn.execute("UPDATE sessions SET created_source='cli' WHERE id='local-cli'"),
            conn.execute("UPDATE sessions SET created_source='desktop' WHERE id='local-desktop'"),
            conn.execute("UPDATE sessions SET created_source='tui' WHERE id='local-tui'"),
            conn.execute("UPDATE sessions SET created_source=NULL WHERE id='local-null'"),
            conn.execute("UPDATE sessions SET created_source='unknown' WHERE id='local-unknown'"),
        ))

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _run_ids(seeded_home, monkeypatch, capsys, action: str, flags: list[str]) -> set[str]:
    """Run ``sessions list`` or ``sessions browse`` through the real parser and persistence store."""
    args = _parse([action, *flags])
    if action == "list":
        sessions_cmd.cmd_sessions(args)
        out = capsys.readouterr().out
        if "No sessions found." in out:
            return set()
        return {line.split()[-1] for line in out.splitlines()[2:] if line.strip()}

    captured: list[dict] = []

    def fake_picker(sessions, store=None):
        captured.extend(sessions)

    monkeypatch.setattr(sessions_cmd, "_session_browse_picker", fake_picker)
    sessions_cmd.cmd_sessions(args)
    capsys.readouterr()
    return {row["id"] for row in captured}


_HUMAN_IDS = {
    "tg-1", "dc-1", "direct-cli", "local-cli", "local-desktop",
    "direct-gui", "local-tui", "local-null", "local-unknown",
}
_AUTOMATED_IDS = {
    "auto-cron", "auto-webhook", "auto-push", "auto-kanban", "auto-tool", "auto-oneshot",
}


class TestProductionParserRegistration:
    @pytest.mark.parametrize("action", ["list", "browse"])
    def test_exclude_source_is_registered_and_repeatable(self, action):
        assert _parse([action]).exclude_source is None
        assert _parse([action, "--exclude-source", "telegram"]).exclude_source == ["telegram"]
        assert _parse(
            [action, "--exclude-source", "telegram", "--exclude-source", "discord"]
        ).exclude_source == ["telegram", "discord"]


@pytest.mark.parametrize("action", ["list", "browse"])
class TestExcludeSourceEndToEnd:
    def test_default_hides_all_six_automated_sources_and_empty_rows(self, seeded_home, monkeypatch, capsys, action):
        ids = _run_ids(seeded_home, monkeypatch, capsys, action, [])
        assert ids == _HUMAN_IDS

    def test_repeated_exclude_source_stacks_on_defaults(self, seeded_home, monkeypatch, capsys, action):
        ids = _run_ids(
            seeded_home, monkeypatch, capsys, action,
            ["--exclude-source", "telegram", "--exclude-source", "discord"],
        )
        assert ids == _HUMAN_IDS - {"tg-1", "dc-1"}

    def test_excluding_default_hidden_source_is_idempotent(self, seeded_home, monkeypatch, capsys, action):
        ids = _run_ids(
            seeded_home, monkeypatch, capsys, action,
            ["--exclude-source", "cron", "--exclude-source", "tool"],
        )
        assert ids == _HUMAN_IDS

    def test_all_with_exclude_source_shows_other_automated_and_empty_rows(
        self, seeded_home, monkeypatch, capsys, action
    ):
        ids = _run_ids(
            seeded_home, monkeypatch, capsys, action,
            ["--all", "--exclude-source", "cron", "--exclude-source", "telegram"],
        )
        assert ids == (_HUMAN_IDS | _AUTOMATED_IDS | {"empty-cli"}) - {"auto-cron", "tg-1"}

    def test_exclude_cli_inverts_source_cli_including_local_created_rows(
        self, seeded_home, monkeypatch, capsys, action
    ):
        selected = _run_ids(seeded_home, monkeypatch, capsys, action, ["--source", "cli"])
        assert selected == {"direct-cli", "local-cli", "empty-cli"}

        excluded = _run_ids(seeded_home, monkeypatch, capsys, action, ["--exclude-source", "cli"])
        assert excluded == _HUMAN_IDS - {"direct-cli", "local-cli"}
        # Non-cli local rows (including NULL and 'unknown' created_source) stay visible.
        assert {"local-desktop", "local-tui", "local-null", "local-unknown"} <= excluded

        # Selecting cli and excluding cli cancels out cleanly.
        assert _run_ids(
            seeded_home, monkeypatch, capsys, action, ["--source", "cli", "--exclude-source", "cli"]
        ) == set()

    def test_exclude_desktop_expands_gui_surface_group(self, seeded_home, monkeypatch, capsys, action):
        selected = _run_ids(seeded_home, monkeypatch, capsys, action, ["--source", "desktop"])
        assert selected == {"local-desktop", "direct-gui"}

        excluded = _run_ids(seeded_home, monkeypatch, capsys, action, ["--exclude-source", "desktop"])
        assert excluded == _HUMAN_IDS - {"local-desktop", "direct-gui"}

        assert _run_ids(
            seeded_home, monkeypatch, capsys, action, ["--source", "desktop", "--exclude-source", "gui"]
        ) == set()

    def test_source_local_with_exclude_surface_keeps_other_local_rows(
        self, seeded_home, monkeypatch, capsys, action
    ):
        ids = _run_ids(
            seeded_home, monkeypatch, capsys, action,
            ["--source", "local", "--exclude-source", "cli"],
        )
        assert ids == {"local-desktop", "local-tui", "local-null", "local-unknown"}

    def test_exclude_local_hides_all_local_rows(self, seeded_home, monkeypatch, capsys, action):
        ids = _run_ids(seeded_home, monkeypatch, capsys, action, ["--exclude-source", "local"])
        assert ids == {"tg-1", "dc-1", "direct-cli", "direct-gui"}


def test_surface_reader_count_matches_list_for_surface_exclusions(seeded_home):
    with open_persistence_reader(seeded_home / "state.db") as store:
        reader = SurfaceLabelReader(store)
        listed = reader.list_sessions_rich(
            exclude_sources=["cron", "webhook", "push", "kanban", "tool", "oneshot", "cli"],
            min_message_count=1,
            limit=50,
        )
        count = reader.session_count(
            exclude_sources=["cron", "webhook", "push", "kanban", "tool", "oneshot", "cli"],
            min_message_count=1,
            exclude_children=True,
            include_hidden=False,
        )
        assert {r["id"] for r in listed} == _HUMAN_IDS - {"direct-cli", "local-cli"}
        assert count == len(listed)


def test_exclude_source_on_legacy_read_only_store_without_created_source_column(tmp_path):
    """A pre-created_source read-only store still honors --exclude-source without SQL errors."""
    msg = {"role": "user", "content": "hi"}
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        for sid, src in [("legacy-cli", "cli"), ("legacy-tg", "telegram")]:
            seed_session(writer, sid, src, title=sid)
            seed_messages(writer, sid, msg)
        raw_holder(writer)._execute_write(lambda conn: (
            conn.execute("DROP INDEX IF EXISTS idx_sessions_local_created_started"),
            conn.execute("ALTER TABLE sessions DROP COLUMN created_source"),
        ))
    with open_persistence_reader(tmp_path / "state.db") as store:
        rows = SurfaceLabelReader(store).list_sessions_rich(exclude_sources=["cli"], limit=20)
        assert [r["id"] for r in rows] == ["legacy-tg"]

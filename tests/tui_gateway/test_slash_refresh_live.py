"""/refresh on the local gateway (the Desktop app's own in-process session server).

``slash.exec`` answers it from the live session instead of the slash worker: the worker is a
private classic CLI, whose ``gateway_only`` registry entry ends in the "messaging only" line
(hermes_cli/cli_unknown_command.messaging_only_line). The live answer records the same
``state_meta`` epoch row the CLI verb and the shared gateway's handler record, on the session's
own profile store, and the session's next turn rebuilds its prompt once.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from tui_gateway import server

HINT = "hermes sessions refresh-prompts"


class _FakeSessionsRepo:
    def __init__(self) -> None:
        self.requests: list[str | None] = []

    def resolve_id(self, prefix: str):
        if prefix.startswith("r"):
            return "sess-root"  # an ended root with a compression child
        return None

    def get(self, session_id: str):
        return SimpleNamespace(system_prompt="stored prompt")

    def request_prompt_refresh(self, session_id):
        self.requests.append(session_id)
        return len(self.requests)

    def count_with_stored_prompt(self) -> int:
        return 1


class _FakeLineage:
    def tip(self, session_id: str):
        return "sess-tip" if session_id == "sess-root" else None


@pytest.fixture
def live(monkeypatch):
    """A live session dict plus the fake store the formatter reaches through server's globals."""
    persistence = SimpleNamespace(sessions=_FakeSessionsRepo(), lineage=_FakeLineage())
    monkeypatch.setattr(server, "_session_db", lambda session: contextlib.nullcontext(object()))
    monkeypatch.setattr(server, "_persistence_for", lambda db: contextlib.nullcontext(persistence))
    monkeypatch.setattr(server, "_session_profile_runtime_scope",
                        lambda session, **kw: contextlib.nullcontext())
    session = {"session_key": "sess-live", "profile_home": None}
    return session, persistence


def test_refresh_all_is_refused_with_the_hint_instead_of_a_worker_line(live):
    """The destructive confirm is a messaging-chat mechanism, and the worker would answer
    "messaging only" — neither is the truth on this surface, so the refusal says where it runs."""
    session, persistence = live
    for arg in ("all", "--all", " ALL "):
        out = server._live_slash_command_output("sid", session, "refresh", arg)
        assert HINT in out, out
    assert persistence.sessions.requests == []  # refused, not queued
    assert HINT in server._live_slash_command_output("sid", None, "refresh", "all")


def test_bare_refresh_queues_the_epoch_for_the_live_session(live):
    session, persistence = live
    out = server._live_slash_command_output("sid", session, "refresh", "")
    assert "sess-live" in out and "Refresh requested" in out, out
    assert "next turn" in out, out
    assert persistence.sessions.requests == ["sess-live"]


def test_prefix_refresh_redirects_to_the_compression_tip_and_rejects_a_miss(live):
    session, persistence = live
    out = server._live_slash_command_output("sid", session, "refresh", "r111")
    assert "sess-tip" in out, out
    assert persistence.sessions.requests[-1] == "sess-tip"
    miss = server._live_slash_command_output("sid", session, "refresh", "zzz-99")
    assert "zzz-99" in miss, miss
    assert persistence.sessions.requests == ["sess-tip"]  # the miss queued nothing


def test_refresh_while_the_session_runs_is_refused_with_the_busy_text(live):
    """Busy means busy on this surface too: every form waits for the turn, and the epoch is not queued."""
    from agent.i18n import t

    session, persistence = live
    session["running"] = True
    for arg in ("", "r111", "all", "--all"):
        out = server._live_slash_command_output("sid", session, "refresh", arg)
        assert out == t("gateway.busy.slash_rejected", command="refresh"), (arg, out)
        assert HINT not in out, (arg, out)
    assert persistence.sessions.requests == []


def test_refresh_is_listed_for_the_live_surface_not_the_worker():
    """A registry name the live surface answers must not be handed to the slash worker first."""
    assert "refresh" in server._LIVE_SLASH_OUTPUT

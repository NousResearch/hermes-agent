"""`hermes sessions file`: an approved filing plan never overwrites a chat another client changed.

The plan is previewed read-only, then applied and undone through the real session owner
(``SessionAuthority`` behind a websocket, as the CLI reaches the gateway), so the revision fence
under test is the owner's own, not a client-side compare.
"""
import argparse
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _parser():
    from hermes_cli import sessions_cmd
    from hermes_cli.subcommands.sessions import build_sessions_parser
    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=sessions_cmd.cmd_sessions)
    return parser


def _row(db, session_id):
    record = db.sessions.get(session_id)
    return record.title, record.project_id, record.archived


@pytest.mark.asyncio
async def test_filing_moves_only_unchanged_chats_and_undo_keeps_later_edits(monkeypatch, capsys):
    from websockets.asyncio.server import serve

    from hermes_cli import projects_db
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    db = storage_handle(home)
    for sid, title in (("chat-a", "notes a"), ("chat-b", "notes b"), ("chat-c", "notes c")):
        seed_session(db, sid, "cli", title=title)
    seed_session(db, "chat-other", "cli", title="other profile's chat", profile_name="work")
    with projects_db.connect_closing() as conn:
        acme = projects_db.create_project(conn, name="Acme launch")
    plan = home / "plan.json"
    plan.write_text(json.dumps({"changes": [
        {"session": sid, "title": f"Acme: {sid}", "project": "acme launch", "archived": sid == "chat-c"}
        for sid in ("chat-a", "chat-b", "chat-c", "chat-other", "missing")]}))

    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned", instance_id="current",
                                 epoch=db.runtime.begin_epoch(instance_id="current"), persistence=db)
    # The CLI's connection is the machine owner's native local transport, as `connect_gateway` mints it.
    owner = AuthorityConnection(authority, object(), {"provider": "local", "user_id": "native",
                                                      "profile_id": "owned", "instance_id": "current"})

    async def peer(ws):
        async for raw in ws:
            request = json.loads(raw)
            await ws.send(json.dumps({"jsonrpc": "2.0", **await owner.dispatch(request)}))

    async def other_client_renames(sid, title):
        reply = await owner.dispatch({"id": 0, "method": "session.mutate", "params": {
            "session_id": sid, "request_id": f"elsewhere-{title}", "operation": "rename",
            "expected_revision": db.sessions.get(sid).runtime_revision, "payload": {"title": title}}})
        assert "result" in reply, reply

    parser = _parser()

    def run(*argv):
        args = parser.parse_args(["sessions", "file", *argv])
        return args.func(args)

    try:
        async with serve(peer, "127.0.0.1", 0) as server:
            monkeypatch.setenv("HERMES_TUI_GATEWAY_URL", f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}")
            assert await asyncio.to_thread(run, "preview", str(plan), "--json") == 0
            draft = json.loads(capsys.readouterr().out)
            assert [c["session_id"] for c in draft["changes"]] == ["chat-a", "chat-b", "chat-c"]
            assert {i["session"]: i["reason"] for i in draft["left_out"]} == {
                "chat-other": "belongs to another profile", "missing": "no such chat in this profile"}
            # Preview wrote nothing to any chat.
            assert _row(db, "chat-a") == ("notes a", None, False)

            await other_client_renames("chat-b", "renamed in another window")
            monkeypatch.setattr("sys.stdin.isatty", lambda: False)
            assert await asyncio.to_thread(run, "apply", draft["id"]) == 2  # no --yes off a terminal: refused
            assert _row(db, "chat-a") == ("notes a", None, False)
            assert await asyncio.to_thread(run, "apply", draft["id"], "--yes") == 1
            out = capsys.readouterr().out
            assert "chat-b  skipped: changed or used since preview" in out
            assert _row(db, "chat-a") == ("Acme: chat-a", acme, False)
            assert _row(db, "chat-b") == ("renamed in another window", None, False)
            assert _row(db, "chat-c") == ("Acme: chat-c", acme, True)

            # The classic `hermes sessions rename` writes the row directly, without the owner's revision.
            db.sessions.set_title("chat-c", "edited after filing")
            assert await asyncio.to_thread(run, "undo", draft["id"], "--yes") == 0
            out = capsys.readouterr().out
            assert "chat-a  restored" in out and "chat-c  kept: changed or used after filing" in out
            assert _row(db, "chat-a") == ("notes a", None, False)
            assert _row(db, "chat-b") == ("renamed in another window", None, False)
            assert _row(db, "chat-c") == ("edited after filing", acme, True)
    finally:
        await owner.close()


def test_a_draft_edited_after_preview_is_refused(capsys):
    """Approving an id approves that exact diff: a draft changed on disk afterwards no longer matches it."""
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    home = get_hermes_home()
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "chat-a", "cli", title="notes a")
    plan = home / "plan.json"
    plan.write_text(json.dumps({"changes": [{"session": "chat-a", "archived": True}]}))
    parser = _parser()
    args = parser.parse_args(["sessions", "file", "preview", str(plan), "--json"])
    assert args.func(args) == 0
    plan_id = json.loads(capsys.readouterr().out)["id"]
    path = home / "session_filing" / f"{plan_id}.json"
    draft = json.loads(path.read_text())
    draft["changes"][0]["after"] = {"title": "something never shown"}
    path.write_text(json.dumps(draft))
    args = parser.parse_args(["sessions", "file", "apply", plan_id, "--yes"])
    assert args.func(args) == 1
    assert "edited after preview" in capsys.readouterr().err

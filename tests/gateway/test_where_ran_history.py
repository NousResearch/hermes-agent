"""``/usage``'s where-ran receipt is checked against the whole stored history and shows failed-only sessions.

A compaction archives the turns it summarizes, and the receipt used to read only the live rows: work run
before a restart and then compacted away vanished, so the verdict could read "nothing ran" (or local-only)
while cloud turns sat in the archive. Rows Hermes writes itself (the summary, a failed-turn boundary) are
not model work and never count. And a session whose every attempt failed printed no receipt at all.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from agent import where_ran


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def test_receipt_counts_compacted_away_turns_and_never_hermes_rows(db):
    from gateway.session_usage import where_ran as where_ran_rpc
    from persistence.conversation.messages import NewMessage
    from session_rules.turns import SUMMARY_PREFIX
    from tests.fixtures.storage_seed import seed_messages, seed_session

    sid = f"s-{uuid.uuid4().hex}"
    seed_session(db, sid, "cli")
    # Two model replies and one tool result ran before this process (a restart), then a turn failed.
    seed_messages(db, sid,
                  {"role": "user", "content": "list files"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
                  {"role": "tool", "content": "a.txt", "tool_call_id": "c1"},
                  {"role": "assistant", "content": "a.txt is there"},
                  {"role": "user", "content": "again"},
                  {"role": "assistant", "content": "That turn failed.", "display_kind": "failed_turn"})
    summary = {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Goal\nlist files", "_compressed_summary": True}
    db.messages.compact(sid, [NewMessage.from_live(summary), NewMessage.from_live({"role": "user", "content": "go"})])

    connection = SimpleNamespace(actor=None, authority=SimpleNamespace(
        resolve=lambda *_a: asyncio.sleep(0), agent=lambda _ref: None, persistence=db))
    answer = asyncio.run(where_ran_rpc(connection, SimpleNamespace(session_id=sid), {}))

    # Nothing was observed in this process: every stored model reply and tool result is unrecorded.
    assert answer["verdict"] == "unknown"
    text = "\n".join(answer["lines"])
    assert where_ran.t("where_ran.unrecorded_model", count=2) in text
    assert where_ran.t("where_ran.unrecorded_tools", count=1) in text


def test_cli_usage_shows_a_failed_only_receipt(capsys, monkeypatch):
    from cli import HermesCLI

    sid = f"s-{uuid.uuid4().hex}"
    where_ran.note_model_call(sid, kind="planner", model="m", base_url="https://api.example.com/v1", ok=False)
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.session_id, cli_obj._session_db, cli_obj.conversation_history = sid, None, [
        {"role": "user", "content": "hi"}]
    cli_obj.agent = SimpleNamespace(session_api_calls=0, session_id=sid)
    monkeypatch.setattr(HermesCLI, "_print_usage_account_blocks", lambda self: False)

    cli_obj._show_usage()

    out = capsys.readouterr().out
    assert where_ran.t("cli.usage.no_api_calls") in out
    assert where_ran.t("where_ran.header") in out and where_ran.t("where_ran.failed", count=1) in out
    assert where_ran.t("where_ran.verdict_cloud") in out


def test_classic_usage_keeps_limits_when_gateway_receipt_is_malformed(monkeypatch, capsys):
    from cli import HermesCLI
    from hermes_cli import gateway_side

    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "usage-test"
    cli.agent = SimpleNamespace(session_api_calls=0)
    monkeypatch.setattr(HermesCLI, "_print_usage_account_blocks", lambda self: print("plan limits") or True)
    gateway = SimpleNamespace()
    monkeypatch.setattr(gateway_side, "connection_for", lambda cli: gateway)
    for answer in (None, {"lines": "bad"}, {"lines": ["partial", 0]}, ["bad"], {"lines": ["valid"]}):
        gateway.call = lambda *args, reply=answer, **kwargs: reply
        cli._show_usage()
        out = capsys.readouterr().out
        if answer == {"lines": ["valid"]}:
            assert "valid" in out and out.endswith("plan limits\n")
        else:
            assert out == "plan limits\n"

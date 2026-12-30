"""--title on the chat parser: an opt-in creation title that rides session.create's title param."""
import argparse

import pytest


def test_title_flag_parses_next_to_source():
    from hermes_cli._parser import build_top_level_parser

    parser = build_top_level_parser()[0]
    args = parser.parse_args(["chat", "--title", "mission demo — executor cycle 3"])
    assert args.title == "mission demo — executor cycle 3"
    assert args.source is None
    assert parser.parse_args(["chat"]).title is None


def test_title_is_not_a_launch_policy_flag():
    from hermes_cli import gateway_chat

    assert "title" not in gateway_chat._POLICY
    assert gateway_chat._requested_policy(argparse.Namespace(title="t")) == {}


def test_title_is_refused_on_resume_or_continue():
    from hermes_cli import gateway_chat

    for extra in ({"resume": "stored"}, {"continue_last": "name"}, {"continue_last": True}):
        with pytest.raises(gateway_chat.GatewayClientError, match="new session only"):
            gateway_chat.validate_options(argparse.Namespace(title="t", query="q", **extra))
    gateway_chat.validate_options(argparse.Namespace(title="t", query="q"))


@pytest.mark.asyncio
async def test_title_flag_rides_session_create_and_no_flag_stays_untitled(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager
    from hermes_cli import gateway_chat
    from hermes_cli.gateway_chat_view import GatewayChatView

    calls = []

    class Peer:
        async def rpc(self, method, **params):
            calls.append((method, params))
            if method == "runtime.describe":
                return {"session_create": {"sources": ["cli", "oneshot"], "parameters": [
                    "cwd", "request_id", "source", "title"]}}
            return {"stored_session_id": "stored"}

    @asynccontextmanager
    async def connected(**_kw):
        yield Peer()

    async def rendered(self, query, *, oneshot):
        return 0

    monkeypatch.setattr(gateway_chat, "connect_gateway", connected)
    monkeypatch.setattr(GatewayChatView, "run", rendered)
    monkeypatch.chdir(tmp_path)

    args = argparse.Namespace(query="q", quiet=True, title="mission demo — executor cycle 3")
    assert await gateway_chat.run_gateway_chat(args) == 0
    create = calls[1][1]
    assert create["title"] == "mission demo — executor cycle 3"
    assert create["source"] == "oneshot"

    calls.clear()
    assert await gateway_chat.run_gateway_chat(argparse.Namespace(query="q", quiet=True)) == 0
    assert "title" not in calls[1][1], "a session created without --title stays untitled"

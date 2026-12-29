"""Tests for MSC4391 bot-command advertising in the Matrix adapter.

A client that implements MSC4391 (Sable) shows a command picker from
``org.matrix.msc4391.command_description`` state events and sends the picked command as a
``org.matrix.msc4391.command`` content block. These tests pin the state-event shape, the
diff-only publishing, and the inbound rewrite onto Hermes' ``/command`` text.
"""

import asyncio
import base64
import hashlib

import pytest

from plugins.platforms.matrix import adapter_commands
from plugins.platforms.matrix.adapter import _normalize_matrix_command_text


class FakeStateEvent:
    def __init__(self, type, sender, state_key, content):
        self.type = type
        self.sender = sender
        self.state_key = state_key
        self.content = content


class FakeClient:
    """Records state sends; serves a canned room state."""

    def __init__(self, state=None, fail_rooms=()):
        self.state = list(state or [])
        self.fail_rooms = set(fail_rooms)
        self.sent = []
        self.get_state_calls = []

    async def get_state(self, room_id):
        self.get_state_calls.append(str(room_id))
        if str(room_id) in self.fail_rooms:
            raise RuntimeError("forbidden")
        return self.state

    async def send_state_event(self, room_id, event_type, content, state_key=""):
        self.sent.append((str(room_id), str(event_type), state_key, content))
        return "$evt"


@pytest.fixture(autouse=True)
def _no_pace(monkeypatch):
    monkeypatch.setattr(adapter_commands, "_SEND_PACE_SECONDS", 0)


class TestStateKey:
    def test_padded_base64_sha256_of_command_plus_mxid(self):
        expected = base64.b64encode(
            hashlib.sha256(b"model@hermes:bannert.dev").digest()
        ).decode("ascii")
        key = adapter_commands.command_state_key("model", "@hermes:bannert.dev")
        assert key == expected
        assert key.endswith("=") or len(key) % 4 == 0
        assert key != adapter_commands.command_state_key("model", "@other:bannert.dev")


class TestCommandContents:
    def test_gateway_commands_carry_description_aliases_and_tail_parameter(self):
        contents = adapter_commands.build_command_contents()
        model = contents["model"]
        assert model["command"] == "model"
        assert model["description"]["m.text"][0]["body"]
        assert model["parameters"][0]["key"] == adapter_commands.TAIL_PARAMETER
        assert model["parameters"][0]["optional"] is True
        assert model["parameters"][0]["schema"] == {"schema_type": "primitive", "type": "string"}
        assert model["fi.mau.tail_parameter"] == adapter_commands.TAIL_PARAMETER
        assert "reset" in contents["new"]["aliases"]

    def test_cli_only_and_internal_commands_are_not_advertised(self):
        contents = adapter_commands.build_command_contents()
        assert "clear" not in contents  # cli_only, no gateway gate
        assert "start" not in contents  # internal ack
        assert "help" in contents

    def test_commands_without_args_hint_have_no_parameters(self):
        contents = adapter_commands.build_command_contents()
        assert "parameters" not in contents["stop"]
        assert "fi.mau.tail_parameter" not in contents["stop"]

    def test_skill_commands_are_included(self, monkeypatch):
        monkeypatch.setattr(
            adapter_commands, "_skill_command_entries",
            lambda: [("arxiv", "Search arXiv for papers"), ("model", "duplicate ignored")],
        )
        contents = adapter_commands.build_command_contents()
        assert contents["arxiv"]["command"] == "arxiv"
        assert contents["arxiv"]["description"]["m.text"][0]["body"] == "Search arXiv for papers"
        # A skill colliding with a core command never replaces the core entry.
        assert contents["model"]["description"]["m.text"][0]["body"] != "duplicate ignored"


class TestSyncRoomCommands:
    def test_publishes_only_missing_or_changed_and_clears_stale(self):
        mxid = "@hermes:bannert.dev"
        desired = adapter_commands.desired_state(
            {"model": {"command": "model", "description": {"m.text": [{"body": "d"}]}},
             "new": {"command": "new", "description": {"m.text": [{"body": "n"}]}}},
            mxid,
        )
        keys = list(desired)
        state = [
            FakeStateEvent(adapter_commands.COMMAND_DESCRIPTION_EVENT, mxid, keys[0], desired[keys[0]]),
            FakeStateEvent(adapter_commands.COMMAND_DESCRIPTION_EVENT, mxid, "stale-key", {"command": "old"}),
            FakeStateEvent(adapter_commands.COMMAND_DESCRIPTION_EVENT, "@someone:else", "foreign", {"command": "x"}),
            FakeStateEvent("m.room.name", mxid, "", {"name": "Hermes"}),
        ]
        client = FakeClient(state=state)

        sent, cleared = asyncio.run(
            adapter_commands.sync_room_commands(client, "!room:x", mxid, desired)
        )

        assert (sent, cleared) == (1, 1)
        by_key = {entry[2]: entry for entry in client.sent}
        assert set(by_key) == {keys[1], "stale-key"}
        assert by_key[keys[1]][1] == adapter_commands.COMMAND_DESCRIPTION_EVENT
        assert by_key[keys[1]][3] == desired[keys[1]]
        assert by_key["stale-key"][3] == {}  # empty content hides the command in clients
        assert all(entry[0] == "!room:x" for entry in client.sent)

    def test_up_to_date_room_sends_nothing(self):
        mxid = "@hermes:bannert.dev"
        desired = adapter_commands.desired_state(
            {"model": {"command": "model", "description": {"m.text": [{"body": "d"}]}}}, mxid)
        key = next(iter(desired))
        state = [FakeStateEvent(adapter_commands.COMMAND_DESCRIPTION_EVENT, mxid, key, desired[key])]
        client = FakeClient(state=state)

        assert asyncio.run(adapter_commands.sync_room_commands(client, "!room:x", mxid, desired)) == (0, 0)
        assert client.sent == []

    def test_publish_skips_a_failing_room_and_continues(self, monkeypatch):
        monkeypatch.setattr(adapter_commands, "build_command_contents", lambda: {
            "model": {"command": "model", "description": {"m.text": [{"body": "d"}]}}})

        class Adapter:
            _client = FakeClient(fail_rooms={"!bad:x"})
            _user_id = "@hermes:bannert.dev"
            _joined_rooms = {"!bad:x", "!good:x"}

        asyncio.run(adapter_commands.publish_bot_commands(Adapter()))
        assert [entry[0] for entry in Adapter._client.sent] == ["!good:x"]


class TestNormalizeBotCommand:
    def test_keeps_client_body_when_it_names_the_same_command(self):
        content = {
            "body": "/model deepseek --global",
            "org.matrix.msc4391.command": {"command": "model", "arguments": {"args": "deepseek --global"}},
        }
        assert adapter_commands.normalize_bot_command(content, content["body"]) == content["body"]

    def test_rebuilds_body_from_block_when_body_is_missing(self):
        content = {
            "body": "",
            "org.matrix.msc4391.command": {"command": "model", "arguments": {"args": "deepseek"}},
        }
        assert adapter_commands.normalize_bot_command(content, "") == "/model deepseek"

    def test_alias_in_block_resolves_to_canonical_command(self):
        content = {
            "body": "",
            "org.matrix.msc4391.command": {"command": "reset", "arguments": {}},
        }
        assert adapter_commands.normalize_bot_command(content, "") == "/reset"

    def test_stable_field_name_is_accepted(self):
        content = {"body": "", "m.bot.command": {"command": "new", "arguments": {"args": "work"}}}
        assert adapter_commands.normalize_bot_command(content, "") == "/new work"

    def test_unknown_command_passes_through(self):
        content = {"body": "/notathing x", "org.matrix.msc4391.command": {"command": "notathing", "arguments": {}}}
        assert adapter_commands.normalize_bot_command(content, "/notathing x") == "/notathing x"

    def test_no_block_leaves_body_untouched(self):
        assert adapter_commands.normalize_bot_command({"body": "hello"}, "hello") == "hello"


class TestInboundIntegration:
    def test_msc4391_block_becomes_hermes_command_text(self):
        content = {
            "body": "/model foo",
            "msgtype": "m.text",
            "org.matrix.msc4391.command": {"command": "model", "arguments": {"args": "foo"}},
        }
        assert _normalize_matrix_command_text(content["body"], content) == "/model foo"

    def test_bang_alias_still_works(self):
        assert _normalize_matrix_command_text("!model foo", {"body": "!model foo"}) == "/model foo"

    def test_plain_chat_is_untouched(self):
        assert _normalize_matrix_command_text("hello there", {"body": "hello there"}) == "hello there"

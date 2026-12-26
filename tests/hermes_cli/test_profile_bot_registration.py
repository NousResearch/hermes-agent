"""The CLI path reuses the Bot Mode roster and session authority without a model turn."""

import asyncio
from copy import deepcopy
import io
from types import SimpleNamespace

import pytest

from hermes_cli.profile_bot_registration import BotRegistrationError, register_bot


class Gateway:
    def __init__(self, name="editor"):
        self.name = name
        self.rows = {
            "inventory-brief": {"name": "inventory-brief", "ui_meta": {"other": True}},
            name: {"name": name, "description": "Draft notices", "ui_meta_revisions": {}},
        }
        self.calls = []
        self.conflict = False
        self.persist = True

    async def rpc(self, method, **args):
        self.calls.append((method, args))
        if method == "profiles.list":
            assert args == {"include_sessions": True}
            return {"profiles": deepcopy(list(self.rows.values()))}
        assert args["profile"] == self.name
        row = self.rows[self.name]
        if method == "profiles.configure":
            assert args["name"] == self.name
            assert set(args["ui_meta"]) == {"hermes-bots"}
            assert args["ui_meta_expected_revisions"] == {"hermes-bots": 0}
            if self.conflict:
                return {"ok": False, "applied": {"ui_meta": False}}
            row.setdefault("ui_meta", {}).update(args["ui_meta"])
            return {"ok": True, "applied": {"ui_meta": True}}
        assert method == "session.create"
        assert args == {"profile": self.name, "source": "gui", "title": "Bot Chat",
                        "hidden": True, "follow_profile_config": True}
        if self.persist:
            row["canonical_session"] = {"id": f"canonical-{self.name}", "root_title": "Bot Chat"}
        return {"session_id": "runtime-is-not-a-receipt"}


def test_register_then_rerun_preserves_existing_profiles():
    gateway = Gateway()
    original = deepcopy(gateway.rows["inventory-brief"])
    assert asyncio.run(register_bot(gateway, "editor", "Editor")) == ("canonical-editor", True)
    assert asyncio.run(register_bot(gateway, "editor", "Editor")) == ("canonical-editor", False)
    assert gateway.rows["inventory-brief"] == original
    assert [method for method, _ in gateway.calls].count("profiles.configure") == 1
    assert [method for method, _ in gateway.calls].count("session.create") == 1


def test_gateway_must_confirm_persisted_chat_and_retry_does_not_rewrite_metadata():
    gateway = Gateway()
    gateway.persist = False
    with pytest.raises(BotRegistrationError, match="no canonical chat"):
        asyncio.run(register_bot(gateway, "editor", "Editor"))
    gateway.persist = True
    assert asyncio.run(register_bot(gateway, "editor", "Editor")) == ("canonical-editor", False)
    assert [method for method, _ in gateway.calls].count("profiles.configure") == 1


def test_conflict_does_not_create_a_session():
    gateway = Gateway()
    gateway.conflict = True
    with pytest.raises(BotRegistrationError, match="did not register"):
        asyncio.run(register_bot(gateway, "editor", "Editor"))
    assert [method for method, _ in gateway.calls] == ["profiles.list", "profiles.configure"]


def test_no_overwrite_of_existing_bot_mode_fields():
    gateway = Gateway()
    gateway.rows["editor"]["ui_meta"] = {"hermes-bots": {"title": "Custom", "shape": "existing"}}
    with pytest.raises(BotRegistrationError, match="different Bot Mode settings"):
        asyncio.run(register_bot(gateway, "editor", "Editor"))
    assert [method for method, _ in gateway.calls] == ["profiles.list"]


@pytest.mark.parametrize("name", ["default", " Default ", "../editor", "editor / tmp"])
def test_invalid_targets_never_contact_gateway(name):
    gateway = Gateway()
    with pytest.raises(BotRegistrationError, match="existing named profile"):
        asyncio.run(register_bot(gateway, name, "Editor"))
    assert gateway.calls == []


def test_local_registration_dials_target_ticket_and_restores_caller(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager

    from hermes_cli.profile_bot_registration import register_local_bot
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    caller = tmp_path / "root"
    target = caller / "profiles" / "editor"
    target.mkdir(parents=True)
    gateway = Gateway()

    def discover():
        assert get_hermes_home() == target
        return "owner-editor"

    @asynccontextmanager
    async def connect(endpoint):
        assert endpoint == "owner-editor"
        assert get_hermes_home() == target
        yield gateway

    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: target)
    monkeypatch.setattr("hermes_cli.sessions_owner.live_owner", discover)
    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway", connect)
    token = set_hermes_home_override(caller)
    try:
        assert register_local_bot("editor", "Editor") == ("canonical-editor", True)
        assert get_hermes_home() == caller
    finally:
        reset_hermes_home_override(token)


def test_just_installed_profile_admitted_without_restarting_host(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager

    from hermes_cli.profile_bot_registration import register_local_bot

    root = tmp_path / ".hermes"
    target = root / "profiles" / "editor"
    target.mkdir(parents=True)
    gateway = Gateway()
    admitted = []

    def serve(home, name):
        admitted.append((home, name))
        return {"served": name}

    @asynccontextmanager
    async def connect(endpoint):
        assert endpoint == "target-owner"
        yield gateway

    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: target)
    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway", connect)
    monkeypatch.setattr("hermes_cli.sessions_owner.live_owner", lambda: "target-owner" if admitted else None)
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.serve_profile_hot", serve)
    assert register_local_bot("editor", "Editor") == ("canonical-editor", True)
    assert admitted == [(root, "editor")]


def test_mixed_case_profile_with_underscore_registers_and_reuses_canonical_chat():
    gateway = Gateway("my_bot")
    assert asyncio.run(register_bot(gateway, "My_Bot", "My Bot")) == ("canonical-my_bot", True)
    assert asyncio.run(register_bot(gateway, "my_bot", "My Bot")) == ("canonical-my_bot", False)
    assert [method for method, _ in gateway.calls].count("profiles.configure") == 1
    assert [method for method, _ in gateway.calls].count("session.create") == 1


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_cli_json_confirmation_uses_stderr(monkeypatch, capsys, answer):
    import json
    from hermes_cli.profile_cmd import cmd_profile

    stdin = io.StringIO(f"{answer}\n")
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr("sys.stdin", stdin)
    calls = []

    def register(name, title):
        calls.append((name, title))
        return "canonical-my_bot", True

    monkeypatch.setattr("hermes_cli.profile_bot_registration.register_local_bot", register)
    args = SimpleNamespace(profile_action="register-bot", profile_name="My_Bot", title=None, yes=False, json=True)
    if answer == "yes":
        cmd_profile(args)
    else:
        with pytest.raises(SystemExit) as exc:
            cmd_profile(args)
        assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert "Register 'my_bot' as 'my_bot' in native Bot Mode?" in err
    if answer == "yes":
        assert json.loads(out) == {"profile": "my_bot", "canonical_session_id": "canonical-my_bot", "registered": True}
        assert calls == [("my_bot", "my_bot")]
    else:
        assert out == ""
        assert not calls

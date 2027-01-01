"""Verify the existing approval entry points over a disposable persisted queue."""

import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace


async def check(home):
    from approval import write_approval as wa
    from gateway.config import GatewayConfig, Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session_authority import initialize_session_authority
    from gateway.session import SessionSource, SessionStore
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from hermes_cli.plugin_validate_private_imports import is_public_import
    from tools.memory_tool import check_memory_requirements, load_on_disk_store
    from tui_gateway.server import _cmd_memory

    # A standalone memory plugin stages notes through these published names.
    assert is_public_import("approval.write_approval", "stage_write")
    assert is_public_import("approval.write_approval", "MEMORY")

    def stage(target, message):
        payload = {"action": "add", "target": target, "content": message}
        return wa.stage_write(wa.MEMORY, payload, summary=message, origin="foreground")["id"]

    def config_for(targets):
        return {"memory": {"memory_enabled": False, "user_profile_enabled": False,
                           "local_review_targets": targets}}

    profile = home / "profiles" / "beta"
    profile.mkdir(parents=True)
    (home / "config.yaml").write_text(json.dumps(config_for(["memory", "user"])))
    config_file = profile / "config.yaml"
    config_file.write_text(json.dumps(config_for(["user"])))

    with _profile_runtime_scope(profile, hydrate_secrets=False):
        assert not check_memory_requirements()
        user_pending = stage("user", "Owner approved from classic CLI")
        memory_pending = stage("memory", "Explicitly outside the review scope")
        disabled_live_store = load_on_disk_store()
        agent = SimpleNamespace(_memory_store=disabled_live_store)
        output = StringIO()
        with redirect_stdout(output):
            CLICommandsMixin._handle_memory_command(SimpleNamespace(agent=agent),
                                                    f"/memory approve {user_pending}")
        assert "Approved 1" in output.getvalue(), output.getvalue()
        assert not wa.get_pending(wa.MEMORY, user_pending)

        desktop = _cmd_memory(1, {}, {"agent": agent}, "memory", f"approve {memory_pending}")
        assert "Failed:" in desktop["result"]["output"], desktop
        assert wa.get_pending(wa.MEMORY, memory_pending)
        second = stage("user", "Owner approved from Desktop")
        desktop = _cmd_memory(2, {}, {}, "memory", f"approve {second}")
        assert "Approved 1" in desktop["result"]["output"], desktop

        store = SessionStore(profile / "sessions", GatewayConfig())
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        runner.session_store = store
        runner.adapters = {}
        runner._draining = False
        runner._adapters_for_profile = lambda _profile: runner.adapters
        authority = await initialize_session_authority(runner, profile_id=str(profile), instance_id="fixture")
        def viewer(subject, *, operator=False, provider="local"):
            identity = {"provider": provider, "user_id": subject, "profile_id": str(profile),
                        "instance_id": "fixture", "capabilities": ["session:create", "session:read", "session:control"]}
            return AuthorityConnection(authority, object(), identity, operator=operator)

        owner = viewer(host_owner_subject())
        assert owner.actor.subject == host_owner_subject()
        ref = create_local_session(authority, owner.actor, {"request_id": "owner-review", "source": "cli",
                                                           "cwd": str(profile), "model": "fixture", "toolsets": []})
        third = stage("user", "Owner approved through the gateway")
        args = f"approve {third}"
        messaging_event = SimpleNamespace(get_command_args=lambda: args,
                                          source=SessionSource(platform=Platform.DISCORD, chat_id="fixture", user_id="peer"))
        messaging = await runner._handle_memory_command(messaging_event)
        assert "Failed:" in messaging and wa.get_pending(wa.MEMORY, third), messaging

    # The command must select beta even while the process default points elsewhere.
    peer = viewer("fixture-peer", operator=True)
    refused = await peer.slash_exec(ref, {"command": "/memory " + args})
    assert "Failed:" in refused["output"], refused
    reply = await owner.slash_exec(ref, {"command": "/memory " + args})
    assert "Approved 1" in reply["output"], reply

    # Owner sign-ins (Webapp / dashboard) resolve to the host owner too.
    webapp = viewer("webapp-owner", provider="session-token")
    assert webapp.actor.subject == host_owner_subject()
    with _profile_runtime_scope(profile, hydrate_secrets=False):
        fourth = stage("user", "Owner approved from the Webapp")
    reply = await webapp.slash_exec(ref, {"command": f"/memory approve {fourth}"})
    assert "Approved 1" in reply["output"], reply

    with _profile_runtime_scope(profile, hydrate_secrets=False):
        assert not wa.get_pending(wa.MEMORY, third)
        assert not wa.get_pending(wa.MEMORY, fourth)
        assert wa.get_pending(wa.MEMORY, memory_pending)
        assert not check_memory_requirements()
        assert not (profile / "memories" / "MEMORY.md").exists()
        notes = (profile / "memories" / "USER.md").read_text(encoding="utf-8")
        for marker in ("classic CLI", "Desktop", "the gateway", "the Webapp"):
            assert marker in notes

        # Mixed-target bulk approval applies the allowed target and keeps the other pending.
        bulk_user = stage("user", "Bulk approves only the user target")
        bulk = _cmd_memory(3, {}, {}, "memory", "approve all")
        text = bulk["result"]["output"]
        assert "Approved 1" in text and "Failed:" in text, text
        assert not wa.get_pending(wa.MEMORY, bulk_user)
        assert wa.get_pending(wa.MEMORY, memory_pending)

        revoked = stage("user", "Revoked approval stays staged")
        config_file.write_text(json.dumps(config_for([])))
        result = _cmd_memory(4, {}, {}, "memory", f"approve {revoked}")
        assert "Failed:" in result["result"]["output"] and wa.get_pending(wa.MEMORY, revoked)
        assert "Revoked approval" not in (profile / "memories" / "USER.md").read_text(encoding="utf-8")
    assert not (home / "memories" / "USER.md").exists()

    # Default inheritance: an unset option follows the built-in store flags.
    gamma = home / "profiles" / "gamma"
    gamma.mkdir(parents=True)
    gamma_config = gamma / "config.yaml"
    gamma_config.write_text(json.dumps({"memory": {"memory_enabled": False, "user_profile_enabled": False}}))
    with _profile_runtime_scope(gamma, hydrate_secrets=False):
        inherits_off = stage("user", "Default inherits disabled built-in flags")
        out = _cmd_memory(5, {}, {}, "memory", f"approve {inherits_off}")
        assert "Failed:" in out["result"]["output"], out
        assert wa.get_pending(wa.MEMORY, inherits_off)
    gamma_config.write_text(json.dumps({"memory": {"memory_enabled": False, "user_profile_enabled": True}}))
    with _profile_runtime_scope(gamma, hydrate_secrets=False):
        inherits_on = stage("user", "Default inherits the enabled built-in flag")
        out = _cmd_memory(6, {}, {}, "memory", f"approve {inherits_on}")
        assert "Approved 1" in out["result"]["output"], out
        assert not wa.get_pending(wa.MEMORY, inherits_on)


def test_local_review_targets_remain_separate_from_builtin_prompting(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    asyncio.run(check(tmp_path))

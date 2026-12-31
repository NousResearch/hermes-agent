"""Explicit skill invocation loads installed skills whose names collide with built-in slash commands (#177953)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import skill_commands
from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority, SessionRef
from gateway.session_commands import _skill_directive, execute_command
from gateway.session_controls import AuthorityConnection
from hermes_cli import plugins
from persistence.core.errors import AuthorityRefusal
from tools.skills_guard import content_hash
from tools.skills_tool import clear_skills_cache


def _write_skill(home, name: str, body: str | None = None):
    skill_dir = home / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    text = (
        f"---\nname: {name}\ndescription: {name} skill.\n---\n"
        f"# {name}\n{body or f'BODY_{name.upper()}: follow {name} instructions.'}\n"
    )
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    return skill_dir


def _write_plugin(home, plugin_name: str, skill_names: tuple[str, ...]):
    plugin_dir = home / "plugins" / plugin_name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {plugin_name}\nversion: 0.1.0\n", encoding="utf-8")
    names_lit = ", ".join(repr(n) for n in skill_names)
    (plugin_dir / "__init__.py").write_text(
        "from pathlib import Path\n"
        "def register(ctx):\n"
        f"    for name in ({names_lit},):\n"
        "        ctx.register_skill(name, Path(__file__).parent / 'skills' / name / 'SKILL.md')\n",
        encoding="utf-8",
    )
    for skill_name in skill_names:
        md = plugin_dir / "skills" / skill_name / "SKILL.md"
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(
            f"---\nname: {skill_name}\ndescription: {plugin_name} {skill_name}.\n---\n"
            f"PLUGIN_BODY_{plugin_name}_{skill_name}\n",
            encoding="utf-8",
        )


def _local_connection(home):
    from gateway.session_local import LocalSessionAdapter

    runner = SimpleNamespace(_draining=False, adapters={})
    runner._adapters_for_profile = lambda _profile=None: runner.adapters
    runner._adapter_for_source = lambda src: runner.adapters.get(src.platform)
    authority = SessionAuthority(runner, profile_id=str(home), instance_id="owned", epoch=1, persistence=None)
    runner.session_authority = authority
    adapter = LocalSessionAdapter(authority)
    runner.adapters[Platform.LOCAL] = adapter
    conn = AuthorityConnection(authority, object(), {"user_id": "owner"})
    source = SessionSource(platform=Platform.LOCAL, chat_id="local-test", user_id=conn.actor.subject)
    adapter.register_source(source)
    adapter.policies["local-test"] = SimpleNamespace(cwd=str(home), terminal_json="{}", source="cli")
    authority.sessions["local-test"] = LiveSession(source, "test-route")
    return conn, SessionRef(str(home), "local-test")


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)
    clear_skills_cache()
    skill_commands.reload_skills()
    plugins._reset_plugin_managers_for_tests()
    try:
        yield home
    finally:
        clear_skills_cache()
        skill_commands.reload_skills()
        plugins._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
async def test_explicit_skill_loads_colliding_skill_while_bare_stays_builtin(isolated_home):
    _write_skill(isolated_home, "handoff", body="HANDOFF_SKILL_BODY: summarize for handoff.")
    _write_skill(isolated_home, "tidy-notes", body="TIDY_SKILL_BODY: tidy these notes.")
    skill_commands.reload_skills()

    # Bare slash menu keeps built-in /handoff unshadowed and still lists /tidy-notes.
    interactive = skill_commands.get_interactive_skill_commands()
    assert "/tidy-notes" in interactive
    assert "/handoff" not in interactive

    # Bare /handoff through execute_command still resolves to the built-in command (refused with CLI hint).
    conn, ref = _local_connection(isolated_home)
    with pytest.raises(AuthorityRefusal) as exc_info:
        await execute_command(conn, ref, {"command": "/handoff"})
    assert exc_info.value.reason == "unsupported_command"
    assert "Hand off from the classic CLI" in (exc_info.value.detail or "")

    # Direct explicit _skill_directive("handoff", ...) succeeds without and with user instruction.
    bare_directive = _skill_directive("handoff", "", "test-route")
    assert bare_directive["type"] == "skill"
    assert bare_directive["name"] == "handoff"
    assert "HANDOFF_SKILL_BODY" in bare_directive["message"]
    assert bare_directive["display"]

    with_arg = _skill_directive("handoff", "summarize this", "test-route")
    assert with_arg["type"] == "skill"
    assert with_arg["name"] == "handoff"
    assert "HANDOFF_SKILL_BODY" in with_arg["message"]
    assert "summarize this" in with_arg["message"]

    # Explicit /skill handoff through execute_command also loads the colliding skill.
    via_exec = await execute_command(conn, ref, {"command": "/skill handoff summarize this"})
    assert via_exec["type"] == "skill"
    assert via_exec["name"] == "handoff"
    assert "HANDOFF_SKILL_BODY" in via_exec["message"]
    assert "summarize this" in via_exec["message"]

    # Stacking: primary colliding skill + non-colliding /tidy-notes loads both, while bare /handoff
    # inside another skill's arg remains literal user text (not hijacked as a stacked skill token).
    stacked = _skill_directive("handoff", "/tidy-notes combine both", "test-route")
    assert stacked["type"] == "skill"
    assert "HANDOFF_SKILL_BODY" in stacked["message"]
    assert "TIDY_SKILL_BODY" in stacked["message"]
    assert "combine both" in stacked["message"]

    literal = _skill_directive("tidy-notes", "/handoff keep literal", "test-route")
    assert literal["type"] == "skill"
    assert literal["name"] == "tidy-notes"
    assert "HANDOFF_SKILL_BODY" not in literal["message"]
    assert "/handoff keep literal" in literal["message"]
    await conn.close()


@pytest.mark.asyncio
async def test_disabled_colliding_skill_is_still_refused(isolated_home, monkeypatch):
    _write_skill(isolated_home, "handoff", body="SHOULD_NOT_LOAD")
    (isolated_home / "config.yaml").write_text(json.dumps({"skills": {"disabled": ["handoff"]}}), encoding="utf-8")
    clear_skills_cache()
    skill_commands.reload_skills()

    with pytest.raises(AuthorityRefusal) as exc_info:
        _skill_directive("handoff", "", "test-route")
    assert exc_info.value.reason == "unsupported_command"

    conn, ref = _local_connection(isolated_home)
    with pytest.raises(AuthorityRefusal) as exec_exc:
        await execute_command(conn, ref, {"command": "/skill handoff"})
    assert exec_exc.value.reason == "unsupported_command"

    # Platform-disabled colliding skill is also refused on that platform.
    (isolated_home / "config.yaml").write_text(
        json.dumps({"skills": {"platform_disabled": {"telegram": ["handoff"]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "telegram")
    clear_skills_cache()
    skill_commands.reload_skills()
    with pytest.raises(AuthorityRefusal) as plat_exc:
        _skill_directive("handoff", "", "test-route")
    assert plat_exc.value.reason == "unsupported_command"
    await conn.close()


@pytest.mark.asyncio
async def test_revoked_colliding_skill_returns_revocation_notice(isolated_home):
    skill_dir = _write_skill(isolated_home, "handoff", body="REVOKED_BODY_MUST_NOT_LOAD")
    digest = content_hash(skill_dir)
    lock_file = isolated_home / "skills" / ".hub" / "lock.json"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.write_text(
        json.dumps({"installed": {"handoff": {"install_path": "handoff", "content_hash": digest}}}),
        encoding="utf-8",
    )
    revoked_file = isolated_home / "cache" / "revoked-skills.json"
    revoked_file.parent.mkdir(parents=True, exist_ok=True)
    reason = "Compromised colliding skill test notice"
    revoked_file.write_text(
        json.dumps({"revoked": [{"hash": digest, "reason": reason, "date": "2026-12-23"}]}),
        encoding="utf-8",
    )
    clear_skills_cache()
    skill_commands.reload_skills()

    direct = _skill_directive("handoff", "", "test-route")
    assert direct["type"] == "exec"
    assert reason in direct["output"]
    assert "REVOKED_BODY_MUST_NOT_LOAD" not in direct["output"]

    conn, ref = _local_connection(isolated_home)
    via_exec = await execute_command(conn, ref, {"command": "/skill handoff"})
    assert via_exec["type"] == "exec"
    assert reason in via_exec["output"]
    await conn.close()


@pytest.mark.asyncio
async def test_unknown_and_traversal_skill_names_are_refused(isolated_home):
    _write_skill(isolated_home, "handoff")
    skill_commands.reload_skills()
    conn, ref = _local_connection(isolated_home)

    for bad_name in ("does-not-exist", "../handoff", "skills/handoff"):
        with pytest.raises(AuthorityRefusal) as exc_info:
            _skill_directive(bad_name, "", "test-route")
        assert exc_info.value.reason == "unsupported_command"

    with pytest.raises(AuthorityRefusal) as empty_exc:
        await execute_command(conn, ref, {"command": "/skill"})
    assert empty_exc.value.reason == "unsupported_command"
    await conn.close()


@pytest.mark.asyncio
async def test_plugin_skills_colliding_with_builtin_follow_same_visibility_rules(isolated_home):
    _write_plugin(isolated_home, "probe", ("handoff",))
    _write_plugin(isolated_home, "hand", ("off",))  # slugify("hand:off") == "handoff" (collides!)
    (isolated_home / "config.yaml").write_text(
        json.dumps({"plugins": {"enabled": ["probe", "hand"]}}),
        encoding="utf-8",
    )
    plugins._reset_plugin_managers_for_tests()
    skill_commands.reload_skills()

    # Concatenated-slug colliding plugin skill stays out of bare interactive commands.
    interactive = skill_commands.get_interactive_skill_commands()
    assert "/probe:handoff" in interactive
    assert "/hand:off" not in interactive

    # Bare /hand:off through execute_command MUST be refused (colliding skill is not a bare command),
    # while non-colliding /probe:handoff and explicit /skill hand:off succeed.
    conn, ref = _local_connection(isolated_home)
    try:
        with pytest.raises(AuthorityRefusal) as bare_exc:
            await execute_command(conn, ref, {"command": "/hand:off go"})
        assert bare_exc.value.reason == "unsupported_command"

        bare_probe = await execute_command(conn, ref, {"command": "/probe:handoff go probe"})
        assert bare_probe["type"] == "skill"
        assert bare_probe["name"] == "probe:handoff"
        assert "PLUGIN_BODY_probe_handoff" in bare_probe["message"]
        assert "go probe" in bare_probe["message"]

        explicit_hand = await execute_command(conn, ref, {"command": "/skill hand:off go"})
        assert explicit_hand["type"] == "skill"
        assert explicit_hand["name"] == "hand:off"
        assert "PLUGIN_BODY_hand_off" in explicit_hand["message"]
        assert "go" in explicit_hand["message"]

        # Both resolve via direct explicit _skill_directive (default explicit=True).
        probe_res = _skill_directive("probe:handoff", "go probe", "test-route")
        assert probe_res["type"] == "skill"
        assert "PLUGIN_BODY_probe_handoff" in probe_res["message"]
        assert "go probe" in probe_res["message"]

        colliding_res = _skill_directive("hand:off", "go hand", "test-route")
        assert colliding_res["type"] == "skill"
        assert "PLUGIN_BODY_hand_off" in colliding_res["message"]
        assert "go hand" in colliding_res["message"]

        # Disabling by plain name ("handoff") blocks probe:handoff; disabling "hand:off" blocks hand:off.
        (isolated_home / "config.yaml").write_text(
            json.dumps({"plugins": {"enabled": ["probe", "hand"]}, "skills": {"disabled": ["handoff", "hand:off"]}}),
            encoding="utf-8",
        )
        for name in ("probe:handoff", "hand:off"):
            with pytest.raises(AuthorityRefusal) as exc_info:
                _skill_directive(name, "", "test-route")
            assert exc_info.value.reason == "unsupported_command"

        # Disabling the owning plugin blocks its skill even when skills.disabled is empty.
        (isolated_home / "config.yaml").write_text(
            json.dumps({"plugins": {"enabled": ["probe", "hand"], "disabled": ["probe", "hand"]}}),
            encoding="utf-8",
        )
        for name in ("probe:handoff", "hand:off"):
            with pytest.raises(AuthorityRefusal) as exc_info:
                _skill_directive(name, "", "test-route")
            assert exc_info.value.reason == "unsupported_command"
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_installed_skill_named_skill_does_not_shadow_explicit_skill_introducer(isolated_home):
    _write_skill(isolated_home, "skill", body="BODY_LITERAL_SKILL: literal skill named skill.")
    _write_skill(isolated_home, "handoff", body="BODY_COLLIDING_HANDOFF: colliding handoff skill.")
    skill_commands.reload_skills()

    conn, ref = _local_connection(isolated_home)
    try:
        # /skill handoff resolves handoff, never shadowed by the installed skill named "skill".
        via_introducer = await execute_command(conn, ref, {"command": "/skill handoff summarize"})
        assert via_introducer["type"] == "skill"
        assert via_introducer["name"] == "handoff"
        assert "BODY_COLLIDING_HANDOFF" in via_introducer["message"]
        assert "BODY_LITERAL_SKILL" not in via_introducer["message"]
        assert "summarize" in via_introducer["message"]

        # /skill skill unambiguously invokes the installed skill literally named "skill".
        explicit_literal = await execute_command(conn, ref, {"command": "/skill skill summarize"})
        assert explicit_literal["type"] == "skill"
        assert explicit_literal["name"] == "skill"
        assert "BODY_LITERAL_SKILL" in explicit_literal["message"]
        assert "summarize" in explicit_literal["message"]

        # Bare /skill with no target is always refused even when a skill named "skill" is installed.
        with pytest.raises(AuthorityRefusal) as empty_exc:
            await execute_command(conn, ref, {"command": "/skill"})
        assert empty_exc.value.reason == "unsupported_command"

        # Direct _skill_directive("skill", ...) (explicit=True) still invokes the skill named "skill".
        direct = _skill_directive("skill", "summarize", "test-route")
        assert direct["type"] == "skill"
        assert direct["name"] == "skill"
        assert "BODY_LITERAL_SKILL" in direct["message"]
        assert "summarize" in direct["message"]
    finally:
        await conn.close()


def test_explicit_filesystem_commands_atomic_under_lru_eviction(tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    for home in (home_a, home_b):
        home.mkdir()
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    _write_skill(home_a, "alpha", body="BODY_ALPHA")
    _write_skill(home_a, "handoff", body="BODY_HANDOFF_A")
    _write_skill(home_b, "beta", body="BODY_BETA")

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)
    monkeypatch.setattr(skill_commands, "_MAX_CACHED_SCOPES", 1)
    clear_skills_cache()
    skill_commands.reload_skills()
    plugins._reset_plugin_managers_for_tests()

    def _evict_a_via_b():
        home_ctx = set_hermes_home_override(home_b)
        try:
            skill_commands.scan_skill_commands()
        finally:
            reset_hermes_home_override(home_ctx)

    try:
        # 1) Cache-miss path: evict home_a immediately after its scan publishes, before returning.
        skill_commands.reload_skills()
        real_scan = skill_commands.scan_skill_commands
        evicted_on_miss = {"done": False}

        def evicting_scan():
            result = real_scan()
            if not evicted_on_miss["done"] and skill_commands._resolve_skill_commands_home() == str(home_a):
                evicted_on_miss["done"] = True
                _evict_a_via_b()
            return result

        monkeypatch.setattr(skill_commands, "scan_skill_commands", evicting_scan)
        with skill_commands._publish_lock:
            skill_commands._skill_commands_by_key.clear()
            skill_commands._colliding_skill_commands_by_key.clear()
        explicit_miss = skill_commands.get_explicit_skill_commands()
        assert evicted_on_miss["done"] is True
        assert str(home_a) not in {k[1] for k in skill_commands._skill_commands_by_key}
        assert "/alpha" in explicit_miss
        assert "/handoff" in explicit_miss

        # 2) Cache-hit path: populate home_a, then evict it during _skill_dirs_signature() after lock release.
        monkeypatch.setattr(skill_commands, "scan_skill_commands", real_scan)
        real_scan()
        assert str(home_a) in {k[1] for k in skill_commands._skill_commands_by_key}
        real_sig = skill_commands._skill_dirs_signature
        evicted_on_hit = {"done": False}

        def evicting_sig():
            sig = real_sig()
            if not evicted_on_hit["done"] and skill_commands._resolve_skill_commands_home() == str(home_a):
                evicted_on_hit["done"] = True
                _evict_a_via_b()
            return sig

        monkeypatch.setattr(skill_commands, "_skill_dirs_signature", evicting_sig)
        explicit_hit = skill_commands.get_explicit_skill_commands()
        assert evicted_on_hit["done"] is True
        assert str(home_a) not in {k[1] for k in skill_commands._skill_commands_by_key}
        assert "/alpha" in explicit_hit
        assert "/handoff" in explicit_hit
    finally:
        clear_skills_cache()
        skill_commands.reload_skills()
        plugins._reset_plugin_managers_for_tests()


def test_explicit_plugin_commands_atomic_under_concurrent_invalidation(isolated_home, monkeypatch):
    _write_plugin(isolated_home, "probe", ("handoff",))
    _write_plugin(isolated_home, "hand", ("off",))
    (isolated_home / "config.yaml").write_text(
        json.dumps({"plugins": {"enabled": ["probe", "hand"]}}),
        encoding="utf-8",
    )
    plugins._reset_plugin_managers_for_tests()
    skill_commands.reload_skills()

    # 1) Cache-miss path: invalidate right after _scan_plugin_skill_commands publishes.
    skill_commands.invalidate_plugin_skill_commands()
    real_scan = skill_commands._scan_plugin_skill_commands
    invalidated_on_miss = {"done": False}

    def invalidating_scan(*args, **kwargs):
        pair = real_scan(*args, **kwargs)
        if not invalidated_on_miss["done"]:
            invalidated_on_miss["done"] = True
            skill_commands.invalidate_plugin_skill_commands()
        return pair

    monkeypatch.setattr(skill_commands, "_scan_plugin_skill_commands", invalidating_scan)
    explicit_miss = skill_commands.get_explicit_skill_commands()
    assert invalidated_on_miss["done"] is True
    assert str(isolated_home) not in skill_commands._plugin_skill_commands_by_home
    assert "/probe:handoff" in explicit_miss
    assert "/hand:off" in explicit_miss

    # 2) Cache-hit path: warm cache, then invalidate inside _get_plugin_skill_command_pair()'s
    # _offer_gates_hold (2nd call: 1st is filesystem cache hit, 2nd is plugin cache hit after lock release).
    monkeypatch.setattr(skill_commands, "_scan_plugin_skill_commands", real_scan)
    assert "/hand:off" in skill_commands.get_explicit_skill_commands()
    assert str(isolated_home) in skill_commands._plugin_skill_commands_by_home
    real_gates_hold = skill_commands._offer_gates_hold
    gate_calls = {"count": 0, "invalidated": False}

    def invalidating_gates_hold(gates):
        gate_calls["count"] += 1
        if gate_calls["count"] == 2:
            gate_calls["invalidated"] = True
            skill_commands.invalidate_plugin_skill_commands()
        return real_gates_hold(gates)

    monkeypatch.setattr(skill_commands, "_offer_gates_hold", invalidating_gates_hold)
    explicit_hit = skill_commands.get_explicit_skill_commands()
    assert gate_calls["invalidated"] is True
    assert str(isolated_home) not in skill_commands._plugin_skill_commands_by_home
    assert "/probe:handoff" in explicit_hit
    assert "/hand:off" in explicit_hit

    # 3) Mid-scan invalidation: returns consistent pair without repopulating a stale cache slot.
    monkeypatch.setattr(skill_commands, "_offer_gates_hold", real_gates_hold)
    skill_commands.invalidate_plugin_skill_commands()
    real_offered = skill_commands._skill_offered
    invalidated_mid_scan = {"done": False}

    def invalidating_offered(frontmatter, gates):
        if not invalidated_mid_scan["done"]:
            invalidated_mid_scan["done"] = True
            skill_commands.invalidate_plugin_skill_commands()
        return real_offered(frontmatter, gates)

    monkeypatch.setattr(skill_commands, "_skill_offered", invalidating_offered)
    explicit_mid = skill_commands.get_explicit_skill_commands()
    assert invalidated_mid_scan["done"] is True
    assert str(isolated_home) not in skill_commands._plugin_skill_commands_by_home
    assert "/probe:handoff" in explicit_mid
    assert "/hand:off" in explicit_mid


def test_skill_directive_uses_single_explicit_snapshot(isolated_home, monkeypatch):
    _write_skill(isolated_home, "handoff", body="SINGLE_SNAPSHOT_HANDOFF")
    skill_commands.reload_skills()

    real_get = skill_commands.get_explicit_skill_commands
    calls = 0

    def counting_get():
        nonlocal calls
        calls += 1
        return real_get()

    monkeypatch.setattr(skill_commands, "get_explicit_skill_commands", counting_get)
    result = _skill_directive("handoff", "go", "test-route")
    assert result["type"] == "skill"
    assert result["name"] == "handoff"
    assert "SINGLE_SNAPSHOT_HANDOFF" in result["message"]
    assert calls == 1

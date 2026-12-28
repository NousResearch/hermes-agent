"""Opening a chat never waits on a slow tool check: the banner inventory follows as ``session.info`` (#172865)."""
from __future__ import annotations

import asyncio
import random
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.gateway.test_reconnect_inventory_reuse import _make_authority, _probe_schema, _rpc

INVENTORY = ("tools", "skills", "mcp_servers", "enabled_toolsets", "tool_availability")


def _register(name, toolset, check):
    from tools.registry import registry
    registry.register(name=name, toolset=toolset, schema=_probe_schema(name), handler=lambda args, **kw: "ok",
                      check_fn=check)


def _agent(names, prompt="prompt"):
    return SimpleNamespace(
        tools=[{"type": "function", "function": {"name": name}} for name in names], _cached_system_prompt=prompt,
        provider="custom", requested_provider="custom", base_url="http://127.0.0.1:9/v1", model="gpt-5.4",
        context_compressor=None, enabled_toolsets=["file", "reconnect-probe"])


async def _late(authority, conn, sid, reply):
    """The inventory the viewers ended up with: the reply's, or the one that followed it."""
    while pending := list(authority.__dict__.get("_inventory_late", {}).values()):
        await asyncio.gather(*pending)
        await asyncio.sleep(0)  # a gather of finished tasks never yields, and their callbacks empty the table
    if "skills" in reply["info"]:
        return {name: reply["info"][name] for name in INVENTORY}
    frames = await _rpc(conn, "session.events.since", session_id=sid, replay_epoch=reply["replay_epoch"],
                        last_sequence=reply["last_sequence"])
    infos = [event["payload"] for event in frames["events"] if event["type"] == "session.info"]
    assert infos and not {"model", "provider", "cwd", "branch"} & set(infos[-1]), "a late inventory moves no route"
    return {name: infos[-1][name] for name in INVENTORY}


@pytest_asyncio.fixture
async def rig(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from tools.registry import invalidate_check_fn_cache, registry
    calls, gate = [], threading.Event()
    gate.set()

    def check():
        calls.append("on")
        assert gate.wait(8)
        return True

    _register("probe_on_tool", "reconnect-probe", check)
    _register("probe_off_tool", "probe-off", lambda: bool(calls.append("off")))
    home, store, runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, SimpleNamespace(), {"user_id": "human"})
    sid = (await _rpc(conn, "session.create", request_id="r", source="gui", cwd=str(tmp_path)))["session_id"]
    yield SimpleNamespace(home=home, runner=runner, authority=authority, conn=conn, sid=sid, calls=calls, gate=gate)
    gate.set()
    await conn.close()
    store.close_all_db_handles()
    registry.deregister("probe_on_tool")
    registry.deregister("probe_off_tool")
    invalidate_check_fn_cache()


@pytest.mark.asyncio
async def test_open_answers_while_a_tool_check_still_runs_and_the_inventory_follows(rig):
    from tools.registry import invalidate_check_fn_cache
    full = (await _rpc(rig.conn, "session.info", session_id=rig.sid))
    invalidate_check_fn_cache()
    rig.calls.clear()
    rig.gate.clear()
    opened = asyncio.ensure_future(_rpc(rig.conn, "session.resume", session_id=rig.sid, omit_messages=True))
    banner = asyncio.ensure_future(_rpc(rig.conn, "session.resume", session_id=rig.sid))
    done, _ = await asyncio.wait({opened}, timeout=5)
    still_checking = not rig.gate.is_set() and not banner.done()
    rig.gate.set()
    assert done and still_checking, "the open waited for the tool check, or a banner client did not"
    reply = await opened
    assert reply["info"]["model"] == full["model"] and reply["info"]["provider"] == full["provider"]
    assert "tools" not in reply["info"], "an unfinished inventory is absent, never an empty list"
    assert await _late(rig.authority, rig.conn, rig.sid, reply) == {name: full[name] for name in INVENTORY}
    assert (await banner)["info"]["tools"] == full["tools"]
    assert "off" not in rig.calls, "a toolset this chat does not use was checked"


@pytest.mark.asyncio
async def test_any_sequence_of_opens_and_changes_ends_with_the_current_inventory(rig, monkeypatch):
    from gateway import session_local_inventory as inventory
    from hermes_cli import banner
    from tools.registry import invalidate_check_fn_cache
    monkeypatch.setattr(inventory, "_ANSWER_WITHOUT_INVENTORY_AFTER_S", 0)  # every miss answers first
    # ``_memo`` holds the skills of a launch home for the process; a served profile re-reads them.
    monkeypatch.setattr(banner, "_memo", lambda _name, compute: compute())
    config = (rig.home / "config.yaml").read_text()
    built = []
    real = inventory.session_inventory
    monkeypatch.setattr(inventory, "session_inventory", lambda *a: (built.append(1), real(*a))[1])
    agent = [None]
    rig.runner._cached_agent_for = lambda route: agent[0]

    def setting(rng):
        (rig.home / "config.yaml").write_text(config + f"agent: {{disabled_toolsets: [{rng.choice(['file', 'terminal'])}]}}\n")

    async def settled():
        while pending := [*rig.authority.__dict__.get("_inventory_late", {}).values(), *rig.authority._inventory_inflight.values()]:
            await asyncio.gather(*pending)
            await asyncio.sleep(0)  # as in ``_late``

    async def skill(rng):
        folder = rig.home / "skills" / f"skill-{rng.randrange(10**6)}"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: {folder.name}\ndescription: A probe.\n---\nBody\n")
        await settled()
        rig.authority._inventory_cache.clear()  # stands for the 30 s after which main reads skills again

    def rebuild(rng):
        agent[0] = rng.choice([None, _agent(["read_file"]), _agent(["read_file", "probe_on_tool"]), _agent(["terminal"], "other")])

    for seed in range(12):
        rng = random.Random(seed)
        for _ in range(8):
            if (step := rng.choice([setting, skill, rebuild, lambda _rng: invalidate_check_fn_cache()])(rng)) is not None:
                await step
            if rng.random() < 0.6:
                await _rpc(rig.conn, "session.resume", session_id=rig.sid, omit_messages=True)
        reply = await _rpc(rig.conn, "session.resume", session_id=rig.sid, omit_messages=True)
        shown = await _late(rig.authority, rig.conn, rig.sid, reply)
        from gateway.session_policy import policy_for_source
        policy = policy_for_source(rig.runner, rig.authority.sessions[rig.sid].source)
        now = await asyncio.to_thread(real, rig.authority, policy, agent[0], policy.cwd)
        assert shown == {name: now[name] for name in INVENTORY}, seed

    # The same agent built again (idle eviction, a settings change that leaves its tools alone) costs nothing.
    agent[0] = _agent(["read_file"])
    await _late(rig.authority, rig.conn, rig.sid, await _rpc(rig.conn, "session.resume", session_id=rig.sid, omit_messages=True))
    built.clear()
    agent[0] = _agent(["read_file"])
    await _rpc(rig.conn, "session.resume", session_id=rig.sid, omit_messages=True)
    assert not built

"""Tests for the shared MCP agent-tool refresh helper and discovery-wait bound.

``refresh_agent_mcp_tools`` is the single rebuild path used by the TUI
``reload.mcp`` RPC, the gateway reload, and the late-binding refresh thread —
so a slow MCP server that connects after the agent's one-time tool snapshot is
picked up everywhere identically.  These assert the *contracts* those callers
rely on (name-based diff, in-place mutation, agent-scoped filtering) rather than
freezing any particular tool list.
"""

import json
import threading
import types

import pytest

from tools.mcp import connection as mcp_tool
from agent import tool_snapshot as _mcp_agent


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {}}}


def _agent(tool_names, *, enabled=None, disabled=None):
    a = types.SimpleNamespace()
    a.tools = [_tool(n) for n in tool_names]
    a.valid_tool_names = set(tool_names)
    a.enabled_toolsets = enabled
    a.disabled_toolsets = disabled
    return a


def test_refresh_adds_late_landing_tools(monkeypatch):
    """A server that registers after build → its tools land in the snapshot."""
    agent = _agent(["read_file", "terminal"])

    new_defs = [_tool(n) for n in ("read_file", "terminal", "mcp_granola_get_account_info")]
    monkeypatch.setattr(mcp_tool, "get_tool_definitions", lambda **kw: new_defs, raising=False)
    # get_tool_definitions is imported inside the helper from model_tools, so patch there too.
    from tools import schemas as tool_schemas
    monkeypatch.setattr(tool_schemas, "get_tool_definitions", lambda **kw: new_defs)

    added = _mcp_agent.refresh_agent_mcp_tools(agent)

    assert added == {"mcp_granola_get_account_info"}
    assert "mcp_granola_get_account_info" in agent.valid_tool_names
    assert len(agent.tools) == 3

    side = _agent(["read_file", "terminal"])
    side.side_agent = True
    monkeypatch.setattr(tool_schemas, "get_tool_definitions",
                        lambda **kw: new_defs + [_tool("manage_connections")])

    _mcp_agent.refresh_agent_mcp_tools(side)

    assert "manage_connections" not in side.valid_tool_names
    assert "manage_connections" not in [t["function"]["name"] for t in side.tools]


def test_refresh_preserves_memory_provider_and_context_engine_tools(monkeypatch):
    """B1 regression: a rebuild must NOT drop post-build-injected tools.

    get_tool_definitions() returns only the registry-derived tools. agent_init
    appends memory-provider tools (mem0/honcho/…) and context-engine tools
    (lcm_*) directly onto agent.tools AFTER that. A naive
    `agent.tools = get_tool_definitions()` would silently delete them on every
    refresh. The helper must re-inject them.
    """
    # Agent already carries: a built-in, a memory-provider tool, a context tool.
    agent = _agent(["read_file", "memory_search", "lcm_grep"])

    # Provider exposes its schemas; context compressor exposes lcm_*.
    agent._memory_manager = types.SimpleNamespace(
        get_all_tool_schemas=lambda: [
            {"name": "memory_search", "description": "", "parameters": {}}
        ]
    )
    agent.context_compressor = types.SimpleNamespace(
        get_tool_schemas=lambda: [
            {"name": "lcm_grep", "description": "", "parameters": {}}
        ]
    )
    agent._context_engine_tool_names = {"lcm_grep"}

    from tools import schemas as tool_schemas
    # The registry now ALSO has a newly-connected MCP tool, but does NOT contain
    # the memory/context tools (they're never in get_tool_definitions output).
    monkeypatch.setattr(
        tool_schemas, "get_tool_definitions",
        lambda **kw: [_tool("read_file"), _tool("mcp_new_server_tool")],
    )

    added = _mcp_agent.refresh_agent_mcp_tools(agent)

    # The new MCP tool landed AND the injected families survived.
    assert "mcp_new_server_tool" in agent.valid_tool_names
    assert "memory_search" in agent.valid_tool_names   # not clobbered
    assert "lcm_grep" in agent.valid_tool_names         # not clobbered
    assert added == {"mcp_new_server_tool"}


@pytest.mark.parametrize("disabled_toolset", ["memory", "all", "*"])
def test_refresh_does_not_reinject_disabled_memory_provider_tools(monkeypatch, disabled_toolset):
    """A refresh removes stale provider tools when memory becomes disabled."""
    agent = _agent(
        ["read_file", "memory_search"],
        enabled=["all"],
        disabled=[disabled_toolset],
    )
    agent._memory_manager = types.SimpleNamespace(
        get_all_tool_schemas=lambda: [
            {"name": "memory_search", "description": "", "parameters": {}}
        ]
    )

    from tools import schemas as tool_schemas
    monkeypatch.setattr(
        tool_schemas,
        "get_tool_definitions",
        lambda **kw: [_tool("read_file")],
    )

    _mcp_agent.refresh_agent_mcp_tools(agent)

    assert "memory_search" not in agent.valid_tool_names
    assert all(t["function"]["name"] != "memory_search" for t in agent.tools)


def test_refresh_respects_context_engine_toolset_gate(monkeypatch):
    """#5544: context-engine tools must NOT be re-injected on a restricted
    toolset. A platform with enabled_toolsets that excludes context_engine
    must not get lcm_* leaked back in by a refresh."""
    agent = _agent(["read_file"], enabled=["coding"])  # context_engine NOT enabled
    agent.context_compressor = types.SimpleNamespace(
        get_tool_schemas=lambda: [{"name": "lcm_grep", "description": "", "parameters": {}}]
    )
    agent._context_engine_tool_names = set()

    from tools import schemas as tool_schemas
    monkeypatch.setattr(
        tool_schemas, "get_tool_definitions",
        lambda **kw: [_tool("read_file"), _tool("mcp_new_tool")],
    )

    _mcp_agent.refresh_agent_mcp_tools(agent)

    assert "mcp_new_tool" in agent.valid_tool_names  # MCP tool still lands
    assert "lcm_grep" not in agent.valid_tool_names   # gated out (#5544)




def test_refresh_is_thread_safe_under_concurrent_calls(monkeypatch):
    """Concurrent refreshes keep tools / valid_tool_names coherent.

    The registry alternates between two DIFFERENT tool sets every call, so the
    write path (publish) runs repeatedly rather than short-circuiting on the
    no-change early return — this actually exercises the lock. The invariant:
    a reader of ``valid_tool_names`` must always match ``agent.tools``, and the
    final published pair must be one of the two valid sets (never a mix).
    """
    agent = _agent(["a"])

    import itertools
    set_a = [_tool("a"), _tool("b")]
    set_b = [_tool("a"), _tool("c")]
    flip = itertools.cycle([set_a, set_b])
    flip_lock = threading.Lock()

    def _gtd(**kw):
        with flip_lock:
            return list(next(flip))

    from tools import schemas as tool_schemas
    monkeypatch.setattr(tool_schemas, "get_tool_definitions", _gtd)

    errors = []

    def _worker():
        try:
            for _ in range(50):
                _mcp_agent.refresh_agent_mcp_tools(agent)
                # Coherence invariant: the name set must match the tool list
                # at every observation, never a torn cross-attribute state.
                names = {t["function"]["name"] for t in agent.tools}
                assert agent.valid_tool_names == names
                assert names in ({"a", "b"}, {"a", "c"})
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert agent.valid_tool_names in ({"a", "b"}, {"a", "c"})


# ── discovery-wait bound (mcp_discovery_timeout config) ──────────────────────




def test_wait_returns_instantly_when_no_discovery_thread(monkeypatch):
    """The common case (no MCP / discovery done) pays ~0s regardless of bound."""
    import time
    from hermes_cli import mcp_startup

    monkeypatch.setattr(mcp_startup, "_mcp_discovery_thread", {})
    import hermes_cli.config as cfg
    monkeypatch.setattr(cfg, "load_config", lambda: {"mcp_discovery_timeout": 999.0})

    t0 = time.time()
    mcp_startup.wait_for_mcp_discovery()
    assert time.time() - t0 < 0.2  # never blocks on the bound when nothing's pending


def test_resolve_discovery_timeout_single_query_uses_larger_bound(monkeypatch):
    """Single-query mode reads the larger mcp_single_query_discovery_timeout (#51316)."""
    from hermes_cli import mcp_startup
    import hermes_cli.config as cfg

    monkeypatch.setattr(
        cfg,
        "load_config",
        lambda: {
            "mcp_discovery_timeout": 1.5,
            "mcp_single_query_discovery_timeout": 25.0,
        },
    )
    # Interactive bound unchanged; single-query reads its own larger key.
    assert mcp_startup._resolve_discovery_timeout(None) == 1.5
    assert mcp_startup._resolve_discovery_timeout(None, single_query=True) == 25.0


def test_resolve_discovery_timeout_single_query_falls_back(monkeypatch):
    """Bad/absent single-query value -> DEFAULT_CONFIG, never hang or crash (#51316)."""
    from hermes_cli import mcp_startup
    import hermes_cli.config as cfg

    default = float(cfg.DEFAULT_CONFIG.get("mcp_single_query_discovery_timeout", 30.0))
    monkeypatch.setattr(
        cfg, "load_config", lambda: {"mcp_single_query_discovery_timeout": 0}
    )
    assert mcp_startup._resolve_discovery_timeout(None, single_query=True) == default

    monkeypatch.setattr(
        cfg, "load_config", lambda: {"mcp_single_query_discovery_timeout": "oops"}
    )
    assert mcp_startup._resolve_discovery_timeout(None, single_query=True) == default

    # Absent key entirely still resolves to the DEFAULT_CONFIG value.
    monkeypatch.setattr(cfg, "load_config", lambda: {})
    assert mcp_startup._resolve_discovery_timeout(None, single_query=True) == default


# ---------------------------------------------------------------------------
# preserve_prefix: the tool array is a cached request prefix (#100336)
# ---------------------------------------------------------------------------


def _registered(monkeypatch, names):
    """Make the registry report exactly *names* as still registered."""
    from tools import registry as registry_mod

    entries = [types.SimpleNamespace(name=n) for n in names]
    monkeypatch.setattr(
        registry_mod.registry, "get_all_entries", lambda: entries, raising=False
    )


def _serve(monkeypatch, defs):
    from tools import schemas as tool_schemas

    monkeypatch.setattr(tool_schemas, "get_tool_definitions", lambda **kw: list(defs))


def test_preserve_prefix_carries_a_flapping_tool_forward(monkeypatch):
    """A check_fn flip must not shrink a live session's tool prefix.

    ``browser_navigate``'s availability probe fails this turn (headless box,
    expired credential, docker blip) so ``get_tool_definitions`` omits it. The
    tool is still *registered* — only its probe flapped — so the snapshot must
    keep it, byte-for-byte, instead of forking the cached prefix.
    """
    agent = _agent(["read_file", "browser_navigate", "terminal"])
    before = list(agent.tools)

    _serve(monkeypatch, [_tool("read_file"), _tool("terminal")])
    _registered(monkeypatch, ["read_file", "browser_navigate", "terminal"])

    added = _mcp_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert added == set()
    assert agent.tools == before
    assert "browser_navigate" in agent.valid_tool_names


def test_preserve_prefix_appends_late_arrivals_at_the_tail(monkeypatch):
    """``get_definitions`` sorts by name, so a late tool can splice in at 0.

    Under ``preserve_prefix`` the live order is authoritative and the new tool
    extends the array, leaving every earlier byte where the provider cached it.
    """
    agent = _agent(["read_file", "terminal"])

    # Sorted order would put the new tool first.
    _serve(monkeypatch, [_tool("aaa_mcp_late"), _tool("read_file"), _tool("terminal")])
    _registered(monkeypatch, ["aaa_mcp_late", "read_file", "terminal"])

    added = _mcp_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert added == {"aaa_mcp_late"}
    assert [t["function"]["name"] for t in agent.tools] == [
        "read_file", "terminal", "aaa_mcp_late",
    ]


def test_preserve_prefix_keeps_sent_tool_schemas_byte_identical(monkeypatch):
    """A between-turns refresh must not rewrite a tool this session already sent.

    The chat template prints every tool schema before the conversation. A local
    server reuses the previous prompt only when the next one starts with those
    exact tokens, so a new description on a tool that was already sent makes the
    follow-up read the whole prompt again. New tools may append at the tail.
    """
    agent = _agent(["read_file"])
    agent.tools[0]["function"]["description"] = "Read a file. schema v1"
    sent = json.dumps(agent.tools)

    fresh = _tool("read_file")
    fresh["function"]["description"] = "Read a file. schema v2"
    fresh["function"]["parameters"] = {
        "type": "object", "properties": {"path": {"type": "string"}},
    }
    _serve(monkeypatch, [fresh, _tool("mcp_late")])
    _registered(monkeypatch, ["read_file", "mcp_late"])

    _mcp_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert json.dumps(agent.tools[:1]) == sent
    assert [t["function"]["name"] for t in agent.tools] == ["read_file", "mcp_late"]


def test_explicit_reload_replaces_a_same_name_schema(monkeypatch):
    """``/reload-mcp`` takes the fresh schema when the tool name stays the same.

    Between-turns refresh freezes the bytes already sent. Reload is the other
    path (``preserve_prefix`` off): the user already accepted a cache break, so
    a new description on ``read_file`` has to be what the next request sends.
    """
    agent = _agent(["read_file"])
    agent.tools[0]["function"]["description"] = "Read a file. schema v1"

    fresh = _tool("read_file")
    fresh["function"]["description"] = "Read a file. schema v2"
    _serve(monkeypatch, [fresh])
    _registered(monkeypatch, ["read_file"])

    _mcp_agent.refresh_agent_mcp_tools(agent)

    assert agent.tools[0]["function"]["description"] == "Read a file. schema v2"


def test_preserve_prefix_keeps_the_bridge_tools_byte_identical(monkeypatch):
    """``tool_search``'s description is derived from the session at build time: the
    deferred-tool count, the embedded listing, and whether ``manage_connections`` was
    present. Every one of those inputs can move between turns (a late MCP server, a
    ``check_fn`` flap on a portal blip), and a moved byte in the tool array re-prefills
    the whole cached history. The refresh must leave the bridge entries exactly as
    built; a search still reads the live catalog at dispatch."""
    from session_rules.tool_call_entries import BRIDGE_TOOL_NAMES

    built = _tool("tool_search")
    built["function"]["description"] = "Search 21 additional tools. connectors__ hint present."
    agent = _agent(["read_file", "manage_connections"])
    agent.tools.append(built)
    agent.valid_tool_names.add("tool_search")
    before = json.dumps(agent.tools, sort_keys=True)

    fresh_bridge = _tool("tool_search")
    fresh_bridge["function"]["description"] = "Search 33 additional tools."
    # manage_connections flapped out (portal blip); a late server grew the count.
    _serve(monkeypatch, [_tool("read_file"), fresh_bridge, _tool("mcp_late_tool")])
    _registered(monkeypatch, ["read_file", "manage_connections", "mcp_late_tool", *BRIDGE_TOOL_NAMES])

    added = _mcp_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert added == {"mcp_late_tool"}
    assert json.dumps(agent.tools[:3], sort_keys=True) == before
    assert [t["function"]["name"] for t in agent.tools][-1] == "mcp_late_tool"


def test_preserve_prefix_keeps_a_deactivated_bridge_tool_in_place(monkeypatch):
    """The bridge tools are synthesized by ``assemble_tool_defs``, never registered. When the
    deferred set shrinks under the activation threshold (an MCP server drops), the fresh
    snapshot carries no ``tool_search`` at all; the sent one must still hold its slot, or
    every tool after it moves and the prefix re-prefills. Search reads the live catalog."""
    built = _tool("tool_search")
    built["function"]["description"] = "Search 21 additional tools."
    agent = _agent(["read_file"])
    agent.tools.append(built)
    agent.tools.append(_tool("terminal"))
    agent.valid_tool_names.update({"tool_search", "terminal"})
    before = json.dumps(agent.tools, sort_keys=True)

    _serve(monkeypatch, [_tool("read_file"), _tool("terminal")])
    _registered(monkeypatch, ["read_file", "terminal"])

    _mcp_agent.refresh_agent_mcp_tools(agent, preserve_prefix=True)

    assert json.dumps(agent.tools, sort_keys=True) == before


# ---------------------------------------------------------------------------
# tools[] freeze: eviction rebuild + the /reload-mcp re-probe hatch
# ---------------------------------------------------------------------------


def test_eviction_rebuild_restores_the_sessions_saved_tool_order(monkeypatch):
    """A fresh AIAgent for an EXISTING session must keep the saved tools[] pin.

    Gateway agent-cache eviction rebuilds the agent; ``agent_init`` re-probes
    every ``check_fn`` and ``browser_exec``'s flips false. The persisted
    name list stands in for the missing predecessor: the tool is carried
    forward from the registry schema, byte-for-byte in its old slot.
    """
    from tools import registry as registry_mod

    saved = ["read_file", "browser_exec", "terminal"]
    entries = {n: types.SimpleNamespace(name=n, schema=_tool(n)["function"]) for n in saved}
    monkeypatch.setattr(registry_mod.registry, "get_all_entries", lambda: list(entries.values()), raising=False)
    monkeypatch.setattr(registry_mod.registry, "get_entry", lambda name, **kw: entries.get(name), raising=False)

    rebuilt = _agent(["read_file", "terminal"])  # probe flipped: browser_exec gone
    changed = _mcp_agent.restore_agent_tool_prefix(rebuilt, saved)

    assert changed is True
    assert [t["function"]["name"] for t in rebuilt.tools] == saved
    assert rebuilt.valid_tool_names == set(saved)


def test_resume_on_another_surface_restores_the_pinned_tool_bytes(monkeypatch, tmp_path):
    """One durable session hops gateway -> ``-q --resume``: the new process derives different
    bytes for the SAME tools (tool_search's per-surface deferred catalog, per-surface dynamic
    PARAMETERS like delegate_task's, the one-shot footprint pruning skill_manage). tools[] heads
    every request, so a pin written by the same code hands back exactly what the session sent;
    one written by other code (``hermes update``) takes the current definitions instead."""
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session
    from tools import registry as registry_mod

    def _described(name, description, **params):
        tool = _tool(name)
        tool["function"]["description"] = description
        tool["function"]["parameters"] = {"type": "object", "properties": params}
        return tool

    sent = _agent([])
    sent.tools = [_tool("read_file"), _described("delegate_task", "delegate", group={"type": "string"}),
                  _described("skill_manage", "lands in /home/u/.hermes/skills"),
                  _described("tool_search", "Search 6 additional tools.")]
    static = {"skill_manage": _described("skill_manage", "lands in the profile's skills dir")["function"]}
    monkeypatch.setattr(registry_mod.registry, "get_all_entries",
                        lambda: [types.SimpleNamespace(name=n) for n in ("read_file", "delegate_task", "skill_manage")],
                        raising=False)
    monkeypatch.setattr(registry_mod.registry, "get_entry",
                        lambda name, **kw: types.SimpleNamespace(name=name, schema=static[name]), raising=False)
    this_surface = [_tool("read_file"), _described("delegate_task", "delegate"),  # drops `group` here
                    _described("tool_search", "Search 5 additional tools.")]
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=tmp_path)) as db:
        sent._session_db, sent.persistence = db, db
        for sid in ("s1", "s2"):
            seed_session(db, sid, "tui")
            sent.session_id = sid
            _mcp_agent.persist_agent_tool_names(sent)
        # Stored once, like the system prompt: a ~50KB array per session row would bloat state.db.
        with raw_holder(db)._read_ctx() as conn:
            stored = conn.execute("SELECT COUNT(*) FROM system_prompts").fetchone()[0]

        resumed = _agent([])
        resumed.tools, resumed._session_db, resumed.persistence, resumed.session_id = list(this_surface), db, db, "s1"
        _mcp_agent.restore_agent_tool_prefix(resumed, json.loads(session_row(db, "s1")["tool_names"]))
        repinned = session_row(db, "s1")["tool_names"]

        # The pin came from other code: every tool built here takes this build's definition.
        monkeypatch.setattr(_mcp_agent, "tool_pin_version", lambda: "sha-after-hermes-update")
        updated = _agent([])
        updated.tools, updated._session_db, updated.persistence, updated.session_id = list(this_surface), db, db, "s2"
        _mcp_agent.restore_agent_tool_prefix(updated, json.loads(session_row(db, "s2")["tool_names"]))
        upgraded_pin = json.loads(session_row(db, "s2")["tool_names"])

    assert json.dumps(resumed.tools) == json.dumps(sent.tools)
    assert resumed.valid_tool_names == {"read_file", "delegate_task", "skill_manage", "tool_search"}
    assert stored == 1
    assert json.loads(repinned)["tools"] == sent.tools  # unchanged pin, no rewrite per hop
    assert updated.tools == [*this_surface[:2], {"type": "function", "function": {**static["skill_manage"]}},
                             this_surface[2]]
    assert upgraded_pin == {"version": "sha-after-hermes-update", "tools": updated.tools}


def test_a_pin_never_re_adds_a_tool_this_sessions_config_excludes(monkeypatch):
    """A pin from a surface where ``terminal`` was allowed must not hand it back where config
    disables it, nor ``browser_exec`` (host Python) once ``terminal`` is gone. A client-surface
    tool (``focus_pane``) is still carried: no config choice removed it here."""
    import tools.schemas

    monkeypatch.setattr(_mcp_agent, "persist_agent_tool_names", lambda agent: None)
    pin = {"version": _mcp_agent.tool_pin_version(),
           "tools": [_tool(n) for n in ("read_file", "terminal", "browser_exec", "focus_pane")]}
    agent = _agent(["read_file"], enabled=["hermes-cli"], disabled=["terminal"])

    _mcp_agent.restore_agent_tool_prefix(agent, pin)

    assert [t["function"]["name"] for t in agent.tools] == ["read_file", "focus_pane"]
    assert agent.valid_tool_names == {"read_file", "focus_pane"}


def test_reprobe_tool_availability_drops_cached_check_fn_verdicts(monkeypatch):
    """/reload-mcp is the explicit hatch: a cached False must be re-probed."""
    from tools import registry as registry_mod
    from tools import schemas as tool_schemas

    verdict = {"ok": False}

    def probe():
        return verdict["ok"]

    monkeypatch.setattr(registry_mod, "check_fn_cache_scope", lambda: "test-scope")
    assert registry_mod._check_fn_cached(probe) is False
    verdict["ok"] = True
    assert registry_mod._check_fn_cached(probe) is False  # TTL cache replays stale verdict
    with tool_schemas._tool_defs_cache_lock:
        tool_schemas._tool_defs_cache[("sentinel",)] = []

    _mcp_agent.reprobe_tool_availability()

    assert registry_mod._check_fn_cached(probe) is True
    assert ("sentinel",) not in tool_schemas._tool_defs_cache


# ---------------------------------------------------------------------------
# Bot Mode dynamic capability: every snapshot rebuild re-runs its auth gate
# ---------------------------------------------------------------------------


class _BotModeSessions:
    def __init__(self, title):
        self._title = title

    def get_title(self, _session_id):
        return self._title


class _BotModePersistence:
    """The agent's storage interface handle: its profile scope and the session title verb."""

    def __init__(self, home, title):
        self.scope = types.SimpleNamespace(profile_dir=home)
        self.sessions = _BotModeSessions(title)


@pytest.fixture
def managed_bot_home(tmp_path):
    home = tmp_path / ".hermes"
    profile = home / "profiles" / "researcher"
    profile.mkdir(parents=True)
    (profile / "profile.yaml").write_text(
        "ui_meta:\n  hermes-bots:\n    shape: cloud\n",
        encoding="utf-8",
    )
    return home


def _bot_mode_agent(home, *, title="Bot Chat"):
    agent = _agent(["read_file"])
    agent.persistence = _BotModePersistence(home, title)
    agent.session_id = "session-1"
    agent._session_title_hint = None
    agent._bot_mode_protocol = True
    return agent


def _message_agent_schema_count(agent):
    return sum(
        t.get("function", {}).get("name") == "message_agent"
        for t in agent.tools
        if isinstance(t, dict)
    )


def _assert_tool_snapshot_coherent(agent):
    names = {t["function"]["name"] for t in agent.tools}
    assert agent.valid_tool_names == names


@pytest.mark.parametrize("rebuild", ["compaction", "reload", "between_turns", "resume"])
def test_authorized_message_agent_survives_every_snapshot_rebuild(
    managed_bot_home, monkeypatch, rebuild
):
    """Compaction, live refreshes and eviction/resume all preserve the guarded tool."""
    from tools.message_agent_tool import ensure_message_agent_tool
    from tools import registry as registry_mod

    agent = _bot_mode_agent(managed_bot_home)
    _serve(monkeypatch, [_tool("read_file")])
    entry = types.SimpleNamespace(name="read_file", schema=_tool("read_file")["function"])
    monkeypatch.setattr(registry_mod.registry, "get_all_entries", lambda: [entry], raising=False)
    monkeypatch.setattr(
        registry_mod.registry,
        "get_entry",
        lambda name, **_kw: entry if name == "read_file" else None,
        raising=False,
    )

    assert ensure_message_agent_tool(agent) is True

    def rebuild_snapshot():
        if rebuild == "resume":
            agent.tools = [_tool("read_file")]
            agent.valid_tool_names = {"read_file"}
            _mcp_agent.restore_agent_tool_prefix(agent, ["read_file", "message_agent"])
        else:
            _mcp_agent.refresh_agent_mcp_tools(
                agent,
                content_aware=rebuild == "compaction",
                preserve_prefix=rebuild == "between_turns",
            )

    for _ in range(2):
        rebuild_snapshot()
        assert _message_agent_schema_count(agent) == 1
        assert "message_agent" in agent.valid_tool_names
        _assert_tool_snapshot_coherent(agent)


@pytest.mark.parametrize(
    ("title", "managed"),
    [("Ordinary chat", True), ("Bot Chat", False)],
)
def test_snapshot_rebuild_never_grants_message_agent_to_unauthorized_sessions(
    tmp_path, managed_bot_home, monkeypatch, title, managed
):
    """Ordinary and unmanaged chats remain fail-closed across repeated rebuilds."""
    home = managed_bot_home if managed else tmp_path / "unmanaged"
    home.mkdir(exist_ok=True)
    agent = _bot_mode_agent(home, title=title)
    # Even a stale/leaked dynamic capability is scrubbed unless the live gate re-authorizes it.
    agent.tools.append(_tool("message_agent"))
    agent.valid_tool_names.add("message_agent")
    _serve(monkeypatch, [_tool("read_file")])

    for _ in range(2):
        _mcp_agent.refresh_agent_mcp_tools(agent, content_aware=True)
        assert _message_agent_schema_count(agent) == 0
        assert "message_agent" not in agent.valid_tool_names
        _assert_tool_snapshot_coherent(agent)

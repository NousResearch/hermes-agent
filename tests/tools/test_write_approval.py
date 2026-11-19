"""Tests for the memory/skill write-approval gate (approval/write_approval.py)
and the shared slash-command handlers (hermes_cli/write_approval_commands.py).

Covers the boolean write_approval gate (off by default = write freely; on =
require approval) for both subsystems, the foreground-vs-background staging
split, pending store CRUD, and the list/approve/reject/diff/approval
subcommand dispatch.
"""

import json
import os
import tempfile
import shutil

import pytest

from approval import write_approval as wa
from hermes_cli import write_approval_commands as commands

@pytest.fixture
def hermes_home(monkeypatch):
    d = tempfile.mkdtemp(prefix="hermes_wa_test_")
    home = os.path.join(d, ".hermes")
    os.makedirs(home)
    monkeypatch.setenv("HERMES_HOME", home)
    yield home
    shutil.rmtree(d, ignore_errors=True)

def _set_approval(subsystem, enabled):
    import hermes_cli.config as cfg
    c = cfg.load_config()
    c.setdefault(subsystem, {})["write_approval"] = enabled
    cfg.save_config(c)

# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def test_list_pending_skips_non_dict_record(hermes_home):
    """A parseable-but-non-object pending file must be skipped, not crash the sort."""
    from approval import write_approval as wa
    item = wa.stage_write("memory", {"action": "add", "target": "user", "content": "ok"},
                          summary="ok", origin="foreground")
    bad_id = "bad00000" if item["id"] != "bad00000" else "bad00001"
    wa._pending_path("memory", bad_id).write_text('"not a record"', encoding="utf-8")
    records = wa.list_pending("memory")
    assert len(records) == 1 and records[0]["payload"]["content"] == "ok"
    assert wa.get_pending("memory", bad_id) is None

def test_normalize_enabled_coerces_values():
    from approval import write_approval as wa
    # Real bools pass through.
    assert wa._normalize_enabled(True) is True
    assert wa._normalize_enabled(False) is False
    # Truthy strings → True (incl. legacy 'approve').
    assert wa._normalize_enabled("on") is True
    assert wa._normalize_enabled("approve") is True
    assert wa._normalize_enabled("true") is True
    # Everything else → False (gate off is the safe default).
    assert wa._normalize_enabled("off") is False
    assert wa._normalize_enabled("garbage") is False
    assert wa._normalize_enabled(None) is False

# ---------------------------------------------------------------------------
# Memory gate
# ---------------------------------------------------------------------------

def test_memory_gate_off_allows_write(hermes_home):
    # Default (gate off) → write straight through, no staging.
    from tools.memory_tool import memory_tool, MemoryStore
    from approval import write_approval as wa
    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "user", "save me", store=store))
    assert r["success"] is True
    assert r["entry_count"] == 1
    assert wa.pending_count("memory") == 0

def test_cli_memory_approve_without_live_agent_uses_fresh_store(hermes_home, capsys):
    """#46783: ``/memory approve`` from a context with no live agent (e.g. the
    Desktop GUI) passed ``memory_store=None`` into the shared handler, which
    returned "memory store unavailable" and applied nothing. The CLI handler must
    fall back to a freshly loaded on-disk store, like the gateway path does."""
    import json
    from tools.memory_tool import memory_tool, MemoryStore
    from approval import write_approval as wa
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    _set_approval("memory", True)
    staging = MemoryStore(); staging.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "remember the launch date", store=staging))
    assert r.get("pending_id"), r
    assert wa.pending_count("memory") == 1

    # Bare CLI handler with no live agent → store resolves to None pre-fix.
    handler = CLICommandsMixin.__new__(CLICommandsMixin)
    handler.agent = None
    handler._handle_memory_command("/memory approve all")

    out = capsys.readouterr().out
    assert "memory store unavailable" not in out, out
    assert "Approved 1" in out, out
    assert wa.pending_count("memory") == 0
    # The approved write landed in a freshly loaded on-disk store (MEMORY.md).
    reloaded = MemoryStore(); reloaded.load_from_disk()
    assert any("remember the launch date" in e for e in reloaded.memory_entries)

def test_load_on_disk_store_honors_configured_limits_and_permissions(hermes_home, monkeypatch):
    """Fresh approval stores must match the live agent's limits and target gates."""
    from tools.memory_tool import MemoryStore, load_on_disk_store

    # Config override path: helper picks up configured limits and store flags.
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {
            "memory": {
                "memory_char_limit": 999,
                "user_char_limit": 444,
                "memory_enabled": False,
                "user_profile_enabled": True,
            }
        },
    )
    store = load_on_disk_store()
    assert store.memory_char_limit == 999
    assert store.user_char_limit == 444
    assert store.memory_enabled is False
    assert store.user_profile_enabled is True

    # Failure path: config raises → defaults, never blows up.
    def _boom():
        raise RuntimeError("no config")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    fallback = load_on_disk_store()
    defaults = MemoryStore()
    assert fallback.memory_char_limit == defaults.memory_char_limit
    assert fallback.user_char_limit == defaults.user_char_limit
    assert fallback.memory_enabled is True
    assert fallback.user_profile_enabled is True

# ---------------------------------------------------------------------------
# Shared command handler
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approve_all", [True, False])
def test_consolidation_waits_for_pending_destination(hermes_home, monkeypatch, approve_all):
    def stage(payload):
        return wa.stage_write(wa.SKILLS, payload, summary="test", origin="foreground")["id"]

    patch = stage({"action": "batch", "operations": [{"action": "patch", "name": "work/guide"}]})
    delete = stage({"action": "delete", "name": "leaf", "absorbed_into": "guide"})
    other = stage({"action": "patch", "name": "unrelated"})
    applied = []

    def apply(payload, origin):
        if payload["action"] == "batch":
            return json.dumps({"success": False, "error": "patch failed"})
        applied.append(delete if payload["name"] == "leaf" else other)
        return json.dumps({"success": True})

    monkeypatch.setattr("tools.skill_manager_tool.apply_skill_pending", apply)
    out = commands.handle_pending_subcommand(wa.SKILLS, ["approve", "all" if approve_all else delete])
    assert applied == ([other] if approve_all else [])
    assert patch in out and delete in out and "guide" in out
    assert wa.get_pending(wa.SKILLS, delete)
    assert wa.discard_pending(wa.SKILLS, patch)
    commands.handle_pending_subcommand(wa.SKILLS, ["approve", delete])
    assert applied[-1] == delete and not wa.get_pending(wa.SKILLS, delete)


def test_pending_destination_names(hermes_home):
    from pathlib import Path

    skill = Path(hermes_home) / "skills" / "personal" / "guide"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: handbook\n---\nBody", encoding="utf-8")
    for name, dest, match in [("personal/guide", "handbook", True),
                              ("work/guide", "personal/guide", False),
                              (" personal\\guide/ ", "handbook", True)]:
        record = wa.stage_write(wa.SKILLS, {"action": "patch", "name": name},
                                summary="test", origin="foreground")
        assert commands._pending_destination_write(dest, "other") == (record["id"] if match else None)
        assert wa.discard_pending(wa.SKILLS, record["id"])
    create = {"action": "create", "name": "new-guide", "content": "---\nname: guide\n---\nBody"}
    record = wa.stage_write(wa.SKILLS, create, summary="test", origin="foreground")
    assert commands._pending_destination_write("guide", "other") is None  # directory wins
    assert wa.discard_pending(wa.SKILLS, record["id"])
    for alias in ("handbook/", "work\\book"):
        (skill / "SKILL.md").write_text(f"---\nname: '{alias}'\n---\nBody", encoding="utf-8")
        for name, dest in [(alias, "personal/guide"), ("personal/guide", alias)]:
            record = wa.stage_write(wa.SKILLS, {"action": "patch", "name": name},
                                    summary="test", origin="foreground")
            assert commands._pending_destination_write(dest, "other") == record["id"]
            assert wa.discard_pending(wa.SKILLS, record["id"])


def test_handle_approve_all(hermes_home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore
    from approval import write_approval as wa
    store = MemoryStore(); store.load_from_disk()
    wa.stage_write("memory", {"action": "add", "target": "user", "content": "a"},
                   summary="a", origin="foreground")
    wa.stage_write("memory", {"action": "add", "target": "user", "content": "b"},
                   summary="b", origin="foreground")
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store)
    assert "Approved 2" in out
    assert wa.pending_count("memory") == 0
    assert len(store.user_entries) == 2

def test_handle_approve_surfaces_overwritten_entry(hermes_home):
    """#117952: on the /memory approve surface a partial-entry replace must show the
    approver the FULL entry it overwrote — the store's replaced_entries field used to be
    dropped by _apply_one, so the incident path stayed silent."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore
    from approval import write_approval as wa
    store = MemoryStore(); store.load_from_disk()
    entry = "RULE A: gate merges. RULE B: ci per HEAD. RULE C: never squash."
    store.add("memory", entry)
    wa.stage_write("memory", {"action": "batch", "target": "memory", "operations": [
        {"action": "replace", "old_text": "RULE B: ci per HEAD.", "content": "RULE B: CI is per-head.",
         "matched_entry": entry}]},
        summary="batch", origin="background_review")
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store)
    assert "Approved 1" in out and entry in out
    assert store.memory_entries == ["RULE B: CI is per-head."]


def test_handle_approve_lists_a_patch_as_the_entry_before_the_edit(hermes_home):
    """An approved patch keeps the rest of its entry; the approve output called it an
    overwrite and told the user to re-add text they had deliberately changed."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore
    from approval import write_approval as wa
    store = MemoryStore(); store.load_from_disk()
    entry = "RULE A: gate merges. RULE B: ci per HEAD. RULE C: never squash."
    store.add("memory", entry)
    wa.stage_write("memory", {"action": "batch", "target": "memory", "operations": [
        {"action": "patch", "old_text": "ci per HEAD", "content": "CI is per-head", "matched_entry": entry}]},
        summary="batch", origin="background_review")
    out = handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=store)
    assert "Patched entry (as it was before the edit):" in out and entry in out
    assert "Overwrote" not in out
    assert store.memory_entries == ["RULE A: gate merges. RULE B: CI is per-head. RULE C: never squash."]


_KEPT = "Repo lives in ~/src/app; tests via make test"
_REVIEWED = "Staging DB: pg-staging-2 (old cluster, retiring)"


def _review_stages_remove(shape):
    """Seed memory, then stage a remove the way the unattended background review does."""
    from tools.memory_tool import MemoryStore, memory_tool
    from tools.skill_provenance import (reset_current_write_origin, reset_review_attended,
                                        set_current_write_origin, set_review_attended)
    store = MemoryStore(); store.load_from_disk()
    for entry in (_KEPT, _REVIEWED):
        assert store.add("memory", entry)["success"]
    op = {"action": "remove", "old_text": "Staging DB"}
    kwargs = op if shape == "single" else {"operations": [op, {"action": "add", "content": "Deploys via make ship"}]}
    origin, attended = set_current_write_origin("background_review"), set_review_attended(False)
    try:
        staged = json.loads(memory_tool(target="memory", store=store, **kwargs))
    finally:
        reset_review_attended(attended)
        reset_current_write_origin(origin)
    assert staged["staged"] is True, staged
    return store, staged["pending_id"]


@pytest.mark.parametrize("shape", ["single", "batch"])
def test_approve_refuses_staged_remove_whose_entry_changed(hermes_home, shape):
    """Approval re-ran the staged old_text search against the file as it is THEN, so it
    deleted the newer entry the live agent had written in place, which the approver never saw."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import load_on_disk_store, memory_tool
    from approval import write_approval as wa
    store, pid = _review_stages_remove(shape)
    newer = "Staging DB: pg-staging-3 (migrated 2026-09-20, creds in vault 'stg')"
    assert json.loads(memory_tool(action="patch", old_text=_REVIEWED, content=newer, store=store))["success"]

    out = handle_pending_subcommand(wa.MEMORY, ["approve", pid], memory_store=load_on_disk_store())

    assert load_on_disk_store().memory_entries == [_KEPT, newer], out
    assert "changed since it was staged" in out
    assert wa.get_pending(wa.MEMORY, pid) is not None
    # The pending list shows the whole entry the write targets, not just its search string.
    assert _REVIEWED in handle_pending_subcommand(wa.MEMORY, ["pending"])


@pytest.mark.parametrize("shape", ["single", "batch"])
def test_approve_names_the_entry_a_remove_deleted(hermes_home, shape):
    """Approve listed what a replace overwrote but was silent about what a remove deleted."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import load_on_disk_store
    from approval import write_approval as wa
    _store, pid = _review_stages_remove(shape)
    out = handle_pending_subcommand(wa.MEMORY, ["approve", pid], memory_store=load_on_disk_store())
    assert _REVIEWED not in load_on_disk_store().memory_entries, out
    assert _REVIEWED in out


def test_approve_refuses_unpinned_legacy_remove(hermes_home):
    """A record staged before removes were pinned to their full entry has no verifiable target,
    so approve refuses it (keeping the record) instead of replaying its old_text search."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import load_on_disk_store
    from approval import write_approval as wa
    _store, pid = _review_stages_remove("single")
    path = wa._pending_path(wa.MEMORY, pid)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["payload"].pop("matched_entry", None)
    path.write_text(json.dumps(record), encoding="utf-8")
    assert "unpinned legacy target" in handle_pending_subcommand(wa.MEMORY, ["pending"])

    out = handle_pending_subcommand(wa.MEMORY, ["approve", pid], memory_store=load_on_disk_store())

    assert "Approved 0" in out and "predates entry pinning" in out, out
    assert _REVIEWED in load_on_disk_store().memory_entries
    assert wa.get_pending(wa.MEMORY, pid) is not None

def test_handle_approval_on(hermes_home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    captured = {}
    out = handle_pending_subcommand(
        wa.MEMORY, ["approval", "on"],
        set_mode_fn=lambda enabled: captured.update(enabled=enabled),
    )
    assert captured["enabled"] is True
    assert "on" in out

def test_handle_approval_off(hermes_home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    captured = {}
    out = handle_pending_subcommand(
        wa.SKILLS, ["approval", "off"],
        set_mode_fn=lambda enabled: captured.update(enabled=enabled),
    )
    assert captured["enabled"] is False
    assert "off" in out

# ---------------------------------------------------------------------------
# Inline (interactive CLI) approval path — regression for the bug where the
# per-thread approval callback was never passed to prompt_dangerous_approval,
# so every gated foreground memory write was silently denied.
# ---------------------------------------------------------------------------

@pytest.fixture
def approval_callback_cleanup():
    yield
    from tools.terminal_tool import set_approval_callback
    set_approval_callback(None)

def test_memory_inline_approve_writes(hermes_home, approval_callback_cleanup):
    from tools.memory_tool import memory_tool, MemoryStore
    from tools.terminal_tool import set_approval_callback
    from approval import write_approval as wa
    _set_approval("memory", True)

    calls = []
    def approve_cb(command, description, **kw):
        calls.append((command, description))
        return "once"
    set_approval_callback(approve_cb)

    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "approved fact", store=store))
    assert r["success"] is True
    assert r.get("staged") is None  # real write, not staged
    assert store.memory_entries == ["approved fact"]
    assert wa.pending_count("memory") == 0
    # The registered callback must actually be invoked (not the input() path).
    assert len(calls) == 1
    assert "approved fact" in calls[0][0]

def test_memory_inline_deny_blocks(hermes_home, approval_callback_cleanup):
    from tools.memory_tool import memory_tool, MemoryStore
    from tools.terminal_tool import set_approval_callback
    from approval import write_approval as wa
    _set_approval("memory", True)
    set_approval_callback(lambda command, description, **kw: "deny")

    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "denied fact", store=store))
    assert r["success"] is False
    assert "denied" in r["error"].lower()
    assert store.memory_entries == []
    assert wa.pending_count("memory") == 0  # denied, not staged


@pytest.mark.parametrize("context", ["single_query", "cron", "webhook"])
def test_headless_memory_write_stages_without_inline_prompt(
    hermes_home, approval_callback_cleanup, monkeypatch, context
):
    """`hermes chat -q`, cron and unattended platforms can register the CLI callback but have no human to answer
    it: the write stages at once instead of waiting the approval timeout."""
    from tools.memory_tool import memory_tool, MemoryStore
    from tools.terminal_tool import set_approval_callback
    from approval import write_approval as wa

    _set_approval("memory", True)
    monkeypatch.setenv(*{"single_query": ("HERMES_SINGLE_QUERY_SESSION", "1"), "cron": ("HERMES_CRON_SESSION", "1"),
                         "webhook": ("HERMES_SESSION_PLATFORM", "webhook")}[context])

    calls = []

    def approve_if_prompted(*args, **kwargs):
        calls.append((args, kwargs))
        return "once"

    set_approval_callback(approve_if_prompted)
    store = MemoryStore()
    store.load_from_disk()

    r = json.loads(memory_tool("add", "memory", "headless fact", store=store))

    assert calls == []
    assert r["success"] is True
    assert r["staged"] is True
    assert store.memory_entries == []
    assert wa.pending_count("memory") == 1


def test_memory_invalid_params_rejected_before_staging(hermes_home):
    # Param validation must run BEFORE the gate so a broken write is rejected
    # immediately instead of staged and failing at approve time.
    from tools.memory_tool import memory_tool, MemoryStore
    from approval import write_approval as wa
    _set_approval("memory", True)
    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", None, store=store))
    assert r["success"] is False
    assert wa.pending_count("memory") == 0


# ---------------------------------------------------------------------------
# Staged-write review hint is surface-aware (#98330)
# ---------------------------------------------------------------------------

def _stage_one_memory_write():
    from tools.memory_tool import memory_tool, MemoryStore
    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "surface hint fact", store=store))
    assert r.get("staged") is True, r
    return r


def test_staged_hint_names_the_review_command_on_slash_surfaces(hermes_home):
    from approval import write_approval as wa
    _set_approval("memory", True)
    r = _stage_one_memory_write()
    # No headless markers bound (plain foreground turn) → the slash hint stands.
    assert "/memory pending" in r["message"], r["message"]
    assert wa.pending_count("memory") == 1


def test_staged_hint_names_the_pending_dir_on_headless_surfaces(hermes_home, monkeypatch):
    from approval import write_approval as wa
    _set_approval("memory", True)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    r = _stage_one_memory_write()
    assert "review with /memory pending" not in r["message"], r["message"]
    assert "pending records live in" in r["message"]
    assert os.path.join(hermes_home, "pending", wa.MEMORY) in r["message"]
    monkeypatch.delenv("HERMES_CRON_SESSION")

    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-7")
    r = _stage_one_memory_write()
    assert "review with /memory pending" not in r["message"], r["message"]
    monkeypatch.delenv("HERMES_KANBAN_TASK")

    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    r = _stage_one_memory_write()
    assert "review with /memory pending" not in r["message"], r["message"]
    assert "pending records live in" in r["message"]
    monkeypatch.delenv("HERMES_SESSION_PLATFORM")
    assert wa.pending_count("memory") == 3


def test_staged_hint_keeps_command_for_chat_gateway_platform(hermes_home, monkeypatch):
    _set_approval("memory", True)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    r = _stage_one_memory_write()
    assert "/memory pending" in r["message"], r["message"]


@pytest.mark.parametrize("kind", ["skills", "memory"])
@pytest.mark.parametrize("verb", ["approve", "reject"])
def test_pending_command_requires_exact_staged_id(hermes_home, monkeypatch, kind, verb):
    applied = []

    def apply_one(subsystem, record, store, memory_manager=None):
        applied.append(record)
        return True, "", {}

    monkeypatch.setattr(commands, "_apply_one", apply_one)
    item = wa.stage_write(kind, {}, summary="marker", origin="foreground")
    pid = item["id"]
    reply = commands.handle_pending_subcommand(kind, [verb, "./" + pid])
    assert reply and reply.startswith("No pending")
    assert wa.get_pending(kind, pid) == item
    assert not applied

    reply = commands.handle_pending_subcommand(kind, [verb, pid])
    assert reply and reply.startswith("Approved 1" if verb == "approve" else "Rejected pending")
    assert applied == ([item] if verb == "approve" else [])
    assert wa.get_pending(kind, pid) is None


@pytest.mark.parametrize("kind", ["skills", "memory"])
@pytest.mark.parametrize("verb", ["approve", "reject"])
def test_pending_record_must_match_filename(hermes_home, kind, verb):
    item = wa.stage_write(kind, {}, summary="marker", origin="foreground")
    path = wa._pending_path(kind, item["id"])
    other = "00000000" if item["id"] != "00000000" else "11111111"
    copy = path.with_name(f"{other}.json")
    copy.write_bytes(path.read_bytes())
    reply = commands.handle_pending_subcommand(kind, [verb, other])
    assert reply and reply.startswith("No pending")
    assert copy.exists() and path.exists()
    assert wa.list_pending(kind) == [item]
    path.unlink()
    reply = commands.handle_pending_subcommand(kind, ["pending"])
    assert reply and reply.startswith("No pending")


@pytest.mark.parametrize("key", ["", "1234567", "123456789", "ABCDEF12", "abcdef1g", "abcdef12\n"])
def test_pending_path_requires_eight_lowercase_hex_digits(hermes_home, key):
    with pytest.raises(ValueError):
        wa._pending_path(wa.MEMORY, key)


# ---------------------------------------------------------------------------
# Approval replay mirrors committed skill writes to external memory providers
# ---------------------------------------------------------------------------

_SKILL = "---\nname: my-skill\ndescription: d\n---\n\nbody\n"


def _recording_manager():
    """Real MemoryManager wired to a minimal recording external provider."""
    from agent.memory_manager import MemoryManager
    from agent.memory_provider import MemoryProvider

    class _Recording(MemoryProvider):
        def __init__(self):
            self.calls = []

        @property
        def name(self):
            return "recording"

        def is_available(self):
            return True

        def initialize(self, session_id, **kwargs):
            pass

        def get_tool_schemas(self):
            return []

        def shutdown(self):
            pass

        def on_skill_write(self, action, name, content, metadata=None):
            self.calls.append({
                "action": action,
                "name": name,
                "content": content,
                "metadata": dict(metadata or {}),
            })

    mgr = MemoryManager()
    provider = _Recording()
    mgr.add_provider(provider)
    return mgr, provider


def test_skill_approve_replay_mirrors_create_once(hermes_home):
    # A staged write has not committed, so the agent-loop bridge correctly
    # skips it. Approving replays apply_skill_pending(); the commit happens
    # there, so that is where providers must be notified — exactly once.
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage, _find_skill
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    mgr, provider = _recording_manager()
    _set_approval("skills", True)
    r = json.loads(skill_manage("create", "mirrored-skill", content=_SKILL))
    assert r.get("staged") is True, r
    assert provider.calls == []  # staged != committed

    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", r["pending_id"]], memory_manager=mgr)

    assert "Approved 1" in out, out
    assert _find_skill("mirrored-skill") is not None
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["action"] == "create"
    assert call["name"] == "mirrored-skill"
    assert call["content"] == _SKILL
    assert call["metadata"]["execution_context"] == "approval_replay"
    assert call["metadata"]["tool_name"] == "skill_manage"
    assert call["metadata"]["write_origin"] == "foreground"


def test_skill_approve_replay_maps_patch_arguments(hermes_home):
    # The staged payload keeps skill_manage's argument shape (patch carries
    # new_string, not content), so the replay notification must map it the
    # same way the live bridge does.
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    r = json.loads(skill_manage("create", "patched-skill", content=_SKILL))
    assert r["success"] is True, r
    _set_approval("skills", True)
    r = json.loads(skill_manage(
        "patch", "patched-skill", old_string="body", new_string="patched body"))
    assert r.get("staged") is True, r

    mgr, provider = _recording_manager()
    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", r["pending_id"]], memory_manager=mgr)

    assert "Approved 1" in out, out
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["action"] == "patch"
    assert call["content"] == "patched body"
    assert call["metadata"]["old_string"] == "body"
    assert call["metadata"]["execution_context"] == "approval_replay"


def test_skill_approve_replay_maps_write_file_arguments(hermes_home):
    # write_file carries its body in file_content and the target in file_path —
    # both must survive the staged payload -> replay -> provider round trip.
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    r = json.loads(skill_manage("create", "filed-skill", content=_SKILL))
    assert r["success"] is True, r
    _set_approval("skills", True)
    r = json.loads(skill_manage(
        "write_file", "filed-skill", file_path="references/api.md", file_content="# API\n"))
    assert r.get("staged") is True, r

    mgr, provider = _recording_manager()
    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", r["pending_id"]], memory_manager=mgr)

    assert "Approved 1" in out, out
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["action"] == "write_file"
    assert call["content"] == "# API\n"
    assert call["metadata"]["file_path"] == "references/api.md"


def test_skill_approve_failed_replay_does_not_notify(hermes_home):
    # A replay that fails (skill vanished between staging and approval)
    # commits nothing and must notify nobody.
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    rec = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "ghost-skill-does-not-exist", "content": _SKILL},
        summary="edit ghost", origin="foreground")

    mgr, provider = _recording_manager()
    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", rec["id"]], memory_manager=mgr)

    assert "Failed" in out, out
    assert provider.calls == []


def test_skill_approve_without_manager_still_applies(hermes_home):
    # No live memory manager (e.g. a gateway session with no cached agent):
    # the approval itself must still apply exactly as before.
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage, _find_skill
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    _set_approval("skills", True)
    r = json.loads(skill_manage("create", "unmirrored-skill", content=_SKILL))
    assert r.get("staged") is True, r

    out = handle_pending_subcommand(wa.SKILLS, ["approve", r["pending_id"]])

    assert "Approved 1" in out, out
    assert _find_skill("unmirrored-skill") is not None


def test_skill_approve_provider_failure_does_not_fail_approval(hermes_home):
    # Mirroring is best-effort: an exploding provider must never break the
    # user's approval or the committed write.
    from agent.memory_manager import MemoryManager
    from agent.memory_provider import MemoryProvider
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage, _find_skill
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    class _Exploding(MemoryProvider):
        @property
        def name(self):
            return "exploding"

        def is_available(self):
            return True

        def initialize(self, session_id, **kwargs):
            pass

        def get_tool_schemas(self):
            return []

        def shutdown(self):
            pass

        def on_skill_write(self, action, name, content, metadata=None):
            raise RuntimeError("backend down")

    mgr = MemoryManager()
    mgr.add_provider(_Exploding())

    _set_approval("skills", True)
    r = json.loads(skill_manage("create", "resilient-skill", content=_SKILL))
    assert r.get("staged") is True, r

    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", r["pending_id"]], memory_manager=mgr)

    assert "Approved 1" in out, out
    assert _find_skill("resilient-skill") is not None


def test_cli_skills_command_threads_the_live_agent_memory_manager(hermes_home, capsys):
    # The CLI owns the only manager on a foreground turn; /skills approve must
    # hand it to the shared handler so the replay is observed.
    from types import SimpleNamespace
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from tools.skill_manager_tool import skill_manage

    _set_approval("skills", True)
    r = json.loads(skill_manage("create", "cli-mirrored", content=_SKILL))
    assert r.get("staged") is True, r

    mgr, provider = _recording_manager()
    handler = CLICommandsMixin.__new__(CLICommandsMixin)
    handler.agent = SimpleNamespace(_memory_manager=mgr)
    handler._handle_skills_command("/skills approve " + r["pending_id"])

    out = capsys.readouterr().out
    assert "Approved 1" in out, out
    assert [c["name"] for c in provider.calls] == ["cli-mirrored"]
    assert provider.calls[0]["metadata"]["execution_context"] == "approval_replay"


def test_skill_approve_replay_mirrors_a_batch_in_operation_order(hermes_home):
    # A batch stages as one pending record ({"action": "batch", "operations": [...]})
    # and commits atomically. Every operation committed, so each is mirrored —
    # in order, with the same approval-replay provenance.
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage, _find_skill
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    _set_approval("skills", True)
    r = json.loads(skill_manage("", "", operations=[
        {"action": "create", "name": "batch-skill",
         "content": "---\nname: batch-skill\ndescription: d\n---\n\nbody\n"},
        {"action": "write_file", "name": "batch-skill",
         "file_path": "references/api.md", "file_content": "# API\n"},
    ]))
    assert r.get("staged") is True, r

    mgr, provider = _recording_manager()
    out = handle_pending_subcommand(
        wa.SKILLS, ["approve", r["pending_id"]], memory_manager=mgr)

    assert "Approved 1" in out, out
    assert _find_skill("batch-skill") is not None
    assert [(c["action"], c["name"]) for c in provider.calls] == [
        ("create", "batch-skill"), ("write_file", "batch-skill")]
    assert provider.calls[1]["content"] == "# API\n"
    assert provider.calls[1]["metadata"]["file_path"] == "references/api.md"
    assert all(c["metadata"]["execution_context"] == "approval_replay" for c in provider.calls)

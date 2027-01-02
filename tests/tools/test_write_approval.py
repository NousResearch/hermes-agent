"""Tests for the memory/skill write-approval gate (approval/write_approval.py)
and the shared slash-command handlers (hermes_cli/write_approval_commands.py).

Covers the boolean write_approval gate (off by default = write freely; on =
require approval) for both subsystems, the foreground-vs-background staging
split, pending store CRUD, and the list/approve/reject/diff/approval
subcommand dispatch.
"""

import json
import os
import stat
import sys
import tempfile
import shutil
from pathlib import Path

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
    # YAML reads a bare 1 / 0 as a number, not as the string.
    assert wa._normalize_enabled(1) is True
    assert wa._normalize_enabled(0) is False
    assert wa._normalize_enabled(2) is False


_BROKEN_YAML = "\nmodel: [unclosed\n"


@pytest.mark.parametrize("config, held", [
    ("skills:\n  write_approval: true" + _BROKEN_YAML, True),
    ("skills: {'write_approval': on}" + _BROKEN_YAML, True),
    ("skills:\n  write_approval: true\n", True),
    # A file that cannot turn the gate on keeps skill writes working while it is broken.
    ("skills:\n  write_approval:   false" + _BROKEN_YAML, False),
    ("skills:\n  creation_nudge_interval: 15" + _BROKEN_YAML, False),
])
def test_unparseable_config_that_may_turn_the_gate_on_holds_the_write(hermes_home, config, held):
    from tools.skill_manager_tool import skill_manage
    with open(os.path.join(hermes_home, "config.yaml"), "w", encoding="utf-8") as f:
        f.write(config)
    content = "---\nname: gate-probe\ndescription: Use when probing. Probe.\n---\n# Probe\n"
    r = json.loads(skill_manage(action="create", name="gate-probe", content=content))
    assert r["success"] is True
    assert bool(r.get("staged")) is held
    assert wa.pending_count("skills") == int(held)
    saved = [n for _, _, names in os.walk(os.path.join(hermes_home, "skills")) for n in names if n == "SKILL.md"]
    assert bool(saved) is not held


def test_config_loader_error_holds_the_memory_write(hermes_home, monkeypatch):
    from tools.memory_tool import memory_tool, MemoryStore
    store = MemoryStore(); store.load_from_disk()

    def boom():
        raise OSError("config unreadable")
    monkeypatch.setattr("hermes_cli.config.load_config", boom)
    r = json.loads(memory_tool("add", "memory", "hold me", store=store))
    assert r.get("staged") is True
    assert "hold me" not in json.dumps(store._entries_for("memory"))


@pytest.mark.parametrize("tail, held", [("", False), (_BROKEN_YAML, True)], ids=["healthy", "broken"])
def test_process_that_outlived_an_update_honours_a_readable_config(hermes_home, monkeypatch, tail, held):
    """The loaded approval.context may predate ``setting_unverifiable``; only a broken config needs it."""
    from approval import context
    from tools.memory_tool import memory_tool, MemoryStore
    monkeypatch.delattr(context, "setting_unverifiable")
    with open(os.path.join(hermes_home, "config.yaml"), "w", encoding="utf-8") as f:
        f.write("memory:\n  write_approval: false\nskills:\n  write_approval: false\n" + tail)
    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "save me", store=store))
    assert bool(r.get("staged")) is held
    assert ("save me" in json.dumps(store._entries_for("memory"))) is not held
    assert wa.write_approval_enabled("skills") is held


@pytest.mark.parametrize("failure", ["unparseable", "loader raises"])
@pytest.mark.parametrize("managed, memory_held, skills_held", [
    ("memory:\n  write_approval: false\n", False, True),
    ("memory:\n  write_approval: true\n", True, True),
    ("memory:\n  write_approval:\n", True, True),  # no value pins nothing
    ("memory: [unclosed\n", True, True),
    (None, True, True),
])
def test_managed_value_decides_when_the_user_config_is_broken(
        hermes_home, tmp_path, monkeypatch, failure, managed, memory_held, skills_held):
    from tools.memory_tool import memory_tool, MemoryStore
    if managed is None:  # the managed lookup itself fails
        monkeypatch.delattr("hermes_cli.managed_scope")
        monkeypatch.setitem(sys.modules, "hermes_cli.managed_scope", None)
    else:
        (tmp_path / "config.yaml").write_text(managed, encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path))
    with open(os.path.join(hermes_home, "config.yaml"), "w", encoding="utf-8") as f:
        f.write("memory:\n  write_approval: true" + _BROKEN_YAML)
    store = MemoryStore(); store.load_from_disk()
    if failure == "loader raises":
        def boom():
            raise OSError("config unreadable")
        monkeypatch.setattr("hermes_cli.config.load_config", boom)
    r = json.loads(memory_tool("add", "memory", "save me", store=store))
    assert bool(r.get("staged")) is memory_held
    assert ("save me" in json.dumps(store._entries_for("memory"))) is not memory_held
    assert wa.write_approval_enabled("skills") is skills_held


@pytest.mark.parametrize("copy_kept_in", ["memory", "backup file"])
@pytest.mark.parametrize("pinned", [True, False])
def test_managed_value_survives_a_save_before_the_config_breaks(
        hermes_home, tmp_path, monkeypatch, pinned, copy_kept_in):
    """A save drops the managed keys from the last good copy it keeps; serving that copy must restore them."""
    import hermes_cli.config as cfg
    from tools.memory_tool import memory_tool, MemoryStore
    path = os.path.join(hermes_home, "config.yaml")
    (tmp_path / "config.yaml").write_text(f"memory:\n  write_approval: {str(pinned).lower()}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"memory:\n  write_approval: {str(not pinned).lower()}\nskills:\n  write_approval: true\n")
    cfg.save_config(cfg.load_config())
    if copy_kept_in == "backup file":  # what a fresh process finds
        cfg._LAST_EXPANDED_CONFIG_BY_PATH.pop(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(_BROKEN_YAML)
    assert cfg.load_config()["memory"].get("write_approval") is pinned  # a lost False also reads as off
    store = MemoryStore(); store.load_from_disk()
    r = json.loads(memory_tool("add", "memory", "save me", store=store))
    assert bool(r.get("staged")) is pinned
    assert ("save me" in json.dumps(store._entries_for("memory"))) is not pinned
    assert wa.write_approval_enabled("skills") is True  # the user's own value still comes from the copy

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

@pytest.mark.parametrize("write", [
    {"action": "add", "content": "should not be written"},
    {"operations": [{"action": "add", "content": "should not be written"}]},
], ids=["single", "batch"])
def test_memory_write_is_refused_when_the_gate_module_cannot_load(hermes_home, monkeypatch, caplog, write):
    import approval
    from hermes_cli.observability import shared_metrics_loop
    from tools.memory_tool import load_on_disk_store, memory_tool

    store = load_on_disk_store()
    # Both the package attribute and the sys.modules entry would satisfy the import.
    monkeypatch.delattr(approval, "write_approval")
    monkeypatch.setitem(sys.modules, "approval.write_approval", None)
    recorded = []
    monkeypatch.setattr(shared_metrics_loop, "record_builtin_memory_call", lambda *a, **kw: recorded.append(kw))
    result = json.loads(memory_tool(target="user", store=store, **write))

    assert recorded == [{"outcome": "rejected", "failure_class": "gate_refused"}]
    assert "approval.write_approval could not be loaded" in caplog.text
    assert result["success"] is False and "Nothing was saved" in result["error"]
    assert load_on_disk_store().user_entries == []


_DEMO_SKILL = "---\nname: demo\ndescription: d\n---\n\n# Demo\n"


@pytest.mark.parametrize("write", [
    {"action": "create", "name": "demo", "content": _DEMO_SKILL},
    {"action": "", "name": "", "operations": [{"action": "create", "name": "demo", "content": _DEMO_SKILL}]},
], ids=["single", "batch"])
def test_skill_write_is_refused_when_the_gate_module_cannot_load(hermes_home, monkeypatch, caplog, write):
    from pathlib import Path

    import approval
    from tools.skill_manager_tool import skill_manage

    # Both the package attribute and the sys.modules entry would satisfy the import.
    monkeypatch.delattr(approval, "write_approval")
    monkeypatch.setitem(sys.modules, "approval.write_approval", None)
    result = json.loads(skill_manage(**write))

    assert "approval.write_approval could not be loaded" in caplog.text
    assert result["success"] is False and "Nothing was saved" in result["error"]
    assert not list(Path(hermes_home, "skills").rglob("SKILL.md"))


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
# Pending store permissions
# ---------------------------------------------------------------------------

@pytest.mark.platforms("posix")
@pytest.mark.parametrize("subsystem", [wa.MEMORY, wa.SKILLS])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("shared_mounts", [False, True])
def test_pending_records_are_closed_to_other_accounts(hermes_home, monkeypatch, subsystem, existing, shared_mounts):
    """Staged memory and skill text sits behind an owner-only folder, also when an older version already made the
    folder 0755; containers (mounts shared across accounts) keep their modes."""
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: shared_mounts)
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda home=None: None)
    pending = Path(hermes_home) / "pending"
    if existing:
        (pending / subsystem).mkdir(parents=True)
        pending.chmod(0o755)
    previous = os.umask(0o022)
    try:
        record = wa.stage_write(subsystem, {"action": "add", "content": "x"}, summary="x", origin="foreground")
    finally:
        os.umask(previous)
    assert wa.get_pending(subsystem, record["id"]) == record
    assert stat.S_IMODE(pending.stat().st_mode) == (0o755 if shared_mounts else 0o700)


@pytest.mark.platforms("posix")
def test_staging_through_a_linked_folder_keeps_the_targets_mode(hermes_home, tmp_path, monkeypatch):
    """A ``pending`` the user linked elsewhere may be shared on purpose: staging works and leaves its mode alone."""
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda home=None: None)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o775)
    (Path(hermes_home) / "pending").symlink_to(shared)
    record = wa.stage_write(wa.MEMORY, {"action": "add", "content": "x"}, summary="x", origin="foreground")
    assert wa.get_pending(wa.MEMORY, record["id"]) == record
    assert stat.S_IMODE(shared.stat().st_mode) == 0o775


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("euid, folder_uid, shared_mounts, handed_over", [
    (0, 0, False, True),
    (0, 0, True, False),  # container: modes and owners stay as they are
    (0, 4242, False, False),  # set up by another account
    (1000, 0, False, False),
])
def test_root_hands_the_closed_folders_to_the_homes_owner(
        hermes_home, monkeypatch, euid, folder_uid, shared_mounts, handed_over):
    """Under sudo the owner-only folder must shut out other accounts, not the user who reviews the records."""
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: shared_mounts)
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda home=None: None)
    given = {}
    real_fstat = os.fstat

    def fstat(fd):
        fields = list(real_fstat(fd))
        fields[stat.ST_UID] = folder_uid
        return os.stat_result(fields)

    monkeypatch.setattr(os, "geteuid", lambda: euid)
    monkeypatch.setattr(os, "fstat", fstat)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: given.update({real_fstat(fd).st_ino: (uid, gid)}))
    record = wa.stage_write(wa.SKILLS, {"action": "create", "content": "x"}, summary="x", origin="foreground")
    assert wa.get_pending(wa.SKILLS, record["id"]) == record
    home = Path(hermes_home)
    owner = (home.stat().st_uid, home.stat().st_gid)
    folders = (home / "pending", home / "pending" / wa.SKILLS)
    assert given == ({f.stat().st_ino: owner for f in folders} if handed_over else {})


@pytest.mark.platforms("posix")
def test_a_failed_hand_over_keeps_the_staged_write(hermes_home, monkeypatch):
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda home=None: None)
    attempts = []

    def no_folder_fd(path, flags, *args, **kwargs):
        if flags & os.O_NOFOLLOW and flags & os.O_DIRECTORY:
            attempts.append(path)
            raise PermissionError(path)
        return real_open(path, flags, *args, **kwargs)

    real_open = os.open
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "open", no_folder_fd)
    record = wa.stage_write(wa.MEMORY, {"action": "add", "content": "x"}, summary="x", origin="foreground")
    assert attempts
    assert wa.get_pending(wa.MEMORY, record["id"]) == record


def test_staging_does_not_recreate_a_deleted_profile(hermes_home, monkeypatch):
    home = Path(hermes_home) / "profiles" / "gone"
    home.parent.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    wa.stage_write(wa.MEMORY, {"action": "add", "content": "x"}, summary="x", origin="background_review")
    assert not home.exists()


@pytest.mark.parametrize("path", ["memory", "memory batch", "background review", "skill"])
def test_a_write_that_could_not_be_staged_is_reported_as_failed(hermes_home, monkeypatch, path):
    """No tool may announce a pending record that was never saved, e.g. because ``pending`` belongs to another
    account. The write itself stays blocked."""
    from hermes_cli.observability import shared_metrics_loop
    from tools.memory_tool import load_on_disk_store, memory_tool
    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import reset_current_write_origin, set_current_write_origin

    store = load_on_disk_store()
    assert store.add("memory", "kept fact")["success"]
    for subsystem in (wa.MEMORY, wa.SKILLS):
        _set_approval(subsystem, path != "background review")  # the review stages removals with the gate off too
    blocker = Path(hermes_home) / "pending"
    blocker.write_text("not a folder", encoding="utf-8")
    recorded = []
    monkeypatch.setattr(shared_metrics_loop, "record_builtin_memory_call", lambda *a, **kw: recorded.append(kw))
    write = {
        "memory": lambda: memory_tool("add", content="new fact", store=store),
        "memory batch": lambda: memory_tool(operations=[{"action": "add", "content": "new fact"}], store=store),
        "background review": lambda: memory_tool("remove", old_text="kept fact", store=store),
        "skill": lambda: skill_manage(action="create", name="demo",
                                      content="---\nname: demo\ndescription: d\n---\n\n# Demo\n"),
    }[path]
    origin = set_current_write_origin("background_review" if path == "background review" else "foreground")
    try:
        failed = json.loads(write())
        blocker.unlink()
        staged = json.loads(write())
    finally:
        reset_current_write_origin(origin)

    assert failed["success"] is False and failed["error"]
    assert not {"staged", "proposal_staged", "pending_id"} & failed.keys()
    assert staged["staged"] is True
    assert wa.get_pending(wa.SKILLS if path == "skill" else wa.MEMORY, staged["pending_id"])
    assert [r["failure_class"] for r in recorded] == ([] if path == "skill" else ["gate_refused", "staged"])
    assert load_on_disk_store().memory_entries == ["kept fact"]
    assert not (Path(hermes_home) / "skills" / "demo").exists()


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


def test_approve_says_what_changed_before_the_old_text(hermes_home):
    """#174384: the answer was only a dump of the entries as they used to be, without the new size. The
    old text still follows, since the answer is the only place that has it."""
    from tools.memory_tool import load_on_disk_store
    _review_stages_remove("single")
    wa.stage_write(wa.MEMORY, {"action": "add", "target": "user", "content": "Likes tea"}, summary="a", origin="foreground")
    refused = wa.stage_write(wa.MEMORY, {"action": "remove", "target": "memory", "old_text": "x",
                                         "matched_entry": "x, which is no longer there"}, summary="b", origin="foreground")
    out = commands.handle_pending_subcommand(wa.MEMORY, ["approve", "all"], memory_store=load_on_disk_store())

    before, after = len(_KEPT) + len("\n\u00a7\n") + len(_REVIEWED), len(_KEPT)
    lines = out.splitlines()
    assert lines[:5] == [
        "Approved 2 memory write(s).",
        f"Agent notes: {before:,} \u2192 {after:,} of 2,200 characters ({2200 - after:,} free)",
        "User profile: 0 \u2192 9 of 1,375 characters (1,366 free)",
        "Still waiting for approval: 1",
        "Removed entry (re-add anything you still need):",
    ]
    assert _REVIEWED in lines[5]
    assert refused["id"] in out.split("Failed:")[1]


def test_approve_leaves_no_copy_of_a_removed_entry_in_the_profile(hermes_home):
    """A reset or an exported profile must not hold an entry its owner removed."""
    from tools.memory_tool import load_on_disk_store
    _store, pid = _review_stages_remove("single")
    out = commands.handle_pending_subcommand(wa.MEMORY, ["approve", pid], memory_store=load_on_disk_store())
    assert "Approved 1" in out
    files = [path for path in Path(hermes_home).rglob("*") if path.is_file()]
    assert any(path.name == "MEMORY.md" for path in files)
    assert [str(path) for path in files if _REVIEWED.encode() in path.read_bytes()] == []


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

    def apply_one(subsystem, record, store):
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


@pytest.mark.parametrize("shape", ["flat", "batch"])
@pytest.mark.parametrize("change", [
    {"action": "write_file", "file_content": "new\n"},
    {"action": "patch", "old_string": "PRIVATE", "new_string": "X"},
], ids=["write_file", "patch"])
@pytest.mark.parametrize("spelling", [
    "traversal", "absolute", pytest.param("link", marks=pytest.mark.platforms("posix"))])
def test_skills_diff_never_reads_a_target_approval_would_refuse(hermes_home, tmp_path, spelling, change, shape):
    """Staging precedes the write handler's path check, so /skills diff must apply it before reading:
    a file outside the skill is reported as refused, never shown."""
    from pathlib import Path
    from tools.skill_manager_tool import skill_manage

    references = Path(hermes_home, "skills", "demo", "references")
    references.mkdir(parents=True)
    (references.parent / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\n\n# Demo\n", encoding="utf-8")
    (references / "notes.md").write_text("PRIVATE to the skill\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("PRIVATE-LINE\n", encoding="utf-8")
    if spelling == "link":
        (references / "link.md").symlink_to(outside)
    target = {"traversal": os.path.relpath(outside, references.parent), "absolute": str(outside),
              "link": "references/link.md"}[spelling]
    _set_approval("skills", True)

    def staged_diff(file_path):
        op = {"name": "demo", "file_path": file_path, **change}
        staged = json.loads(skill_manage(**op) if shape == "flat"
                            else skill_manage(action="", name="", operations=[op]))
        return staged["pending_id"], commands.handle_pending_subcommand(wa.SKILLS, ["diff", staged["pending_id"]])

    pending_id, preview = staged_diff(target)
    assert "PRIVATE-LINE" not in preview and f"({change['action']} would fail: " in preview, preview
    assert commands.handle_pending_subcommand(wa.SKILLS, ["approve", pending_id]).startswith("Approved 0 ")
    assert "-PRIVATE to the skill" in staged_diff("references/notes.md")[1]  # an accepted target still previews


def test_skills_diff_reports_a_write_file_without_a_path(hermes_home):
    """Approval refuses it, so the preview must not show it as a SKILL.md replacement."""
    from pathlib import Path
    from tools.skill_manager_tool import skill_manage

    skill = Path(hermes_home, "skills", "demo")
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\n\n# Demo\n", encoding="utf-8")
    _set_approval("skills", True)
    staged = json.loads(skill_manage(action="write_file", name="demo", file_content="new\n"))

    preview = commands.handle_pending_subcommand(wa.SKILLS, ["diff", staged["pending_id"]])

    assert "(write_file would fail: " in preview and "-# Demo" not in preview, preview
    assert commands.handle_pending_subcommand(wa.SKILLS, ["approve", staged["pending_id"]]).startswith("Approved 0 ")


@pytest.mark.parametrize("change", [
    {"action": "write_file", "file_path": 123, "file_content": "new\n"},
    {"action": "patch", "file_path": ["references/notes.md"], "old_string": "PRIVATE", "new_string": "X"},
], ids=["write_file", "patch"])
def test_skills_diff_reports_a_path_that_is_not_text(hermes_home, change):
    """A flat call is staged before its argument types are checked; the preview must report the path, not raise."""
    from pathlib import Path
    from tools.skill_manager_tool import skill_manage

    skill = Path(hermes_home, "skills", "demo")
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\n\n# Demo\n", encoding="utf-8")
    _set_approval("skills", True)
    staged = json.loads(skill_manage(name="demo", **change))

    preview = commands.handle_pending_subcommand(wa.SKILLS, ["diff", staged["pending_id"]])

    assert f"({change['action']} would fail: file_path must be a string.)" in preview, preview
    assert commands.handle_pending_subcommand(wa.SKILLS, ["approve", staged["pending_id"]]).startswith("Approved 0 ")

"""skill_manage refuses delegated children unless their trusted caller granted skill writes.

The refusal is enforced where the call runs, not only by hiding the schema: the flat and the batch
shapes through the real registry dispatch, in the child's own context and on a thread the child's tools
fan out to. A grant covers only the child it was given to. A granted child still meets locks and staged
approval.
"""
import json
from pathlib import Path

import pytest

from tests.tools.test_skill_manager_tool import VALID_SKILL_CONTENT, _skill_dir
from hermes_cli.skill_catalog.provenance import MARKER
from tools.registry import registry


@pytest.fixture
def skills(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = {"skills": {"guard_agent_created": False, "write_approval": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    root = tmp_path / "skills"
    root.mkdir()
    with _skill_dir(root):
        yield root, cfg


def _dispatch(args):
    return json.loads(registry.dispatch("skill_manage", args))


def _create(name="test-skill"):
    return {"action": "create", "name": name, "content": VALID_SKILL_CONTENT}


def _batch(name="test-skill"):
    return {"operations": [{"action": "create", "name": name, "content": VALID_SKILL_CONTENT}]}


FULL = frozenset({"skills_list", "skill_view", "skill_manage"})


class _Agent:
    """The attributes the policy reads from a parent or child agent (weakref-able, like AIAgent)."""

    def __init__(self, names=FULL, enabled=None, disabled=()):
        self.valid_tool_names, self.enabled_toolsets, self.disabled_toolsets = set(names), enabled, list(disabled)


def _child(granted=False, session="child-session", child=None, parent=None, mode=None):
    """The context a delegated child's tools run in, as child_run enters it. The child carries what
    _build_child_agent stamps: its grant and a weak reference to the parent that granted it."""
    import weakref
    from contextlib import ExitStack

    from agent.delegation_context import delegated_child_context
    from agent.subagents.skill_writes import child_skill_writes

    parent = parent or _Agent()
    child = child or _Agent()
    # delegation.skill_writes as _build_child_agent stamps it; ``granted=True`` is the inherit mode.
    child._delegate_skill_writes_mode = mode or ("inherit" if granted is True else "review")
    child._delegate_skill_writes = granted if mode is None else mode in ("approval", "inherit")
    child._delegate_skill_grantor = weakref.ref(parent)
    stack = ExitStack()
    stack.callback(lambda keep=(parent, child): None)  # the run holds both agents alive
    stack.enter_context(delegated_child_context(session))
    stack.enter_context(child_skill_writes(child))
    return stack


def test_outside_a_child_skill_manage_writes(skills):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    assert (root / "test-skill" / "SKILL.md").is_file()


@pytest.mark.parametrize("args", [_create(), _batch()], ids=["flat", "batch"])
def test_an_ungranted_child_is_refused_every_shape(skills, args):
    root, _ = skills
    with _child():
        out = _dispatch(args)
    assert out["success"] is False and "skill_manage" in out["error"] and "subagent" in out["error"]
    assert not (root / "test-skill").exists()


@pytest.mark.parametrize("action", [
    {"action": "patch", "name": "test-skill", "old_string": "Do the thing.", "new_string": "Changed."},
    {"action": "delete", "name": "test-skill"},
    {"operations": [{"action": "delete", "name": "test-skill"}]},
], ids=["patch", "delete", "batch-delete"])
def test_an_ungranted_child_cannot_change_an_existing_skill(skills, action):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    before = (root / "test-skill" / "SKILL.md").read_bytes()
    with _child():
        assert _dispatch(action)["success"] is False
    assert (root / "test-skill" / "SKILL.md").read_bytes() == before


@pytest.mark.parametrize("args", [
    {"action": "frobnicate", "name": "test-skill"},
    {"action": "patch", "name": "test-skill"},
    {"action": "create", "name": "Not A Name", "content": VALID_SKILL_CONTENT},
    {"operations": "not-a-list"},
    {"operations": [{"action": "frobnicate", "name": "test-skill"}]},
], ids=["unknown-action", "missing-fields", "bad-name", "operations-not-a-list", "batch-unknown-action"])
def test_an_ungranted_childs_bad_call_gets_the_refusal_and_leaves_no_trace(skills, tmp_path, args):
    """The refusal comes first: no shape hint, and no skill lock or ledger entry for a call that may not write."""
    def state():
        return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    before = state()
    with _child():
        out = _dispatch(args)
    assert out["success"] is False and "not available to this subagent" in out["error"], out
    assert state() == before


def test_reads_stay_available_to_an_ungranted_child(skills):
    assert _dispatch(_create())["success"] is True
    with _child():
        listed = json.loads(registry.dispatch("skills_list", {}))
        viewed = json.loads(registry.dispatch("skill_view", {"name": "test-skill"}))
    assert [s["name"] for s in listed["skills"]] == ["test-skill"]
    assert viewed["success"] is True and "Do the thing." in viewed["content"]


def test_the_refusal_follows_the_child_onto_a_tool_worker_thread(skills):
    from concurrent.futures import ThreadPoolExecutor

    from tools.context import propagate_context_to_thread

    root, _ = skills
    with _child(), ThreadPoolExecutor(1) as pool:
        out = pool.submit(propagate_context_to_thread(_dispatch), _create()).result()
    assert out["success"] is False
    assert not (root / "test-skill").exists()


def test_a_grant_lets_that_child_write(skills):
    root, _ = skills
    with _child(granted=True):
        assert _dispatch(_batch())["success"] is True
    assert (root / "test-skill" / "SKILL.md").is_file()


@pytest.mark.parametrize("granted", [1, "true", None, object()])
def test_only_a_real_true_grants(skills, granted):
    root, _ = skills
    with _child(granted=granted):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


def test_a_grant_ends_with_the_child_that_held_it(skills):
    root, _ = skills
    with _child(granted=True):
        with _child(session="grandchild-session"):  # a grandchild runs inside its granted parent's context
            assert _dispatch(_create("from-grandchild"))["success"] is False
        assert _dispatch(_create("from-child"))["success"] is True
    assert not (root / "from-grandchild").exists() and (root / "from-child" / "SKILL.md").is_file()


def test_a_grant_does_not_cover_another_child_that_never_scoped_its_own(skills):
    """A child turn entered without child_skill_writes (any future run path) inherits no grant."""
    from agent.delegation_context import delegated_child_context

    root, _ = skills
    with _child(granted=True), delegated_child_context("other-session"):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


def test_a_granted_child_still_meets_a_user_lock(skills):
    from tools.skill_usage import set_locked

    root, _ = skills
    assert _dispatch(_create())["success"] is True
    assert set_locked("test-skill", True)
    before = (root / "test-skill" / "SKILL.md").read_bytes()
    with _child(granted=True):
        out = _dispatch({"action": "patch", "name": "test-skill", "old_string": "Do the thing.",
                         "new_string": "Changed."})
    assert out["success"] is False and "locked" in out["error"]
    assert (root / "test-skill" / "SKILL.md").read_bytes() == before


def test_a_granted_childs_write_is_staged_and_the_users_approval_applies_it(skills):
    from approval import write_approval as wa
    from tools.skill_manager_tool import apply_skill_pending

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child(granted=True):
        staged = _dispatch(_batch())
    assert staged["success"] is True and staged.get("staged") is True, staged
    assert not (root / "test-skill").exists()
    pending = wa.get_pending(wa.SKILLS, staged["pending_id"])
    out = json.loads(apply_skill_pending(pending["payload"], origin=pending.get("origin", "foreground")))
    assert out["success"] is True, out
    assert Path(root / "test-skill" / "SKILL.md").is_file()


# --- the grant holds only while the child and its parent actually hold skill_manage -----------------------------


@pytest.mark.parametrize("child_tools", [
    {"read_file", "write_file", "patch", "search_files"},  # a file-only route cap
    {"skills_list", "skill_view"},                         # skill writes disabled for this child
    set(),
], ids=["file-only-route", "disabled", "no-tools"])
def test_a_granted_child_without_skill_manage_is_refused_at_dispatch(skills, child_tools):
    root, _ = skills
    with _child(granted=True, child=_Agent(child_tools)):
        for args in (_create(), _batch()):
            out = _dispatch(args)
            assert out["success"] is False and "subagent" in out["error"], out
    assert not (root / "test-skill").exists()


def test_a_granted_child_is_refused_once_its_parent_no_longer_holds_skill_manage(skills):
    root, _ = skills
    parent = _Agent()
    with _child(granted=True, parent=parent):
        assert _dispatch(_create("while-held"))["success"] is True
        parent.valid_tool_names.discard("skill_manage")  # e.g. the parent's session disabled the skills toolset
        assert _dispatch(_create("after-drop"))["success"] is False
    assert (root / "while-held").is_dir() and not (root / "after-drop").exists()


def test_a_granted_child_whose_parent_is_gone_is_refused(skills):
    import gc
    import weakref

    from agent.delegation_context import delegated_child_context
    from agent.subagents.skill_writes import child_skill_writes

    root, _ = skills
    child = _Agent()
    child._delegate_skill_writes = True
    child._delegate_skill_grantor = weakref.ref(_Agent())  # dead at once: nothing else holds the parent
    gc.collect()
    with delegated_child_context("child-session"), child_skill_writes(child):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


@pytest.mark.parametrize("in_scope", [True, False], ids=["deferred-in-scope", "deferred-out-of-scope"])
def test_a_deferred_skill_manage_counts_only_when_the_session_can_reach_it(skills, monkeypatch, in_scope):
    """Tool Search can defer skill_manage behind tool_call: the child then holds tool_call, and skill_manage
    counts only when it is in the session's deferred scope (same set tool_call validates against)."""
    root, _ = skills
    seen = []

    def scoped(agent):
        seen.append(agent)
        return frozenset({"skill_manage"}) if in_scope else frozenset()

    monkeypatch.setattr("agent.tool_executor._tool_search_scoped_names", scoped)
    child = _Agent({"skills_list", "skill_view", "tool_call"})
    with _child(granted=True, child=child, parent=_Agent({"skills_list", "skill_view", "tool_call"})):
        out = _dispatch(_create())
    assert out["success"] is in_scope, out
    assert (root / "test-skill").is_dir() is in_scope
    assert child in seen


def test_an_ungranted_childs_write_is_refused_before_anything_is_staged(skills):
    from approval import write_approval as wa

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child():
        for args in (_create(), _batch()):
            assert _dispatch(args)["success"] is False
    assert wa.list_pending(wa.SKILLS) == [] and wa.pending_count(wa.SKILLS) == 0
    assert not (root / "test-skill").exists()


def test_a_granted_child_without_skill_manage_stages_nothing(skills):
    from approval import write_approval as wa

    _, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child(granted=True, child=_Agent({"read_file", "write_file"})):
        assert _dispatch(_batch())["success"] is False
    assert wa.pending_count(wa.SKILLS) == 0


# --- delegation.skill_writes: approval --------------------------------------------------------------------------

def _pending(home):
    d = Path(home) / "pending" / "skills"
    return sorted(d.glob("*.json")) if d.is_dir() else []


@pytest.mark.parametrize("args", [_create(), _batch()], ids=["flat", "batch"])
def test_an_approval_child_queues_for_review_even_with_global_approval_off(skills, args):
    root, cfg = skills
    assert cfg["skills"]["write_approval"] is False
    with _child(mode="approval"):
        out = _dispatch(args)
    assert out["success"] is True and out["staged"] is True, out
    assert "human review" in out["message"] and "Not applied" in out["message"]
    assert not (root / "test-skill").exists()  # staged, not on disk
    records = _pending(root.parent)
    assert [json.loads(r.read_text())["id"] for r in records] == [out["pending_id"]]


def test_an_approval_child_edit_of_an_existing_skill_stays_off_disk(skills):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    before = (root / "test-skill" / "SKILL.md").read_bytes()
    with _child(mode="approval"):
        out = _dispatch({"action": "patch", "name": "test-skill", "old_string": "Do the thing.",
                         "new_string": "Changed."})
        viewed = json.loads(registry.dispatch("skill_view", {"name": "test-skill"}))
    assert out["staged"] is True and viewed["success"] is True
    assert (root / "test-skill" / "SKILL.md").read_bytes() == before
    assert json.loads(_pending(root.parent)[0].read_text())["payload"]["new_string"] == "Changed."


def test_an_approval_child_fails_closed_when_the_queue_cannot_be_written(skills, monkeypatch):
    from approval import write_approval as wa

    root, _ = skills
    monkeypatch.setattr(wa, "atomic_json_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with _child(mode="approval"):
        out = _dispatch(_create())
    assert out["success"] is False and "not saved" in out["error"]
    assert not (root / "test-skill").exists() and not _pending(root.parent)


def test_an_approval_child_loses_it_when_the_parent_drops_skill_manage(skills):
    root, _ = skills
    with _child(mode="approval", parent=_Agent(names={"skills_list", "skill_view"})):
        out = _dispatch(_create())
    assert out["success"] is False and not _pending(root.parent) and not (root / "test-skill").exists()


@pytest.mark.parametrize("mode", ["approval", "inherit"])
def test_a_grandchild_never_inherits_its_parent_childs_mode(skills, mode):
    root, _ = skills
    with _child(mode=mode):
        with _child(session="grandchild-session"):
            assert _dispatch(_create("from-grandchild"))["success"] is False
    assert not (root / "from-grandchild").exists() and not _pending(root.parent)


def test_an_inherit_child_still_meets_global_write_approval(skills):
    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child(mode="inherit"):
        out = _dispatch(_create())
    assert out.get("staged") is True and not (root / "test-skill").exists()


@pytest.mark.parametrize("raw,expected", [(None, "review"), ("", "review"), ("APPROVAL", "approval"),
                                          (" inherit ", "inherit"), ("yes", "review"), (True, "review"),
                                          ("grant", "review")])
def test_the_mode_setting_normalizes_to_review(raw, expected):
    from agent.subagents.skill_writes import normalize_skill_writes_mode
    assert normalize_skill_writes_mode(raw) == expected


# --- the whole grantor chain, re-checked at every call ----------------------------------------------------------

def _link(mode, grantor):
    """A delegated agent between the root and the calling child, stamped as _build_child_agent stamps it."""
    import weakref
    a = _Agent()
    a._delegate_depth = 1
    a._delegate_skill_writes_mode, a._delegate_skill_writes = mode, mode != "review"
    a._delegate_skill_grantor = weakref.ref(grantor)
    return a


@pytest.mark.parametrize("mid,leaf,expect", [("inherit", "inherit", "written"), ("inherit", "approval", "staged"),
                                             ("approval", "inherit", "staged")])
def test_a_live_chain_gives_the_narrowest_mode_along_it(skills, mid, leaf, expect):
    root, _ = skills
    top = _Agent()
    middle = _link(mid, top)
    with _child(mode=leaf, parent=middle):
        out = _dispatch(_create())
    assert out["success"] is True
    assert (root / "test-skill").exists() is (expect == "written")
    assert bool(out.get("staged")) is (expect == "staged") and len(_pending(root.parent)) == (expect == "staged")


@pytest.mark.parametrize("leaf", ["approval", "inherit"])
def test_when_the_root_loses_skill_manage_a_grandchild_can_neither_write_nor_queue(skills, leaf):
    root, _ = skills
    top = _Agent()
    middle = _link("inherit", top)
    with _child(mode=leaf, parent=middle):
        top.valid_tool_names.discard("skill_manage")  # the root's scope narrows mid-run
        flat, batch = _dispatch(_create()), _dispatch(_batch("other-skill"))
    assert flat["success"] is False and batch["success"] is False
    assert not (root / "test-skill").exists() and not (root / "other-skill").exists() and not _pending(root.parent)


def test_a_new_grandchild_of_a_root_without_skill_manage_gets_review():
    from agent.subagents.skill_writes import configured_skill_writes_mode

    top = _Agent()
    middle = _link("inherit", top)
    assert configured_skill_writes_mode({"skill_writes": "inherit"}, middle) == "inherit"
    top.valid_tool_names.discard("skill_manage")
    assert configured_skill_writes_mode({"skill_writes": "inherit"}, middle) == "review"


@pytest.mark.parametrize("break_chain", ["dead", "cycle", "unstamped"])
def test_a_broken_chain_fails_closed(skills, break_chain):
    import gc
    import weakref

    root, _ = skills
    if break_chain == "dead":
        middle = _link("inherit", _Agent())
        gc.collect()  # its only grantor is gone
    elif break_chain == "cycle":
        a, b = _link("inherit", _Agent()), _link("inherit", _Agent())
        a._delegate_skill_grantor, b._delegate_skill_grantor = weakref.ref(b), weakref.ref(a)
        middle = a
    else:
        middle = _Agent()
        middle._delegate_depth = 1  # a delegated agent with no stamp carries no grant
    with _child(mode="approval", parent=middle):
        out = _dispatch(_create())
    assert out["success"] is False and not _pending(root.parent) and not (root / "test-skill").exists()


# --- inherit under skills.write_approval: the same checked staging --------------------------------------------

def test_an_inherit_child_fails_closed_when_the_global_queue_cannot_be_written(skills, monkeypatch):
    from approval import write_approval as wa

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    monkeypatch.setattr(wa, "atomic_json_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with _child(mode="inherit"):
        flat, batch = _dispatch(_create()), _dispatch(_batch("other-skill"))
    assert flat["success"] is False and batch["success"] is False and "not saved" in flat["error"]
    assert not (root / "test-skill").exists() and not (root / "other-skill").exists() and not _pending(root.parent)


@pytest.mark.parametrize("mode", ["approval", "inherit"])
def test_a_childs_write_is_refused_when_the_approval_module_cannot_load(skills, monkeypatch, mode):
    import builtins

    root, _ = skills
    real_import = builtins.__import__

    def no_approval(name, *a, **k):
        if name == "approval" or name.startswith("approval."):
            raise ImportError("synthetic")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_approval)
    with _child(mode=mode):
        out = _dispatch(_create())
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert out["success"] is False and not (root / "test-skill").exists()


def test_the_parent_still_stages_silently_failing_writes_as_before(skills, monkeypatch):
    """Outside a child the global gate is unchanged (its best-effort staging is not this change's concern)."""
    from approval import write_approval as wa

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    monkeypatch.setattr(wa, "atomic_json_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    out = _dispatch(_create())
    assert out["success"] is True and out["staged"] is True and not (root / "test-skill").exists()


_PATCH = {"action": "patch", "old_string": "Do the thing.", "new_string": "Changed."}


def _ops(*operations, **top):
    return {"operations": list(operations), **top}


def _op(name, **fields):
    return {"action": "create", "name": name, "content": VALID_SKILL_CONTENT, **fields}


@pytest.mark.parametrize("args", [{"action": "create", "name": "test-skill"},
                                  {"action": "create", "name": "Bad Name!", "content": VALID_SKILL_CONTENT},
                                  {"action": "write_file", "name": "test-skill", "file_path": "references/a.md"},
                                  _op("test-skill", category="../bad"),
                                  _ops(_op("Bad Name!")),
                                  _ops(_op("../escape")),
                                  _ops(_op("devops/test-skill")),
                                  _ops(_op("test-skill"), _op("Bad Name!")),
                                  _ops({**_PATCH, "name": "Bad Name!"}),
                                  _ops(_PATCH, name="Bad Name!")],
                         ids=["no-content", "bad-name", "no-file-content", "bad-category", "batch-bad-name",
                              "batch-escape", "batch-qualified-create", "batch-second-op", "batch-patch",
                              "batch-default-name"])
def test_an_approval_childs_malformed_call_is_rejected_not_queued(skills, args):
    root, _ = skills
    with _child(mode="approval"):
        out = _dispatch(args)
    assert out["success"] is False and not _pending(root.parent)


@pytest.mark.parametrize("args", [_ops({**_PATCH, "name": "devops/test-skill"}),
                                  _ops(_PATCH, name="devops/test-skill"),
                                  _ops(_PATCH, name="test-skill")],
                         ids=["qualified-op-name", "qualified-default-name", "default-name"])
@pytest.mark.parametrize("caller", ["child", "parent"])
def test_a_staged_batch_applies_on_approval_with_the_names_it_resolved(skills, caller, args):
    """Replay has no top-level ``name``, so the pending payload must carry the name on each op."""
    from contextlib import nullcontext

    from approval import write_approval as wa
    from tools.skill_manager_tool import apply_skill_pending

    root, cfg = skills
    assert _dispatch({**_create(), "category": "devops"})["success"] is True
    cfg["skills"]["write_approval"] = caller == "parent"
    with _child(mode="approval") if caller == "child" else nullcontext():
        staged = _dispatch(args)
    assert staged["success"] is True and staged["staged"] is True, staged
    pending = wa.get_pending(wa.SKILLS, staged["pending_id"])
    out = json.loads(apply_skill_pending(pending["payload"], origin=pending.get("origin", "foreground")))
    assert out["success"] is True, out
    assert "Changed." in (root / "devops" / "test-skill" / "SKILL.md").read_text(encoding="utf-8")


def test_the_parent_keeps_its_own_error_for_a_bad_batch_name(skills):
    """The early name check is the subagent's; the parent still gets the per-op failure."""
    out = _dispatch(_ops(_op("Bad Name!")))
    assert out["success"] is False and out["failed_index"] == 0 and "batch aborted" in out["error"], out


# --- supporting file paths: /skills diff reads the queued target, so a child's bad path must never be queued.
# "/SKILL.md" passes the lexical rule's SKILL.md exception; only replay's containment check refuses it. ---

_FILE_OPS = {"write_file": {"file_content": "new"}, "remove_file": {},
             "patch": {"old_string": "Do the thing.", "new_string": "Changed."}}


def _file_call(shape, action, **fields):
    op = {"action": action, "name": "test-skill", **_FILE_OPS[action], **fields}
    return _ops(op) if shape == "batch" else op


@pytest.mark.parametrize("shape", ["flat", "batch"])
@pytest.mark.parametrize("file_path, reason", [("../notes.txt", "traversal"), ("secrets/key.md", "must be under"),
                                               ("/SKILL.md", "escapes")], ids=["traversal", "folder", "anchored"])
@pytest.mark.parametrize("action", list(_FILE_OPS))
def test_an_approval_childs_bad_file_path_is_rejected_not_queued(skills, action, file_path, reason, shape):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    with _child(mode="approval"):
        out = _dispatch(_file_call(shape, action, file_path=file_path))
    assert out["success"] is False and reason in out["error"], out
    assert not _pending(root.parent)


@pytest.mark.parametrize("shape", ["flat", "batch"])
@pytest.mark.parametrize("action, fields", [
    ("write_file", {"file_path": "references/a.md"}),
    ("remove_file", {"file_path": "references/a.md"}),
    ("remove_file", {"file_path": f"templates/{MARKER}"}),
    ("patch", {"file_path": "references/a.md"}),
    ("patch", {}),
    ("patch", {"file_path": "SKILL.md"}),
    ("patch", {"file_path": "../ignored.txt", "content": VALID_SKILL_CONTENT, "old_string": None,
               "new_string": None}),
], ids=["write", "remove", "remove-marker", "patch", "patch-no-path", "patch-skill-md", "rewrite-ignores-path"])
def test_an_approval_child_still_queues_a_path_replay_accepts(skills, action, fields, shape):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    with _child(mode="approval"):
        out = _dispatch(_file_call(shape, action, **fields))
    assert out["success"] is True and out["staged"] is True and len(_pending(root.parent)) == 1, out


@pytest.mark.parametrize("shape", ["flat", "batch"])
@pytest.mark.parametrize("gate", [False, True], ids=["direct", "write-approval"])
def test_the_parents_result_for_a_bad_file_path_is_unchanged(skills, gate, shape):
    """The early path check is the subagent's: the parent fails at the handler, or queues under write_approval."""
    _, cfg = skills
    assert _dispatch(_create())["success"] is True
    cfg["skills"]["write_approval"] = gate
    out = _dispatch(_file_call(shape, "write_file", file_path="../notes.txt"))
    if gate:
        assert out["success"] is True and out["staged"] is True, out
    else:
        assert out["success"] is False and ("batch aborted" in out["error"]) == (shape == "batch"), out


@pytest.mark.parametrize("file_path, queued", [("references/a.md", True), ("/SKILL.md", False)])
def test_a_childs_path_is_checked_for_a_skill_the_same_batch_creates(skills, file_path, queued):
    root, _ = skills
    # A patch, since the clobber guard already refuses a write_file that normalizes onto the new SKILL.md.
    patch = {**_PATCH, "name": "test-skill", "file_path": file_path}
    with _child(mode="approval"):
        out = _dispatch(_ops(_op("test-skill"), patch))
    assert out["success"] is queued and len(_pending(root.parent)) == int(queued), out

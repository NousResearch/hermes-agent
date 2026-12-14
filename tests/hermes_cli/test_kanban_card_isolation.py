"""K-A3 — per-card worktree isolation, explicit base, snapshot overlay, hash-proven sync.

Code cards used to run in whatever checkout the dispatcher resolved — the shared
hermes-agent checkout carrying every other lane's uncommitted diffs — so a card's
worker started on a dirty tree that silently mixed other lanes' work in.

Under test:
- a code card whose DECLARED workspace identifies a git repo is redirected into
  its own ``<repo>/.worktrees/<task-id>`` on ``wt/<task-id>`` with the explicit
  base recorded (column + ``worktree_isolated`` event + worker-context section);
- a dirty base is refused with ``dirty_base`` naming the dirty paths, unless the
  card DECLARES a snapshot (``Base: snapshot`` + ``Snapshot files:``), whose
  files are overlaid into the worktree with per-file sha256 proof;
- ``sync-install`` is plan-only by default, gated on the completion contract,
  and copies ONLY the card's changed files, verifying sha256 both sides;
- the source repo is never mutated by any of it: HEAD, the index/worktree
  status and the worktree registry only ever gain the card's own worktree.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_card_isolation as kci
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _warm_launcher_name_cache() -> None:
    """Warm the live-system guard's once-per-process launcher-name cache.

    The guard's subprocess check calls ``cli_launcher_names()`` for EVERY spawned
    command, and on a default-install host (the checkout inside the real home)
    that reads the install's manifest beside the checkout — which the per-test
    home-io guard then refuses. Collection imports this module before the guard
    fixture installs, so warming here keeps every git spawn below a cache hit
    instead of teaching each test to dodge the guard.
    """
    try:
        from pm.environments import cli_launcher_names

        cli_launcher_names()
    except Exception:
        pass  # a host with no manifest beside the checkout has nothing to warm


_warm_launcher_name_cache()


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    )


def _git_out(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _write(path: Path, text: str) -> None:
    """Write bytes verbatim: hashes below compare on-disk content, and text mode
    would translate ``\\n`` to CRLF on Windows and never match."""
    path.write_bytes(text.encode("utf-8"))


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)], check=True, capture_output=True, text=True,
    )
    (repo / "hermes_cli").mkdir()
    _write(repo / "hermes_cli" / "kanban_src.py", "def base():\n    return 1\n")
    _write(repo / "README.md", "base\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def _head(repo: Path) -> str:
    return _git_out(repo, "rev-parse", "HEAD")


def _status(repo: Path) -> str:
    return _git_out(repo, "status", "--porcelain")


def _source_status(repo: Path) -> str:
    """The source checkout's status minus its own ``.worktrees/`` container.

    A card's linked worktree necessarily shows up as one untracked directory in
    the source repo — that is the feature working, not source contamination, so
    the "the source is untouched" assertions below ignore exactly that entry and
    nothing else.
    """
    return "\n".join(
        line for line in _status(repo).splitlines() if ".worktrees" not in line
    )


def _worktrees(repo: Path) -> list[str]:
    return [line.split()[0] for line in _git_out(repo, "worktree", "list").splitlines()]


def _contract(repo: Path, *, base: str = "", files: str = "") -> dict:
    return {
        "mode": "code",
        "test_command": "scripts/run_tests.sh",
        "workspace": str(repo),
        "authorized_files": "hermes_cli/*.py",
        "verification_criteria": "tests green",
        "base": base,
        "snapshot_files": files,
    }


def _task(task_id: str, *, kind: str = "dir", ws: str = "", branch: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        id=task_id, body="Preflight: code\n", workspace_kind=kind,
        workspace_path=ws, branch_name=branch, worktree_base="",
    )


# --- probe and preflight -----------------------------------------------------


def test_probe_repo_clean_and_dirty(tmp_path):
    repo = _make_repo(tmp_path)
    clean = kci.probe_repo(repo)
    assert clean is not None and not clean.dirty and clean.status_known
    assert clean.head == _head(repo) and clean.dirty_count == 0

    _write(repo / "hermes_cli" / "kanban_src.py", "edited\n")
    _write(repo / "untracked.txt", "new\n")
    dirty = kci.probe_repo(repo)
    assert dirty is not None and dirty.dirty and dirty.dirty_count == 2
    assert "hermes_cli/kanban_src.py" in dirty.dirty_paths

    missing = kci.probe_repo(tmp_path / "not-a-repo")
    assert missing is None  # an unusable path never becomes a worktree base


def test_dirty_base_refusal_names_paths_and_fixes(tmp_path):
    repo = _make_repo(tmp_path)
    _write(repo / "hermes_cli" / "kanban_src.py", "indispensable wip\n")
    refusal = kci.isolation_preflight(
        f"Preflight: code\nWorkspace: {repo}\nTest command: scripts/run_tests.sh\n",
        "dir", str(repo),
    )
    assert refusal is not None
    assert refusal["code"] == kci.REFUSE_DIRTY_BASE
    assert refusal["dirty_count"] == 1
    assert "commit or stash" in refusal["detail"]
    assert "hermes_cli/kanban_src.py" in refusal["detail"]

    declared = kci.isolation_preflight(
        f"Preflight: code\nBase: snapshot\nWorkspace: {repo}\nTest command: scripts/run_tests.sh\n",
        "dir", str(repo),
    )
    assert declared is None  # a declared snapshot is accepted, not refused


def test_preflight_leaves_non_code_and_isolated_cards_alone(tmp_path):
    repo = _make_repo(tmp_path)
    _write(repo / "hermes_cli" / "kanban_src.py", "dirty\n")
    # Legacy cards (no marker) and read-only markers are untouched.
    for body in ("Just do the thing.", "Preflight: readonly\nDocs task."):
        assert kci.isolation_preflight(body, "dir", str(repo)) is None
    # A worktree-kind card is already isolated: the shared checkout's state is
    # irrelevant to it.
    assert kci.isolation_preflight("Preflight: code\n", "worktree", None) is None
    # A scratch card declares no repo.
    assert kci.isolation_preflight("Preflight: code\n", "scratch", None) is None


# --- isolation resolution ----------------------------------------------------


def test_resolve_isolation_creates_worktree_with_recorded_base(tmp_path):
    repo = _make_repo(tmp_path)
    head = _head(repo)
    tid = "t_iso1"

    iso = kci.resolve_isolation(_task(tid, ws=str(repo)), repo,
                                contract=_contract(repo))

    assert iso is not None
    assert iso.worktree == repo / ".worktrees" / tid
    assert iso.branch == f"wt/{tid}"
    assert iso.base == head
    assert iso.snapshot == ()
    # The worktree exists, on its own branch, at the recorded base.
    assert (iso.worktree / "hermes_cli" / "kanban_src.py").exists()
    assert _git_out(iso.worktree, "rev-parse", "HEAD") == head
    assert _git_out(iso.worktree, "rev-parse", "--abbrev-ref", "HEAD") == f"wt/{tid}"
    # The source repo gained exactly one worktree and nothing else.
    assert len(_worktrees(repo)) == 2
    assert _git_out(repo, "rev-parse", "HEAD") == head
    assert _source_status(repo) == ""


def test_two_cards_never_contaminate(tmp_path):
    repo = _make_repo(tmp_path)
    head = _head(repo)
    first = kci.resolve_isolation(_task("t_para_a", ws=str(repo)), repo, contract=_contract(repo))
    second = kci.resolve_isolation(_task("t_para_b", ws=str(repo)), repo, contract=_contract(repo))
    assert first is not None and second is not None
    assert first.worktree != second.worktree and first.branch != second.branch

    _write(first.worktree / "hermes_cli" / "kanban_src.py", "card A only\n")
    assert (second.worktree / "hermes_cli" / "kanban_src.py").read_text() == "def base():\n    return 1\n"
    assert (repo / "hermes_cli" / "kanban_src.py").read_text() == "def base():\n    return 1\n"
    # Both bases are the same explicit commit; neither moved the source HEAD.
    assert first.base == second.base == head
    assert len(_worktrees(repo)) == 3


def test_dirty_base_race_fails_the_claim_not_the_tree(tmp_path):
    """A repo that turned dirty between the preflight and the claim refuses."""
    repo = _make_repo(tmp_path)
    _write(repo / "hermes_cli" / "kanban_src.py", "dirty since the gate\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        kci.resolve_isolation(_task("t_race", ws=str(repo)), repo, contract=_contract(repo))
    assert len(_worktrees(repo)) == 1  # nothing was created


def test_declared_snapshot_overlay_is_hash_proven(tmp_path):
    repo = _make_repo(tmp_path)
    head = _head(repo)
    _write(repo / "hermes_cli" / "kanban_src.py", "indispensable wip\n")
    digest = hashlib.sha256(b"indispensable wip\n").hexdigest()
    contract = _contract(repo, base="snapshot", files="hermes_cli/*.py, missing.txt")

    iso = kci.resolve_isolation(_task("t_snap", ws=str(repo)), repo, contract=contract)

    assert iso is not None
    # The worktree is based on HEAD, the indispensable content is overlaid on top.
    assert iso.base == head
    assert (iso.worktree / "hermes_cli" / "kanban_src.py").read_text() == "indispensable wip\n"
    assert len(iso.snapshot) == 1
    assert iso.snapshot[0]["path"] == "hermes_cli/kanban_src.py"
    assert iso.snapshot[0]["sha256"] == digest
    assert iso.snapshot[0]["source"] == str(repo.resolve())
    # The source checkout keeps its own dirty file; the overlay only copied out.
    assert (repo / "hermes_cli" / "kanban_src.py").read_text() == "indispensable wip\n"
    assert _source_status(repo) == "M hermes_cli/kanban_src.py"


def test_declared_base_sha_cuts_the_branch_from_that_commit(tmp_path):
    repo = _make_repo(tmp_path)
    first = _head(repo)
    _write(repo / "README.md", "second\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "second")
    head = _head(repo)
    assert _source_status(repo) == ""

    iso = kci.resolve_isolation(
        _task("t_base", ws=str(repo)), repo, contract=_contract(repo, base=first),
    )
    assert iso is not None
    assert iso.base == first
    assert _git_out(iso.worktree, "rev-parse", "HEAD") == first
    # The second commit is not in this card's worktree.
    assert _git_out(iso.worktree, "merge-base", "HEAD", head) != head
    assert _git_out(repo, "rev-parse", "HEAD") == head


def test_worktree_kind_card_records_fork_point_base(tmp_path):
    repo = _make_repo(tmp_path)
    wt = repo / ".worktrees" / "wt-card"
    _git(repo, "worktree", "add", str(wt), "-b", "wt-card", "HEAD")
    _git(wt, "commit", "--allow-empty", "-m", "card work")
    fork = _git_out(wt, "merge-base", "wt-card", "HEAD")

    iso = kci.resolve_isolation(
        _task("wt-card", kind="worktree", ws=str(wt), branch="wt-card"),
        wt, contract=_contract(repo),
    )
    assert iso is not None
    assert iso.mode == "worktree-kind"
    assert iso.base == fork
    assert iso.repo_root == repo  # the main repo, not the worktree
    assert iso.worktree == wt


# --- dispatcher integration --------------------------------------------------


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _spawnable(monkeypatch):
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: (lambda name: True))


def _code_body(repo: Path, *, base: str = "", files: str = "") -> str:
    lines = [
        "Preflight: code",
        f"Workspace: {repo}",
        "Authorized files: hermes_cli/*.py",
        "Test command: scripts/run_tests.sh",
        "Verification criteria: tests green",
    ]
    if base:
        lines.append(f"Base: {base}")
    if files:
        lines.append(f"Snapshot files: {files}")
    return "\n".join(lines)


def test_dispatch_spawns_isolated_worktree_card(kanban_home, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    head = _head(repo)
    calls = []

    def spawn(task, workspace):
        calls.append((task.id, workspace))
        return 1234

    _spawnable(monkeypatch)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="isolate me", body=_code_body(repo),
                             assignee="libry", workspace_kind="dir", workspace_path=str(repo))
        result = kbd.dispatch_once(conn, spawn_fn=spawn, dry_run=False)
        assert result.preflight_blocked == []
        assert len(calls) == 1
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"
        # Isolated: worktree path, worktree kind, own branch, explicit base.
        assert task.workspace_path == str(repo / ".worktrees" / tid)
        assert task.workspace_kind == "worktree"
        assert task.branch_name == f"wt/{tid}"
        assert task.worktree_base == head
        assert calls[0][1] == str(repo / ".worktrees" / tid)
        events = [e for e in kb.list_events(conn, tid) if e.kind == "worktree_isolated"]
        assert len(events) == 1
        payload = events[0].payload or {}
        assert payload.get("base") == head
        assert payload.get("repo_root") == str(repo)
        # The worker context shows repo, branch/worktree, base and the install.
        context = kb.build_worker_context(conn, tid)
        assert "Isolation (K-A3" in context
        assert str(repo / ".worktrees" / tid) in context
        assert head in context
        assert "sync-install" in context
    # The source checkout is untouched.
    assert _git_out(repo, "rev-parse", "HEAD") == head
    assert _source_status(repo) == ""
    assert (repo / "hermes_cli" / "kanban_src.py").read_text() == "def base():\n    return 1\n"


def test_dispatch_refuses_dirty_base_and_keeps_lane(kanban_home, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    _write(repo / "hermes_cli" / "kanban_src.py", "indispensable wip\n")
    before_worktrees = _worktrees(repo)
    calls = []
    _spawnable(monkeypatch)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="mixed checkout", body=_code_body(repo),
                             assignee="libry", workspace_kind="dir", workspace_path=str(repo))
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 1, dry_run=False)
        assert result.preflight_blocked == [(tid, kci.REFUSE_DIRTY_BASE)]
        assert calls == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"  # no claim, no spawn
        assert task.workspace_path == str(repo)  # the card keeps the declared path
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1
        assert (events[0].payload or {}).get("code") == kci.REFUSE_DIRTY_BASE
        # The source checkout is untouched: no worktree was minted for the card.
        assert _worktrees(repo) == before_worktrees
        assert _git_out(repo, "rev-parse", "HEAD") == _head(repo)


def test_dispatch_snapshot_card_lands_with_overlay(kanban_home, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    head = _head(repo)
    _write(repo / "hermes_cli" / "kanban_src.py", "INDISPENSABLE_WIP = 'wip'\n")
    digest = hashlib.sha256(b"INDISPENSABLE_WIP = 'wip'\n").hexdigest()
    body = _code_body(repo, base="snapshot", files="hermes_cli/kanban_src.py")
    called = []

    def spawn(task, workspace):
        called.append(str(workspace))
        return 4321

    _spawnable(monkeypatch)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="snapshot card", body=body,
                             assignee="libry", workspace_kind="dir", workspace_path=str(repo))
        result = kbd.dispatch_once(conn, spawn_fn=spawn, dry_run=False)
        assert result.preflight_blocked == []
        worktree = repo / ".worktrees" / tid
        assert called == [str(worktree)]
        task = kb.get_task(conn, tid)
        assert task is not None and task.worktree_base == head
        assert (worktree / "hermes_cli" / "kanban_src.py").read_text() == "INDISPENSABLE_WIP = 'wip'\n"
        events = [e for e in kb.list_events(conn, tid) if e.kind == "worktree_isolated"]
        snapshot = (events[0].payload or {}).get("snapshot") or []
        assert [entry["path"] for entry in snapshot] == ["hermes_cli/kanban_src.py"]
        assert snapshot[0]["sha256"] == digest
    assert _git_out(repo, "rev-parse", "HEAD") == head


# --- repo → install sync -----------------------------------------------------


def _source_and_install(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "repo"
    install = tmp_path / "install-ws"
    (source / "hermes_cli").mkdir(parents=True)
    (install / "hermes_cli").mkdir(parents=True)
    _write(source / "hermes_cli" / "kanban_new.py", "# new\n")
    _write(install / "hermes_cli" / "kanban_new.py", "# old\n")
    _write(install / "sentinel.txt", "do not touch\n")
    return source, install


def test_sync_install_plan_writes_nothing_and_hashes_both_sides(tmp_path):
    source, install = _source_and_install(tmp_path)
    entries = kci.sync_install_plan(source, install, ["hermes_cli/kanban_new.py", "hermes_cli/missing.py"])
    by_path = {e.path: e for e in entries}
    assert by_path["hermes_cli/kanban_new.py"].action == "planned"
    assert by_path["hermes_cli/kanban_new.py"].install_before == hashlib.sha256(b"# old\n").hexdigest()
    assert by_path["hermes_cli/missing.py"].action == "missing"
    # Plan-only: nothing moved, including the unrelated file.
    assert (install / "hermes_cli" / "kanban_new.py").read_text() == "# old\n"
    assert (install / "sentinel.txt").read_text() == "do not touch\n"


def test_sync_install_apply_only_touches_the_cards_files(tmp_path):
    source, install = _source_and_install(tmp_path)
    entries = kci.sync_install_apply(source, install, ["hermes_cli/kanban_new.py"])
    entry = entries[0]
    assert entry.action == "copied"
    assert entry.source_sha256 == entry.install_after == hashlib.sha256(b"# new\n").hexdigest()
    assert (install / "hermes_cli" / "kanban_new.py").read_text() == "# new\n"
    # The install's other files are untouched — only the card's file set copies.
    assert (install / "sentinel.txt").read_text() == "do not touch\n"
    # A path escaping the source root is never guessed.
    escaped = kci.sync_install_apply(source, install, ["../outside.py"])
    assert escaped[0].action == "missing"
    assert not (tmp_path / "outside.py").exists()


def test_sync_install_apply_rejects_corrupted_destination(tmp_path, monkeypatch):
    """A torn/foreign destination must fail loudly, never be reported as copied."""
    source, install = _source_and_install(tmp_path)
    target = install / "hermes_cli" / "kanban_new.py"
    real_write = Path.write_bytes

    def torn_write(self, data):
        real_write(self, data)
        if self == target:  # post-write corruption, e.g. a truncated/failed copy
            real_write(self, data + b"\n")

    monkeypatch.setattr(Path, "write_bytes", torn_write)
    with pytest.raises(RuntimeError, match="does not match its source sha256"):
        kci.sync_install_apply(source, install, ["hermes_cli/kanban_new.py"])
    # The apply aborted instead of returning an entry claiming "copied": the
    # destination holds different bytes than the card's source file.
    assert target.read_bytes() != (source / "hermes_cli" / "kanban_new.py").read_bytes()
    # The source repo is untouched by the failed apply.
    assert (source / "hermes_cli" / "kanban_new.py").read_text() == "# new\n"


def test_sync_install_cli_exits_non_zero_and_writes_nothing_on_hash_mismatch(
        tmp_path, monkeypatch, capsys):
    from hermes_cli import kanban as kc

    install = tmp_path / "install"
    install.mkdir()
    task = SimpleNamespace(id="t_sync", workspace_path=str(tmp_path / "repo"),
                           completion_contract="local-only", status="done")
    appended = []
    monkeypatch.setattr(kc.kb, "get_task", lambda conn, tid: task)
    monkeypatch.setattr(kc.kb, "_latest_event", lambda conn, tid, kind: None)
    monkeypatch.setattr(kc.kb, "list_runs", lambda conn, tid: [
        SimpleNamespace(metadata={"changed_files": ["hermes_cli/x.py"]}),
    ])
    monkeypatch.setattr(kc.kb, "_append_event",
                        lambda conn, tid, kind, payload: appended.append((kind, payload)))
    monkeypatch.setattr(kc.kbc, "connect_closing", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(kci, "install_workspace", lambda repo: install)

    def boom(source, root, files):
        raise RuntimeError("sync apply: destination 'hermes_cli/x.py' "
                           "does not match its source sha256")
    monkeypatch.setattr(kci, "sync_install_apply", boom)

    rc = kc._cmd_sync_install(
            argparse.Namespace(task_id="t_sync", yes=True, force=False, json=False))
    assert rc == 1
    err = capsys.readouterr().err
    assert "apply failed" in err and "does not match" in err
    assert appended == []  # no install_synced success event after a failed apply


def test_sync_gate_matrix():
    running_local = SimpleNamespace(completion_contract="local-only", status="running")
    allowed, reason = kci.sync_gate(running_local)
    assert not allowed and "local-only" in reason
    assert kci.sync_gate(SimpleNamespace(completion_contract="local-only", status="done"))[0]
    assert kci.sync_gate(SimpleNamespace(completion_contract="Roger364/hermes-agent", status="running"))[0]
    assert kci.sync_gate(SimpleNamespace(completion_contract=None, status="review"))[0] is False


def test_install_workspace_resolves_the_live_generation(tmp_path, monkeypatch):
    from pm import environments as pm_env
    root = tmp_path / "repo"
    root.mkdir()
    env = tmp_path / "installs" / "state" / "environments" / "deadbeef"
    (env / "workspace").mkdir(parents=True)
    state = env.parent.parent
    monkeypatch.setattr(pm_env, "selected_venv", lambda _root: env / "venv")
    monkeypatch.setattr(pm_env, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(pm_env, "install_state_dir", lambda _root: state)
    assert kci.install_workspace(root) == env / "workspace"
    # A launcher-named install state process never resolves the real install.
    monkeypatch.setattr(pm_env, "named_install_state_dir", lambda: tmp_path / "named")
    assert kci.install_workspace(root) is None
    # A venv outside the install's environments/ (e.g. the repo's own .venv) is
    # not an install workspace.
    monkeypatch.setattr(pm_env, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(pm_env, "selected_venv", lambda _root: root / ".venv")
    assert kci.install_workspace(root) is None


def test_contract_markers_parse():
    from hermes_cli.kanban_card_preflight import parse_contract
    contract = parse_contract(_code_body(Path("/repo"), base="snapshot", files="a.py, b/*.py"))
    assert contract["base"] == "snapshot"
    assert contract["snapshot_files"] == "a.py, b/*.py"
    assert kci.split_declared_paths(contract["snapshot_files"]) == ("a.py", "b/*.py")
    assert kci.declared_base({"base": "a" * 40}) == ("sha", "a" * 40)
    assert kci.declared_base({"base": "HEAD"}) == ("head", "")
    assert kci.declared_base({}) == ("head", "")
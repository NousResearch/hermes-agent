"""Per-run worktree isolation for cron jobs (``worktree: true``).

Each run of a job whose ``workdir`` is inside a git repo gets its own disposable worktree off the
repo's HEAD: the agent's tools and context files see that tree, never the shared checkout. A run
that leaves work behind is kept for review (archived, branch kept); a clean run is reclaimed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
import sys

import pytest

from tests.cron import test_cron_workdir as workdir_tests
from tests.cron.test_cron_workdir import _run_owned_job


def _git(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    (root / "app.txt").write_text("v1\n", encoding="utf-8")
    _git(root, "add", "app.txt")
    _git(root, "commit", "-q", "-m", "init")
    # An unsaved edit in the main checkout that no run may see or touch.
    (root / "app.txt").write_text("v1\nunsaved main edit\n", encoding="utf-8")
    return root


def test_run_requires_local_committed_directory_and_keeps_live_users(repo):
    from cron.scheduler_run_worktree import RunWorktreeError, close_run_worktree, open_run_worktree
    from hermes_cli.worktree_ops import _worktree_lock_is_live
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

    token = set_terminal_scope({"TERMINAL_ENV": "ssh"})
    try:
        with pytest.raises(RunWorktreeError, match="local terminal"):
            open_run_worktree({"id": "remote"}, str(repo), None)
    finally:
        reset_terminal_scope(token)
    missing = repo / "untracked"
    missing.mkdir()
    with pytest.raises(RunWorktreeError, match="directory"):
        open_run_worktree({"id": "missing"}, str(missing), None)
    info = open_run_worktree({"id": "busy"}, str(repo), None)
    assert _worktree_lock_is_live(str(repo), info["path"]) == "live"
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=info["path"],
                            stdin=subprocess.DEVNULL)
    try:
        assert "process" in (close_run_worktree(info) or "")
        assert Path(info["path"], "app.txt").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_outgoing_file_survives_archival_for_queued_delivery(repo):
    from cron.scheduler import _CronRunScope
    from cron.scheduler_run_worktree import open_run_worktree
    from gateway.platforms.base import BasePlatformAdapter

    scope = object.__new__(_CronRunScope)
    scope.worktree = open_run_worktree({"id": "report"}, str(repo), None)
    report = Path(scope.worktree["path"], "report.pdf")
    report.write_bytes(b"report contents")
    reply = scope.annotate_response(f"Attached\nMEDIA:{report}")
    assert not report.exists()
    media, _ = BasePlatformAdapter.extract_media(reply)
    assert Path(media[0][0]).read_bytes() == b"report contents"


def _install_writing_agent(monkeypatch, observed: dict, edits: dict):
    """The stock stubs, with an agent that edits its task cwd when the job asks it to."""
    workdir_tests.TestRunJobTerminalCwd._install_stubs(monkeypatch, {})
    from pathlib import Path

    class EditingAgent:
        def __init__(self, **kwargs):
            pass

        def run_conversation(self, *_a, task_id=None, **_kw):
            from tools.terminal_tool import get_session_cwd

            cwd = get_session_cwd(task_id)
            job_id = task_id.split(":")[1]
            observed[job_id] = {"cwd": cwd, "app": Path(cwd, "app.txt").read_text(encoding="utf-8")}
            if edits.get(job_id):
                Path(cwd, "app.txt").write_text(edits[job_id], encoding="utf-8")
            return {"final_response": "done", "messages": [{"role": "assistant", "content": "done"}]}

        def get_activity_summary(self):
            return {"seconds_since_activity": 0.0}

    fake_mod = type(sys)("run_agent")
    fake_mod.AIAgent = EditingAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_mod)


def test_each_run_works_in_its_own_tree_and_only_clean_runs_are_reclaimed(monkeypatch, tmp_path, repo):
    observed: dict = {}
    _install_writing_agent(monkeypatch, observed, {"edits": "v1\nlane A change\n"})
    from pathlib import Path

    for job_id in ("edits", "reads"):
        ok, output, *_ = _run_owned_job(
            {"id": job_id, "name": job_id, "workdir": str(repo), "worktree": True,
             "schedule_display": "manual"}, tmp_path)
        assert ok is True, output

    edits, reads = observed["edits"], observed["reads"]
    # Neither run worked in the shared checkout, and each had its own tree from the committed HEAD.
    assert Path(edits["cwd"]).parent == repo / ".worktrees"
    assert Path(reads["cwd"]).parent == repo / ".worktrees"
    assert edits["cwd"] != reads["cwd"]
    assert edits["app"] == reads["app"] == "v1\n"
    # The main checkout's unsaved edit survives untouched; the run's edit never reached it.
    assert (repo / "app.txt").read_text(encoding="utf-8") == "v1\nunsaved main edit\n"
    # The clean run is reclaimed: tree and branch gone.
    assert not Path(reads["cwd"]).exists()
    branches = _git(repo, "branch", "--list", "hermes-cron/*", "--format=%(refname:short)").split()
    assert not any(Path(reads["cwd"]).name in b for b in branches)
    # The run with work is retained for review: its branch stays and its edit is restorable.
    assert any(Path(edits["cwd"]).name in b for b in branches)
    archived = _git(repo, "for-each-ref", "--format=%(refname)", "refs/hermes/archive/").split()
    assert any(Path(edits["cwd"]).name in ref for ref in archived)


def test_isolation_is_refused_where_it_cannot_hold_and_a_run_never_falls_back(monkeypatch, tmp_path, repo):
    import json
    import shutil

    from cron import jobs
    from tools.cronjob_tools import cronjob

    monkeypatch.setattr(jobs, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", tmp_path / "cron" / "output")
    plain = tmp_path / "plain"
    plain.mkdir()

    refused = json.loads(cronjob(action="create", schedule="every 1h", prompt="p", workdir=str(plain),
                                 worktree=True))
    assert refused["success"] is False and "git repository" in refused["error"]
    assert "workdir" in json.loads(cronjob(action="create", schedule="every 1h", prompt="p",
                                           worktree=True))["error"]

    created = json.loads(cronjob(action="create", schedule="every 1h", prompt="p", workdir=str(repo),
                                 worktree=True))
    assert created["success"] is True and created["job"]["worktree"] is True
    job_id = created["job_id"]
    # Clearing the workdir under an isolated job would silently drop the isolation: refused.
    assert json.loads(cronjob(action="update", job_id=job_id, workdir=""))["success"] is False

    # The repo stops being one: the run fails with the reason and never runs in the plain dir.
    observed: dict = {}
    _install_writing_agent(monkeypatch, observed, {})
    shutil.rmtree(repo / ".git")
    ok, _output, _response, error = _run_owned_job(jobs.get_job(job_id), tmp_path)
    assert ok is False and "git repository" in error
    assert observed == {}

    off = json.loads(cronjob(action="update", job_id=job_id, worktree=False))
    assert off["success"] is True and "worktree" not in off["job"]

"""The completion gate: a claim must be true of the tree the consumer loads."""
import json
import os
import subprocess

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_load_path import claims_from, declared_target, verify

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
}


def git(cwd, *args):
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True,
                          env=dict(os.environ, **GIT_ENV), check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def repo(path, files):
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    for name, text in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    return git(path, "rev-parse", "HEAD")


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(root))
    kb.init_db()
    return root


def complete(tid, **kwargs):
    with connect() as conn:
        ok = kb.complete_task(conn, tid, **kwargs)
        task = kb.get_task(conn, tid)
        events = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='load_path_acceptance'", (tid,))]
        return ok, task, events


# --- the three shapes from the night this was filed -------------------------


@pytest.mark.platforms("posix")
def test_branch_in_a_worktree_of_the_loaded_plugin_is_refused_until_loaded(home):
    """Registry-guard replay: committed on a branch the plugin host never imports."""
    plugin = home / "plugins" / "hermes-project-stewardship"
    repo(plugin, {"src/service.py": "def enable(project_id):\n    return True\n"})
    worktree = home / "worktrees" / "registry-id-guard"
    git(plugin, "worktree", "add", "-q", "-b", "fix/registry-id-guard", str(worktree))
    (worktree / "src/service.py").write_text(
        "def enable(project_id):\n    raise SystemError('unknown project')\n"
    )
    git(worktree, "commit", "-qam", "guard")
    sha = git(worktree, "rev-parse", "HEAD")

    with connect() as conn:
        tid = kb.create_task(conn, title="guard", workspace_path=str(worktree))
    ok, task, events = complete(tid, summary="the plugin now refuses an unknown project id",
                                metadata={"changed_files": ["src/service.py"], "commit": sha})

    assert ok is False
    assert task.status != "done"
    assert task.last_failure_error.startswith("completion_refused: claimed")
    assert sha in task.last_failure_error
    assert str(plugin.resolve()) in task.last_failure_error
    assert "loaded HEAD does not contain it" in task.last_failure_error
    assert events and events[-1]["ok"] is False
    assert events[-1]["roots"], "the receipt names the trees it compared"

    # Cherry-picked into the tree the host imports, the same claim passes.
    git(plugin, "cherry-pick", sha)
    ok, task, events = complete(tid, summary="guard landed in the loaded plugin",
                                metadata={"changed_files": ["src/service.py"], "commit": sha})
    assert ok is True, task.last_failure_error
    assert task.status == "done"


@pytest.mark.platforms("posix")
def test_a_sha_no_tree_knows_is_refused(home):
    """t_2a05be7d replay: 're-landed as a commit' with no such sha."""
    workspace = home / "ws"
    repo(workspace, {"app.py": "x = 1\n"})
    with connect() as conn:
        tid = kb.create_task(conn, title="reland", workspace_path=str(workspace))
    ok, task, events = complete(tid, summary="re-landed as a commit",
                                metadata={"commit": "0" * 40})
    assert ok is False
    assert "no loaded tree has that commit object" in task.last_failure_error
    assert events[-1]["ok"] is False


@pytest.mark.platforms("posix")
def test_uncommitted_edit_at_the_load_path_is_refused(home):
    """Settings-guard replay: a working-tree edit a plugin re-clone would erase."""
    plugin = home / "plugins" / "hermes-project-stewardship"
    repo(plugin, {"src/api/server.py": "def patch_settings():\n    return 409\n"})
    (plugin / "src/api/server.py").write_text("def patch_settings():\n    return 200\n")

    with connect() as conn:
        tid = kb.create_task(conn, title="settings", workspace_path=str(plugin))
    ok, task, events = complete(tid, summary="the settings guard is fixed",
                                metadata={"changed_files": ["src/api/server.py"]})
    assert ok is False
    assert "working tree is not committed" in task.last_failure_error
    assert str(plugin.resolve()) in task.last_failure_error
    assert events[-1]["ok"] is False

    # Committed, the same claim is true of the loaded tree.
    git(plugin, "commit", "-qam", "fix")
    ok, _task, _events = complete(tid, summary="the settings guard is fixed and committed",
                                  metadata={"changed_files": ["src/api/server.py"]})
    assert ok is True


# --- no false positives on the ordinary path --------------------------------


@pytest.mark.platforms("posix")
def test_repo_card_that_commits_and_pushes_is_not_refused(home):
    workspace = home / "ws"
    repo(workspace, {"bin/rioctl": "#!/bin/sh\n"})
    (workspace / "bin/rioctl").write_text("#!/bin/sh\necho rioctl\n")
    git(workspace, "commit", "-qam", "feat: rioctl")
    sha = git(workspace, "rev-parse", "HEAD")

    with connect() as conn:
        tid = kb.create_task(conn, title="cli", workspace_path=str(workspace))
    ok, task, events = complete(
        tid, summary="rioctl lands on its own branch",
        metadata={"changed_files": ["bin/rioctl"], "commit": sha, "tests_run": 3})
    assert ok is True
    assert task.status == "done"
    assert events and events[-1]["ok"] is True


@pytest.mark.platforms("posix")
def test_commit_that_is_an_ancestor_but_not_head_is_not_refused(home):
    """A card that lands an earlier commit, with later work on top, still passes."""
    workspace = home / "ws"
    repo(workspace, {"a.py": "1\n"})
    (workspace / "a.py").write_text("2\n")
    git(workspace, "commit", "-qam", "one")
    first = git(workspace, "rev-parse", "HEAD")
    (workspace / "a.py").write_text("3\n")
    git(workspace, "commit", "-qam", "two")

    with connect() as conn:
        tid = kb.create_task(conn, title="stacked", workspace_path=str(workspace))
    ok, _task, _events = complete(tid, summary="landed", metadata={"commit": first})
    assert ok is True


@pytest.mark.platforms("posix")
def test_no_structured_claims_is_never_refused(home):
    workspace = home / "ws"
    repo(workspace, {"a.py": "1\n"})
    with connect() as conn:
        tid = kb.create_task(conn, title="prose only", workspace_path=str(workspace))
    ok, _task, events = complete(tid, summary="200 OK on /dashboard, 3 endpoints checked",
                                 metadata={"tests_run": 4, "findings": ["healthy"]})
    assert ok is True
    assert not events, "nothing to check means no gate event either"


# --- the escape hatch is explicit, and never silent --------------------------


@pytest.mark.platforms("posix")
def test_declared_load_path_is_compared_against(tmp_path, home):
    archive = tmp_path / "archive"
    archive_sha = repo(archive, {"exports/old.json": "{}\n"})
    workspace = home / "ws"
    repo(workspace, {"a.py": "1\n"})
    with connect() as conn:
        tid = kb.create_task(
            conn, title="archive", workspace_path=str(workspace),
            body=f"Republish a frozen export.\n\nload-path: {archive}\n")
    ok, task, _events = complete(tid, summary="export published",
                                 metadata={"changed_files": ["exports/old.json"],
                                           "commit": archive_sha})
    assert ok is True
    assert task.status == "done"


@pytest.mark.platforms("posix")
def test_a_declared_target_that_does_not_exist_is_refused(tmp_path, home):
    workspace = home / "ws"
    repo(workspace, {"a.py": "1\n"})
    missing = tmp_path / "nowhere"
    with connect() as conn:
        tid = kb.create_task(conn, title="nowhere", workspace_path=str(workspace),
                             body=f"load-path: {missing}\n")
    ok, task, _events = complete(tid, summary="done", metadata={"changed_files": ["a.py"]})
    assert ok is False
    assert str(missing) in task.last_failure_error


@pytest.mark.platforms("posix")
def test_repo_card_commit_on_a_pushed_branch_is_not_refused(home):
    """The ordinary PR flow: work committed on its own branch in a shared checkout."""
    workspace = home / "ws"
    repo(workspace, {"app.py": "1\n"})
    git(workspace, "checkout", "-q", "-b", "wt/card")
    (workspace / "app.py").write_text("2\n")
    git(workspace, "commit", "-qam", "card work")
    sha = git(workspace, "rev-parse", "HEAD")
    git(workspace, "checkout", "-q", "main")  # the checkout moves on; the branch carries the work

    with connect() as conn:
        tid = kb.create_task(conn, title="branch card", workspace_path=str(workspace))
    ok, task, _events = complete(tid, summary="PR opened from wt/card",
                                 metadata={"changed_files": ["app.py"], "head_sha": sha,
                                           "published_pr": "https://github.com/acme/repo/pull/1"})
    assert ok is True, task.last_failure_error


@pytest.mark.platforms("posix")
def test_force_is_the_only_bypass(home):
    plugin = home / "plugins" / "p"
    repo(plugin, {"src/x.py": "1\n"})
    (plugin / "src/x.py").write_text("2\n")
    with connect() as conn:
        tid = kb.create_task(conn, title="forced", workspace_path=str(plugin))
    with connect() as conn:
        assert kb.complete_task(conn, tid, summary="done", force=True,
                                metadata={"changed_files": ["src/x.py"]}) is True


# --- claim parsing -----------------------------------------------------------


def test_claims_ignore_artifacts_globs_and_prose():
    claims = claims_from({
        "changed_files": ["src/a.py", "/tmp/report.pdf", "*.png", "~/notes.md", "../up/x.py"],
        "commit": "abc1234",
        "tests_run": 4,
        "summary": "0" * 40,
    })
    assert [(c.kind, c.value) for c in claims] == [("path", "src/a.py"), ("commit", "abc1234")]


def test_claims_read_the_plural_handoff_keys_workers_actually_write():
    claims = claims_from({"files": ["src/a.py"], "commits": ["abc1234", "def5678"]})
    assert [(c.kind, c.value) for c in claims] == [
        ("path", "src/a.py"), ("commit", "abc1234"), ("commit", "def5678")]


def test_declared_target_reads_body_and_metadata():
    assert declared_target("hello\nload-path: /srv/archive\n", None) == "/srv/archive"
    assert declared_target("hello\n`load-path: /srv/archive`\n", None) == "/srv/archive"
    assert declared_target("no declaration", {"load_path": "/srv/x"}) == "/srv/x"
    assert declared_target("no declaration", None) is None


def test_verify_fails_open_without_a_workspace_or_claims():
    verdict = verify(workspace=None, body=None, metadata={"changed_files": ["a.py"]})
    assert verdict.ok is True

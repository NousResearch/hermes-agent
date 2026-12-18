"""``session.branch`` with ``worktree``: the fork gets its own checkout of the parent's commit, or no fork at all."""

import contextlib
import subprocess
import threading
import types

import pytest

from tui_gateway import server


@pytest.fixture
def branch_env(monkeypatch, tmp_path):
    """A live parent session over a scripted profile store; the git work is real."""
    created = []

    class ProfileDB:
        sessions = messages = property(lambda self: self)

        def __init__(self, db_path=None):
            pass

        def get_title(self, _key):
            return "parent"

        def next_title_in_lineage(self, current):
            return f"{current} (branch)"

        def create(self, spec):
            created.append(spec)

        def append_batch(self, session_id, messages, **kwargs):
            return types.SimpleNamespace(outcomes=())

        def set_title(self, key, title, **kwargs):
            return True

        set_auto_title = set_title

        def get(self, key):
            return types.SimpleNamespace(id=key, cwd=created[-1].cwd if created else None, git_branch=None,
                                         git_repo_root=None, system_prompt=None)

        def update_cwd(self, *a, **k):
            return None

        def close(self):
            return None

    class FakeAgent:
        model = "test-model"
        session_id = None

    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_db", lambda: ProfileDB())
    real_for, real_beside = server._persistence_for, server._persistence_beside
    monkeypatch.setattr(server, "_persistence_beside", lambda db: db if isinstance(db, ProfileDB) else real_beside(db))
    monkeypatch.setattr(server, "_persistence_for",
                        lambda db: contextlib.nullcontext(db) if isinstance(db, ProfileDB) else real_for(db))
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *a, **k: (None, None))
    monkeypatch.setattr(server, "_make_agent", lambda *a, **k: FakeAgent())
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: {})
    monkeypatch.setattr(server, "_clear_session_context", lambda *a, **k: None)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_register_session_cwd", lambda *a, **k: None)
    monkeypatch.setattr(server, "_attach_worker", lambda *a, **k: None)

    def start(cwd):
        server._sessions["parent"] = {
            "session_key": "parent-key", "history_lock": threading.Lock(), "running": False, "cols": 80,
            "profile_home": None, "source": "tui", "agent": FakeAgent(), "created_at": 1.0, "last_active": 1.0,
            "cwd": str(cwd), "explicit_cwd": True,
            "history": [{"role": "user", "content": "first ask"}, {"role": "assistant", "content": "first reply"},
                        {"role": "user", "content": "second ask"}, {"role": "assistant", "content": "second reply"}]}

    yield types.SimpleNamespace(start=start, created=created)
    for key in list(server._sessions):
        server._sessions.pop(key, None)


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=cwd,
                          check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def _branch(count=None):
    params = {"session_id": "parent", "worktree": True, **({"count": count} if count else {})}
    return server.handle_request({"id": "b1", "method": "session.branch", "params": params})


def test_fork_from_older_turn_gets_prefix_and_its_own_checkout_of_the_shown_commit(branch_env, tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "one")
    shown = _git(repo, "rev-parse", "HEAD")
    (repo / "pkg" / "a.txt").write_text("edited, not committed\n", encoding="utf-8")
    branch_env.start(repo / "pkg")

    reply = _branch(count=2)

    assert "result" in reply, reply
    result = reply["result"]
    tree = result["worktree"]
    assert [m["text"] for m in result["messages"]] == ["first ask", "first reply"]
    assert tree["base_sha"] == shown and tree["source_branch"] == "main" and tree["dirty"] is True
    assert tree["cwd"] == str(repo / ".worktrees" / tree["path"].rsplit("/", 1)[-1] / "pkg")
    assert server._sessions[result["session_id"]]["cwd"] == tree["cwd"]
    assert branch_env.created[0].cwd == tree["cwd"]
    assert _git(tree["cwd"], "rev-parse", "HEAD") == shown
    assert (repo / ".worktrees").is_dir() and "\n" not in _git(repo, "rev-parse", "--abbrev-ref", "HEAD")


def test_fork_whose_checkout_fails_creates_no_chat(branch_env, tmp_path):
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    branch_env.start(plain)

    reply = _branch(count=2)

    assert reply["error"]["code"] == 4095, reply
    assert "no fork was made" in reply["error"]["message"]
    assert list(server._sessions) == ["parent"] and branch_env.created == []

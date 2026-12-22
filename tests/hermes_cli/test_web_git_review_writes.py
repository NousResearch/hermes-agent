"""Review-pane writes on a non-local terminal backend run the repository's own programs only on request.

Real repositories and real ``git`` through the authenticated routes; every hook script and configured
program only appends its name to a marker file.
"""

import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import web_server

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient

pytestmark = [pytest.mark.skipif(shutil.which("git") is None, reason="git required"), pytest.mark.platforms("posix")]

HOOKS = ("post-index-change", "reference-transaction", "post-checkout", "pre-commit", "commit-msg", "post-commit", "pre-push")
COMMIT_HOOKS = ["commit-msg", "post-commit", "post-index-change", "pre-commit", "reference-transaction"]
PUSH_HOOKS = ["post-index-change", "pre-push", "reference-transaction"]


def _git(repo: Path, *args: str) -> str:
    env = {"HOME": str(repo.parent), "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull}
    pins = ("-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=always", "-c", "user.name=t", "-c", "user.email=t@t")
    return subprocess.run(["git", *pins, *args], cwd=repo, check=True, capture_output=True, text=True, env=env).stdout


def _script(path: Path, ran: Path, then: str = "exit 0") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{path.name}' >> '{ran}'\n{then}\n", encoding="utf-8")
    path.chmod(0o755)


class Repo:
    """A changed repository, one commit ahead of a bare origin that a stand-in ssh reaches."""

    def __init__(self, base: Path):
        self.root, self.origin, self.ran_file, self.program = base / "repo", base / "origin.git", base / "ran", base / "program"
        self.root.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "init")
        self.git("clone", "-q", "--bare", str(self.root), str(self.origin))
        self.git("remote", "add", "origin", f"ssh://host{self.origin}")
        self.git("commit", "-q", "--allow-empty", "-m", "ahead")
        (self.root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        (self.root / ".gitattributes").write_text("*.txt filter=probe\n", encoding="utf-8")
        _script(self.program, self.ran_file, "exec cat")

    def git(self, *args: str) -> str:
        return _git(self.root, *args)

    def hooks(self, *names: str, at: str = ".git/hooks") -> None:
        for name in names:
            _script(self.root / at / name, self.ran_file)

    def ran(self) -> list[str]:
        return sorted(set(self.ran_file.read_text(encoding="utf-8").split())) if self.ran_file.exists() else []

    def pushed(self) -> bool:
        return _git(self.origin, "rev-parse", "main") == self.git("rev-parse", "HEAD")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


@pytest.fixture
def repo(tmp_path, monkeypatch):
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nfor last; do :; done\nexec sh -c "$last"\n', encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(ssh))
    return Repo(tmp_path)


def _configure(name: str, profile_home: Path | None = None) -> None:
    from hermes_constants import get_hermes_home
    home = profile_home or get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(f"terminal:\n  backend: {name}\n", encoding="utf-8")


@contextmanager
def _turn():
    """A turn of the chat ``chat``, bound by the real turn preparation and stopped before it needs an agent."""
    from tui_gateway import server
    chat = server._sessions["chat"]
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)

    def stop(_sid):
        raise InterruptedError

    with patch.object(server, "_wire_callbacks", stop), pytest.raises(InterruptedError):
        server._prepare_turn_input("chat", chat, turn, "hello", [])
    try:
        yield
    finally:
        server._release_turn_scopes("chat", chat, turn)
        server._release_profile_runtime_scope_tokens(turn.scopes.profile)


def _open_chat(monkeypatch, profile_home: Path | None = None) -> None:
    from tui_gateway import server
    monkeypatch.setitem(server._sessions, "chat", {
        "session_key": "chat-key", "history": [], "history_lock": threading.Lock(),
        **({"profile_home": str(profile_home)} if profile_home else {})})


def _shown_backend() -> str:
    from tui_gateway import server
    return server._session_info(None, server._sessions["chat"])["terminal_backend"]


def _backend(monkeypatch, name: str, profile_home: Path | None = None) -> None:
    """Configure *name*, and open the chat ``chat`` in this process, which has run a turn under it."""
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    _configure(name, profile_home)
    _open_chat(monkeypatch, profile_home)
    with _turn():
        pass


def _write(client, repo, action, programs=None, profile=None, **chat):
    route, _, push = action.partition("+")
    body = {"path": str(repo.root), **({"message": "change", "push": bool(push)} if route == "commit" else {}),
            **({"programs": programs} if programs else {}), **(chat or {"session_id": "chat"})}
    return client.post(f"/api/git/review/{route}", json=body, params={"profile": profile} if profile else {})


def _asked(response) -> tuple[list[str], list[str]]:
    detail = response.json()["detail"]
    assert response.status_code == 409 and detail["code"] == "review_programs", detail
    # What a client that cannot ask shows.
    assert "terminal backend is known to be local" in detail["message"] and "git in a terminal" in detail["message"]
    return detail["hooks"], detail["settings"]


@pytest.mark.parametrize("action, hooks", [
    ("stage", ["post-index-change"]),
    ("unstage", ["post-index-change", "reference-transaction"]),
    ("revert", ["post-checkout", "post-index-change"]),
    ("commit", COMMIT_HOOKS),
    ("commit+push", sorted({*COMMIT_HOOKS, *PUSH_HOOKS})),
    ("push", PUSH_HOOKS),
])
def test_hook_scripts_run_only_on_request(client, repo, monkeypatch, action, hooks):
    _backend(monkeypatch, "docker")
    repo.hooks(*HOOKS)
    before = repo.git("status", "--porcelain"), repo.git("rev-parse", "HEAD")

    assert _asked(_write(client, repo, action)) == (hooks, [])
    assert _write(client, repo, action, programs="yes").status_code == 422
    assert (repo.git("status", "--porcelain"), repo.git("rev-parse", "HEAD")) == before
    assert not repo.pushed()

    assert _write(client, repo, action, programs="skip").json() == {"ok": True}
    assert repo.pushed() == action.endswith("push")
    assert repo.ran() == []

    (repo.root / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    repo.git("commit", "-q", "--allow-empty", "-m", "more")
    assert _write(client, repo, action, programs="run").json() == {"ok": True}
    assert repo.ran() and set(repo.ran()) <= set(hooks)
    assert action not in ("commit", "commit+push") or "pre-commit" in repo.ran()
    assert not action.endswith("push") or "pre-push" in repo.ran()


@pytest.mark.parametrize("action, key", [
    ("stage", "filter.probe.clean"),
    ("unstage", "filter.probe.clean"),
    ("revert", "filter.probe.smudge"),
    ("commit", "filter.lfs.process"),  # Git LFS set up in this repository only
    ("commit", "gpg.program"),
    ("commit", "gpg.ssh.program"),
    ("push", "remote.origin.receivepack"),
    ("push", "hook.probe.command"),
    ("push", "lfs.customtransfer.probe.path"),
    ("create-pr", "remote.origin.receivepack"),
    ("revert", "remote.origin.uploadpack"),  # a partial clone fetches what a checkout misses
])
def test_program_named_in_settings_cannot_be_skipped(client, repo, monkeypatch, action, key):
    _backend(monkeypatch, "docker")
    repo.git("config", key, str(repo.program))
    repo.git("config", "commit.gpgsign", "true") if key.startswith("gpg.") else None
    repo.git("config", "remote.origin.promisor", "true") if key.endswith(".uploadpack") else None

    for programs in (None, "skip"):
        assert _asked(_write(client, repo, action, programs=programs)) == ([], [key])
    assert repo.ran() == []
    assert (repo.root / "a.txt").read_text(encoding="utf-8") == "one\ntwo\n"


def test_partial_clone_counts_its_transport_for_every_write(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    repo.git("config", "core.gitProxy", str(repo.program))
    assert _write(client, repo, "stage").json() == {"ok": True}
    repo.git("config", "remote.origin.promisor", "true")
    assert _asked(_write(client, repo, "revert")) == ([], ["core.gitproxy"])


def test_allowed_filter_runs_for_that_request_only(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    repo.git("config", "filter.probe.clean", str(repo.program))
    assert _write(client, repo, "stage", programs="run").json() == {"ok": True}
    assert repo.ran() == ["program"]
    repo.ran_file.unlink()
    assert _asked(_write(client, repo, "stage")) == ([], ["filter.probe.clean"])
    assert repo.ran() == []


@pytest.mark.parametrize("name", ["plain", "line\nbreak", "return\r"])
def test_hooks_directory_with_any_name_is_found(client, repo, monkeypatch, name):
    _backend(monkeypatch, "docker")
    repo.hooks("pre-commit", at=f".git/{name}")
    repo.git("config", "core.hooksPath", f".git/{name}")
    assert _asked(_write(client, repo, "commit")) == (["pre-commit"], [])
    assert _write(client, repo, "commit", programs="skip").json() == {"ok": True}
    assert repo.ran() == []


@pytest.mark.parametrize("name", ["sub", "su\nb", "sub\r"])
@pytest.mark.parametrize("recorded", [True, False])
def test_nested_repository(client, repo, monkeypatch, name, recorded):
    """Its hook scripts stay off without a question; a program its git settings name is asked about."""
    _backend(monkeypatch, "docker")
    repo.git("clone", "-q", str(repo.origin), name)
    if recorded:
        repo.git("add", name)
        repo.git("commit", "-q", "-m", "nested")
    repo.hooks(*HOOKS, at=f"{name}/.git/hooks")
    repo.git("config", "submodule.recurse", "true")
    for action in ("stage", "unstage", "revert", "commit+push"):
        os.utime(repo.root / name / "a.txt", (1e9, 1e9)) if (repo.root / name).exists() else None
        assert _write(client, repo, action).json() == {"ok": True}
        (repo.root / "a.txt").write_text(f"{action}\n", encoding="utf-8")
    assert repo.ran() == []


@pytest.mark.real_safe_directory
@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.parametrize("other_owner", [True, False])
def test_nested_repository_settings_count(client, repo, monkeypatch, tmp_path, recorded, other_owner):
    _backend(monkeypatch, "docker")
    if other_owner:  # as when a container's root cloned it
        (tmp_path / "gitconfig").write_text(f"[safe]\n\tdirectory = {repo.root}\n", encoding="utf-8")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
        monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    repo.git("clone", "-q", str(repo.origin), "sub")
    if recorded:
        repo.git("add", "sub")
        repo.git("commit", "-q", "-m", "nested")
    _git(repo.root / "sub", "config", "filter.probe.clean", str(repo.program))
    assert _asked(_write(client, repo, "commit")) == ([], ["filter.probe.clean"])
    assert repo.ran() == []


def test_push_stops_at_a_nested_commit_that_is_not_on_its_remote(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    repo.git("clone", "-q", str(repo.origin), "sub")
    repo.git("add", "sub")
    repo.git("commit", "-q", "-m", "nested")
    _git(repo.root / "sub", "commit", "-q", "--allow-empty", "-m", "more")
    repo.git("add", "sub")
    repo.git("commit", "-q", "-m", "bump")
    repo.git("rm", "-q", "--cached", "sub")  # only older commits record it now
    repo.hooks(*HOOKS, at="sub/.git/hooks")
    repo.git("config", "push.recurseSubmodules", "on-demand")
    stopped = _write(client, repo, "push")
    assert stopped.status_code == 400 and "recurse-submodules" in stopped.json()["detail"]
    assert repo.ran() == [] and not repo.pushed()


def test_push_address_on_this_disk(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    repo.git("remote", "set-url", "origin", str(repo.origin))
    for name in ("pre-receive", "update", "post-receive"):
        _script(repo.origin / "hooks" / name, repo.ran_file)
    refused = _write(client, repo, "push")
    assert refused.status_code == 400 and "transport 'file' not allowed" in refused.json()["detail"]
    assert repo.ran() == [] and not repo.pushed()


def test_nothing_found_asks_nothing(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    repo.hooks("pre-commit.sample", "pre-push")
    (repo.root / ".git" / "hooks" / "pre-push").chmod(0o644)  # git ignores it too
    repo.git("config", "remote.origin.uploadpack", str(repo.program))  # not a partial clone
    for action in ("stage", "unstage", "commit", "push"):
        assert _write(client, repo, action).json() == {"ok": True}
    assert repo.pushed() and repo.ran() == []


def test_local_backend_is_unchanged(client, repo, monkeypatch):
    _backend(monkeypatch, "local")
    repo.git("config", "filter.probe.clean", str(repo.program))
    repo.git("remote", "set-url", "origin", str(repo.origin))
    repo.hooks(*HOOKS)
    assert _write(client, repo, "commit+push").json() == {"ok": True}
    assert repo.pushed() and repo.ran() == ["program"]


def test_backend_of_a_chat_open_in_this_process(client, repo, monkeypatch):
    from hermes_constants import get_hermes_home
    repo.git("config", "filter.probe.clean", str(repo.program))
    _backend(monkeypatch, "local")
    monkeypatch.setenv("TERMINAL_ENV", "docker")  # the launch environment overrides the setting
    assert _write(client, repo, "stage").status_code == 409
    monkeypatch.delenv("TERMINAL_ENV")
    _backend(monkeypatch, "docker", get_hermes_home() / "profiles" / "boxed")
    assert _write(client, repo, "stage").status_code == 409
    assert repo.ran() == []


def test_a_chat_whose_settings_cannot_be_read_is_not_known_to_be_local(client, repo, monkeypatch):
    from hermes_constants import get_hermes_home
    repo.git("config", "filter.probe.clean", str(repo.program))
    for home, named in ((get_hermes_home(), None), (get_hermes_home() / "profiles" / "boxed",) * 2):
        _backend(monkeypatch, "local", named)
        assert _shown_backend() == "local"
        (home / "config.yaml").write_text("terminal: [", encoding="utf-8")
        with _turn():
            assert _shown_backend() == ""
            assert _write(client, repo, "stage").status_code == 409
    assert repo.ran() == []


@pytest.mark.parametrize("profile", [None, "boxed"])
def test_current_settings_never_answer_for_a_chat_open_in_this_process(client, repo, monkeypatch, profile):
    from hermes_constants import get_hermes_home
    home = get_hermes_home() / "profiles" / profile if profile else None
    repo.git("config", "filter.probe.clean", str(repo.program))
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    _configure("docker", home)
    _open_chat(monkeypatch, home)
    with _turn():
        _configure("local", home)
        assert _shown_backend() == "docker"
        assert _asked(_write(client, repo, "stage")) == ([], ["filter.probe.clean"])
    assert _write(client, repo, "stage").status_code == 409  # until a turn runs under the new setting

    _open_chat(monkeypatch, home)  # reopened: no turn has bound a backend yet
    assert _shown_backend() == ""
    assert _write(client, repo, "stage").status_code == 409
    assert repo.ran() == []

    with _turn():
        if profile:  # a launch turn follows the process env, which its first command fills from the settings
            _configure("docker", home)
        assert _shown_backend() == "local"
        assert _write(client, repo, "stage").json() == {"ok": True}
    assert repo.ran() == ["program"]
    _configure("docker", home)
    _open_chat(monkeypatch, home)
    assert _shown_backend() == "docker"  # what a client needs to upload attachments before the first turn


def test_backend_of_a_chat_whose_turns_run_in_a_compute_host(client, repo, monkeypatch):
    from tui_gateway import server
    repo.git("config", "filter.probe.clean", str(repo.program))
    _backend(monkeypatch, "local")
    turns = []
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *_: type("Host", (), {
        "submit_turn": staticmethod(lambda frame, on_complete: turns.append(on_complete))}))
    for backend, status in (("docker", 409), ("local", 200)):
        server._submit_prompt_to_compute_host("r", "chat", server._sessions["chat"], "hello")
        assert _write(client, repo, "stage").status_code == 409  # running, not reported yet
        turns.pop()({"type": "turn.end", "session_info": {"terminal_backend": backend}, "session_info_emitted": True})
        assert _write(client, repo, "stage").status_code == status


def _gateway_chat(home: Path, monkeypatch, backend: str, cwd: Path) -> str:
    """The id of a chat a real session owner of *home* created while *backend* was configured."""
    import asyncio
    from tests.gateway.test_session_create_tier_cwd import _owner

    async def create():
        store, _runner, _authority, owner = _owner(home, monkeypatch, {"terminal": {"backend": backend}})
        try:
            created = await owner.dispatch({"id": backend, "method": "session.create", "params": {
                "request_id": backend, "source": "gui", "cwd": str(cwd), "toolsets": [], "model": "m"}})
            return created["result"]["session_id"]
        finally:
            await owner.close()
            store.close_all_db_handles()
    return asyncio.run(create())


def test_backend_is_the_one_the_gateway_recorded_for_that_chat(client, repo, monkeypatch, tmp_path):
    """Each chat answers for itself, whatever the settings say now and whichever chat was opened last."""
    from hermes_constants import get_hermes_home
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    home = get_hermes_home()
    boxed = _gateway_chat(home / "profiles" / "boxed", monkeypatch, "docker", repo.root)
    sandboxed = _gateway_chat(home, monkeypatch, "docker", repo.root)
    named = _gateway_chat(home / "profiles" / "named", monkeypatch, "local", repo.root)
    local = _gateway_chat(home, monkeypatch, "local", repo.root)  # last: leaves this home active, `local` configured
    repo.git("config", "filter.probe.clean", str(repo.program))

    for chat in ({"session_id": sandboxed}, {"session_id": boxed, "session_profile": "boxed"},
                 {"session_id": named}):  # the last one is not in the request's profile
        assert _asked(_write(client, repo, "stage", **chat)) == ([], ["filter.probe.clean"])
    assert repo.ran() == []
    for chat in ({"session_id": local}, {"session_id": named, "session_profile": "named"}):
        repo.git("reset", "-q")
        assert _write(client, repo, "stage", **chat).json() == {"ok": True}
        assert repo.ran() == ["program"]


@pytest.mark.parametrize("chat", [{"session_id": None}, {"session_id": ""}, {"session_id": "gone"},
                                  {"session_id": "chat", "session_profile": "gone"}])
def test_unknown_chat_asks_even_when_local_is_configured(client, repo, monkeypatch, chat):
    _backend(monkeypatch, "local")
    monkeypatch.delitem(__import__("tui_gateway.server").server._sessions, "chat")
    assert _write(client, repo, "stage", **chat).json() == {"ok": True}  # nothing found, nothing asked
    repo.git("config", "filter.probe.clean", str(repo.program))
    repo.hooks("pre-commit")
    assert _asked(_write(client, repo, "commit", **chat)) == (["pre-commit"], ["filter.probe.clean"])
    assert repo.ran() == []


def test_a_caller_that_names_no_backend_gets_the_question(repo):
    from hermes_cli import web_git
    repo.git("config", "filter.probe.clean", str(repo.program))
    root = str(repo.root)
    for write in (lambda: web_git.review_stage(root, None), lambda: web_git.review_unstage(root, "a.txt"),
                  lambda: web_git.review_revert(root, None), lambda: web_git.review_commit(root, "m", push=True),
                  lambda: web_git.review_push(root), lambda: web_git.review_create_pr(root)):
        with pytest.raises(web_git.RepoProgramsFound):
            write()
    assert repo.ran() == []


def test_unreadable_configuration_refuses_the_write(client, repo, monkeypatch):
    _backend(monkeypatch, "docker")
    os.mkfifo(repo.root / ".git" / "fifo.inc")
    repo.git("config", "includeIf.onbranch:other.path", "fifo.inc")
    refused = _write(client, repo, "stage", programs="skip")
    assert refused.status_code == 400 and "could not be checked" in refused.json()["detail"]


def test_gh_starts_git_with_the_same_switches(client, repo, monkeypatch, tmp_path):
    _backend(monkeypatch, "docker")
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(f"#!/bin/sh\ngit config core.hooksPath > '{tmp_path}/seen'\necho \"$GIT_ALLOW_PROTOCOL\" >> '{tmp_path}/seen'\n"
                  "echo https://example.com/pr/1\n", encoding="utf-8")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{gh.parent}{os.pathsep}{os.environ['PATH']}")
    assert _write(client, repo, "create-pr").json() == {"url": "https://example.com/pr/1"}
    assert (tmp_path / "seen").read_text(encoding="utf-8").split() == [os.devnull, "https:http:ssh:git"]
    assert repo.pushed()

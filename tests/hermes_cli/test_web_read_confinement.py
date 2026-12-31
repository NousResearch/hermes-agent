"""Locked preview and review routes share the managed-file read boundary."""

import os
import subprocess

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    with TestClient(web_server.app) as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        yield client


@pytest.mark.parametrize("locked", [True, False])
def test_preview_respects_locked_root_and_sensitive_paths(client, monkeypatch, tmp_path, locked):
    root = tmp_path / "root"
    root.mkdir()
    if locked:
        monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(root))
    else:
        monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    safe = root / "safe.txt"
    secret = root / "auth.json"
    outside = tmp_path / "outside.txt"
    for path in (safe, secret, outside):
        path.write_text("example", encoding="utf-8")
    for endpoint in ("read-text", "read-data-url", "download"):
        for path in (safe, secret, outside):
            response = client.get(f"/api/fs/{endpoint}", params={"path": str(path)})
            denied = path == secret or (locked and path == outside)
            assert response.status_code == (403 if denied else 200)
    response = client.get("/api/fs/list", params={"path": str(root)})
    names = {entry["name"] for entry in response.json()["entries"]}
    assert "safe.txt" in names
    assert "auth.json" not in names
    assert client.get("/api/fs/list", params={"path": str(tmp_path)}).status_code == (403 if locked else 200)


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("change", ["staged", "unstaged", "deleted", "renamed", "moved", "moved_and_edited", "copied", "brought_in"])
def test_git_reads_filter_credentials_without_losing_safe_diffs(
    client, monkeypatch, tmp_path, locked, change
):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    secret = root / ".env"
    shared = "".join(f"KEEP_{n}=1\n" for n in range(20))
    secret.write_text(shared + "PRIVATE_EXAMPLE=old\n", encoding="utf-8")
    (root / "notes.txt").write_text(shared.replace("KEEP", "NOTE"), encoding="utf-8")
    archive = root / "archive"
    archive.mkdir()
    (archive / "auth.json").write_text("PRIVATE_EXAMPLE=archived\n", encoding="utf-8")
    (root / "safe.txt").write_text("old\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "initial")
    (archive / "auth.json").unlink()
    archive.rmdir()
    (root / "safe.txt").write_text("SAFE_CHANGE\n", encoding="utf-8")
    if change == "deleted":
        secret.unlink()
    elif change == "renamed":
        git("mv", ".env", "auth.json")
        (root / "auth.json").write_text("PRIVATE_EXAMPLE=new\n", encoding="utf-8")
    elif change.startswith("moved"):
        git("mv", ".env", "moved.txt")
        if change == "moved_and_edited":
            (root / "moved.txt").write_text(shared, encoding="utf-8")
            (root / "new.txt").write_text("new\n", encoding="utf-8")
            git("config", "diff.renameLimit", "2")  # a large change: too much for -C, not for -M
    elif change == "copied":
        git("mv", ".env", "moved.txt")
        for name in ("a_copy.txt", "z_copy.txt"):
            (root / name).write_bytes((root / "moved.txt").read_bytes())
    elif change == "brought_in":
        git("mv", "notes.txt", "auth.json")
        secret.write_text("PRIVATE_EXAMPLE=new\n", encoding="utf-8")
    else:
        secret.write_text("PRIVATE_EXAMPLE=new\n", encoding="utf-8")
    if change != "unstaged":
        git("add", "-A")
    if locked:
        monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(root))
    else:
        monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)

    response = client.get("/api/git/review/commit-context", params={"path": str(root)})
    assert response.status_code == 200
    diff = response.json()["diff"]
    assert "SAFE_CHANGE" in diff
    assert "PRIVATE_EXAMPLE" not in diff
    assert "KEEP_" not in diff and "NOTE_" not in diff
    assert "#   .env\n" in diff  # named, so the message can still mention the change
    for endpoint in ("/api/git/file-diff", "/api/git/review/diff"):
        response = client.get(endpoint, params={"path": str(root), "file": ".env", "staged": change != "unstaged"})
        # A credential file is refused as /api/fs refuses it, locked or not.
        assert response.status_code == 403
        # A pathspec is not a file name and must not expand into credential files.
        for file in (":(top)*", ".", "archive"):
            response = client.get(endpoint, params={"path": str(root), "file": file, "staged": change != "unstaged"})
            assert "PRIVATE_EXAMPLE" not in response.text

    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / "other"))
    response = client.get("/api/git/review/commit-context", params={"path": str(root)})
    assert response.status_code == 403


@pytest.mark.parametrize("name", ["svc/config.yaml", pytest.param(b"caf\xe9/.env", marks=pytest.mark.platforms("linux"))])
def test_commit_draft_names_a_withheld_file_when_it_is_the_only_change(client, monkeypatch, tmp_path, name):
    """The client drafts nothing from an empty diff, and a name git reports outside UTF-8 cannot be excluded by it."""
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    root = tmp_path / "repo"
    path = os.path.join(os.fsencode(root), os.fsencode(name))
    os.makedirs(os.path.dirname(path))
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for content in (b"PRIVATE_EXAMPLE=old\n", b"PRIVATE_EXAMPLE=new\n"):
        with open(path, "wb") as handle:
            handle.write(content)
        if content.endswith(b"old\n"):
            subprocess.run(["git", "add", "-A"], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qm", "initial"],
                           cwd=root, check=True)

    cwd = root if isinstance(name, bytes) else root / "svc"
    diff = client.get("/api/git/review/commit-context", params={"path": str(cwd)}).json()["diff"]

    assert "PRIVATE_EXAMPLE" not in diff
    assert os.fsdecode(name).rsplit("/", 1)[-1] in diff


def test_commit_draft_lists_new_files_before_the_first_commit(client, monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "new.txt").write_text("one\n", encoding="utf-8")
    assert "#   new.txt\n" in client.get("/api/git/review/commit-context", params={"path": str(tmp_path)}).json()["diff"]


def _locked_subfolder_repo(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    for folder in ("pub", "private"):
        (root / folder).mkdir(parents=True)
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(root / "pub"))

    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args], cwd=root, check=True)

    git("init", "-q")
    (root / "pub" / "a.txt").write_text("old\n", encoding="utf-8")
    (root / "private" / "moving.txt").write_text("".join(f"MOVING_{n}=1\n" for n in range(20)), encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "initial")
    (root / "pub" / "a.txt").write_text("SAFE_CHANGE\n", encoding="utf-8")
    return root, git


def test_commit_draft_does_not_name_files_outside_the_locked_folder(client, monkeypatch, tmp_path):
    """Their names stayed out of the draft before; a file moved in from outside is no credential file either."""
    root, git = _locked_subfolder_repo(monkeypatch, tmp_path)
    (root / "pub" / ".env").write_text("PRIVATE_EXAMPLE=new\n", encoding="utf-8")
    (root / "private" / "customer-name.txt").write_text("PRIVATE_EXAMPLE=new\n", encoding="utf-8")
    git("mv", "private/moving.txt", "pub/moved.txt")
    git("add", "-A")
    (root / "pub" / "untracked.txt").write_text("new\n", encoding="utf-8")
    (root / "private" / "untracked-customer.txt").write_text("new\n", encoding="utf-8")

    diff = client.get("/api/git/review/commit-context", params={"path": str(root / "pub")}).json()["diff"]

    assert "SAFE_CHANGE" in diff
    assert "PRIVATE_EXAMPLE" not in diff and "MOVING_" not in diff
    assert "#   pub/.env\n" in diff and "#   pub/moved.txt\n" in diff and "#   pub/untracked.txt\n" in diff
    assert "private/" not in diff and "customer" not in diff
    assert "credentials" not in diff


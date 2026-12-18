"""Review a pinned range: one past turn, or the work since a chosen base.

The remote twin of the Desktop review ops (``hermes_cli.web_git``) against a real repository:
a turn's range shows that turn alone (its mid-turn commit and its uncommitted edit, none of the
turns around it) without touching the user's index, refs or files; a range whose snapshot is
gone says so instead of listing something else; a chosen base resolves to its real merge base and
an unknown one is refused, never replaced by a guessed trunk.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "app.py").write_text("v0\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def _paths(listing: dict) -> list[str]:
    return [row["path"] for row in listing["files"]]


def test_a_past_turn_shows_only_its_own_interval(repo):
    turns = []
    for n in range(1, 6):
        start = web_git.review_snapshot(str(repo))
        (repo / f"turn{n}.py").write_text(f"{n}\n", encoding="utf-8")
        if n == 2:
            _git(repo, "add", "turn2.py")
            _git(repo, "commit", "-qm", "mid-turn commit")
            (repo / "app.py").write_text("edited in turn two\n", encoding="utf-8")
        turns.append((start, web_git.review_snapshot(str(repo))))
    status_before = _git(repo, "status", "--porcelain")
    refs_before = _git(repo, "for-each-ref")

    start, end = turns[1]
    spec = f"{start['tree']}..{end['tree']}"
    listing = web_git.review_list(str(repo), "range", spec)

    assert _paths(listing) == ["app.py", "turn2.py"]
    assert "+edited in turn two" in web_git.review_diff(str(repo), "app.py", "range", spec, False)
    assert end["head"] != start["head"], "the mid-turn commit is part of the turn's provenance"
    assert _git(repo, "status", "--porcelain") == status_before
    assert _git(repo, "for-each-ref") == refs_before
    assert not list((repo / ".git").glob("index.hermes-review-*"))

    gone = web_git.review_list(str(repo), "range", f"{'0' * 40}..{end['tree']}")
    assert gone == {"files": [], "base": None, "unavailable": "missing"}
    with pytest.raises(RuntimeError):
        web_git.review_list(str(repo), "range", "--output=x..HEAD")


def test_a_chosen_base_resolves_to_its_merge_base_and_never_falls_back(repo):
    _git(repo, "checkout", "-qb", "release/1.2")
    (repo / "release.txt").write_text("rc\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "release prep")
    fork = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "feature")
    (repo / "feature.py").write_text("f\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feature work")

    pinned = web_git.review_resolve_target(str(repo), "release/1.2", "mergeBase")
    assert pinned["sha"] == fork
    assert _paths(web_git.review_list(str(repo), "range", f"{pinned['sha']}..HEAD")) == ["feature.py"]
    assert "release.txt" in _paths(web_git.review_list(str(repo), "branch", None)), "main's guess differs"

    _git(repo, "checkout", "-q", "release/1.2")
    _git(repo, "commit", "-qm", "release moved", "--allow-empty")
    _git(repo, "checkout", "-q", "feature")
    moved = web_git.review_resolve_target(str(repo), "release/1.2", "mergeBase")
    assert moved["target"] != pinned["target"] and moved["sha"] == pinned["sha"]
    assert moved["head"] == pinned["head"] == _git(repo, "rev-parse", "HEAD")

    # Merging the ref moves its merge base (and HEAD) while the ref itself stays put.
    _git(repo, "merge", "-q", "--no-edit", "release/1.2")
    merged = web_git.review_resolve_target(str(repo), "release/1.2", "mergeBase")
    assert merged["target"] == moved["target"] and merged["sha"] == moved["target"] != moved["sha"]
    assert merged["head"] == _git(repo, "rev-parse", "HEAD") != moved["head"]

    refusals = {
        ("no-such-branch", "mergeBase"): "unknown",
        ("--all", "commit"): "invalid",
        ("main", "sideways"): "invalid",
    }
    for (ref, mode), error in refusals.items():
        assert web_git.review_resolve_target(str(repo), ref, mode) == {"error": error}
    _git(repo, "checkout", "-q", "--orphan", "unrelated")
    _git(repo, "commit", "-qm", "unrelated root", "--allow-empty")
    assert web_git.review_resolve_target(str(repo), "feature", "mergeBase") == {"error": "unrelated"}


def _stored_objects(repo: Path) -> list[str]:
    return sorted(_git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)").split())


def test_snapshot_never_expands_a_tracked_path_into_a_directory(repo, monkeypatch):
    path = repo / "app.py"
    path.unlink()
    path.mkdir()
    (path / ".env").write_text("private fixture", encoding="utf-8")
    assert web_git.review_snapshot(str(repo)) is None
    (path / ".env").unlink()
    path.rmdir()
    path.write_text("new draft", encoding="utf-8")
    monkeypatch.setattr(web_git, "_STORE_MAX_BYTES", 1)
    assert web_git.review_snapshot(str(repo)) is None
    objects = web_git._repo_objects(str(repo))
    assert objects
    store = web_git._review_store(objects, create=False)
    assert store
    assert web_git._tree_bytes(store / "objects") == 0


def test_a_snapshot_keeps_its_objects_out_of_the_repository_store_and_never_stages_secrets(repo, monkeypatch):
    # A clean/smudge filter stands in for git-crypt: the repository stores the reversed text.
    _git(repo, "config", "filter.crypt.clean", "rev")
    _git(repo, "config", "filter.crypt.smudge", "rev")
    (repo / ".gitattributes").write_text("vault.txt filter=crypt\n", encoding="utf-8")
    (repo / "vault.txt").write_text("vault original\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "vault")
    before = _stored_objects(repo)

    start = web_git.review_snapshot(str(repo))
    (repo / "vault.txt").write_text("VAULT-PLAINTEXT\n", encoding="utf-8")
    (repo / ".env").write_text("API_KEY=ENV-SECRET\n", encoding="utf-8")
    (repo / "notes.py").write_text("draft\n", encoding="utf-8")
    end = web_git.review_snapshot(str(repo))

    assert start and end
    assert _stored_objects(repo) == before, "the repository object store is untouched"
    spec = f"{start['tree']}..{end['tree']}"
    assert _paths(web_git.review_list(str(repo), "range", spec)) == ["notes.py"]
    assert "+draft" in web_git.review_diff(str(repo), "notes.py", "range", spec, False)

    # An attribute enumeration that fails skips the snapshot instead of staging blind.
    real = web_git._git
    monkeypatch.setattr(web_git, "_git", lambda cwd, args, **kw: (1, "", "x") if args[0] == "check-attr"
                        else real(cwd, args, **kw))
    assert web_git.review_snapshot(str(repo)) is None


def test_renamed_draft_with_a_missing_shared_blob_is_unavailable(repo):
    draft = repo / "draft.py"
    draft.write_text("shared draft\n", encoding="utf-8")
    start = web_git.review_snapshot(str(repo))
    draft.rename(repo / "renamed.py")
    end = web_git.review_snapshot(str(repo))
    spec = f"{start['tree']}..{end['tree']}"
    objects = Path(web_git.review_range_access(str(repo), spec)["objects"])
    blob = _git(repo, "hash-object", "renamed.py")
    (objects / blob[:2] / blob[2:]).unlink()
    with pytest.raises(RuntimeError, match="unavailable"):
        web_git.review_diff(str(repo), "renamed.py", "range", spec, False)


def test_store_permission_failure_is_retryable(repo, monkeypatch):
    start = web_git.review_snapshot(str(repo))
    (repo / "draft.py").write_text("recoverable\n", encoding="utf-8")
    spec = f"{start['tree']}..{web_git.review_snapshot(str(repo))['tree']}"
    objects = Path(web_git.review_range_access(str(repo), spec)["objects"])
    real = web_git.os.lstat

    def denied(path, *args, **kwargs):
        if path == objects.parent:
            raise PermissionError("temporary")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(web_git.os, "lstat", denied)
        with pytest.raises(RuntimeError, match="read failed"):
            web_git.review_list(str(repo), "range", spec)
        with pytest.raises(RuntimeError, match="read failed"):
            web_git.review_diff(str(repo), "draft.py", "range", spec, False)
        with pytest.raises(RuntimeError, match="read failed"):
            web_git.review_range_access(str(repo), spec)
    assert "+recoverable" in web_git.review_diff(str(repo), "draft.py", "range", spec, False)


def test_a_turn_whose_draft_blob_was_pruned_reads_as_missing_not_empty(repo):
    """Both snapshot trees survive but the draft's blob is gone from the private store: the
    range says so instead of listing nothing or opening an empty diff; other scopes are untouched."""
    start = web_git.review_snapshot(str(repo))
    (repo / "draft.py").write_text("pruned draft\n", encoding="utf-8")
    end = web_git.review_snapshot(str(repo))
    spec = f"{start['tree']}..{end['tree']}"
    objects = Path(web_git.review_range_access(str(repo), spec)["objects"])
    blob = _git(repo, "hash-object", "draft.py")
    (objects / blob[:2] / blob[2:]).unlink()

    assert web_git.review_list(str(repo), "range", spec) == {"files": [], "base": None, "unavailable": "missing"}
    with pytest.raises(RuntimeError, match="unavailable"):
        web_git.review_diff(str(repo), "draft.py", "range", spec, False)
    assert _paths(web_git.review_list(str(repo), "uncommitted", None)) == ["draft.py"]
    assert "+pruned draft" in web_git.review_diff(str(repo), "draft.py", "uncommitted", None, False)


@pytest.mark.parametrize(("failing", "reads"), [
    (("diff",), ("list", "diff")),  # the read itself
    (("rev-parse", "--path-format=absolute"), ("list", "diff", "access")),  # the store lookup
    (("rev-parse", "--verify"), ("list", "access")),  # the presence probe (a diff that reads needs none)
])
def test_a_git_call_that_could_not_run_never_reads_as_a_pruned_turn(repo, monkeypatch, failing, reads):
    """A timeout or spawn failure (``_run`` → None) of the read, the store lookup or the presence
    probe says nothing about retention: the range raises a retryable failure instead of
    "missing", and reads normally once git answers again. Real git confirms every "missing"."""
    start = web_git.review_snapshot(str(repo))
    (repo / "draft.py").write_text("kept draft\n", encoding="utf-8")
    end = web_git.review_snapshot(str(repo))
    spec = f"{start['tree']}..{end['tree']}"
    real = web_git._run

    def flaky(argv, *a, **kw):
        args = argv[argv.index(failing[0]):] if failing[0] in argv else []
        return None if args[:len(failing)] == list(failing) else real(argv, *a, **kw)

    monkeypatch.setattr(web_git, "_run", flaky)
    calls = {"list": lambda: web_git.review_list(str(repo), "range", spec),
             "diff": lambda: web_git.review_diff(str(repo), "draft.py", "range", spec, False),
             "access": lambda: web_git.review_range_access(str(repo), spec)}
    for name in reads:
        with pytest.raises(RuntimeError, match="read failed"):
            calls[name]()
    monkeypatch.setattr(web_git, "_run", real)
    assert _paths(web_git.review_list(str(repo), "range", spec)) == ["draft.py"]
    assert "+kept draft" in web_git.review_diff(str(repo), "draft.py", "range", spec, False)


@pytest.mark.skipif(shutil.which("sh") is None, reason="the request is a POSIX shell command")
def test_the_review_request_reads_a_turn_from_a_plain_shell_and_names_commits_as_they_are(repo):
    """What "Ask the agent to review" hands the agent must run as-is on this machine: a turn's
    snapshot trees are not in the repository, so the private store is named as a read-only
    alternate (and only then); real commits need nothing extra."""
    start = web_git.review_snapshot(str(repo))
    (repo / "turn.py").write_text("written by the turn\n", encoding="utf-8")
    end = web_git.review_snapshot(str(repo))
    access = web_git.review_range_access(str(repo), f"{start['tree']}..{end['tree']}")

    assert access["objects"], "snapshot ends name the private store"
    plain = subprocess.run(["git", "diff", start["tree"], end["tree"]], cwd=repo, capture_output=True, check=False)
    assert plain.returncode != 0, "the bare ids are not readable by plain git in the repository"

    objects = Path(access["objects"])
    stored_before = sorted(p.name for p in objects.rglob("*"))
    command = (f"GIT_ALTERNATE_OBJECT_DIRECTORIES={shlex.quote(access['objects'])} git -C {shlex.quote(str(repo))} "
               f"--no-optional-locks diff --no-ext-diff --no-textconv {access['base']} {access['head']}")
    out = subprocess.run(["sh", "-c", command], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "+written by the turn" in out
    assert sorted(p.name for p in objects.rglob("*")) == stored_before, "the store is only read"

    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "turn")
    commits = web_git.review_range_access(str(repo), f"{_git(repo, 'rev-parse', 'HEAD~1')}..{_git(repo, 'rev-parse', 'HEAD')}")
    assert commits["objects"] is None
    assert web_git.review_range_access(str(repo), f"{'0' * 40}..{end['tree']}") == {"unavailable": "missing"}
    with pytest.raises(RuntimeError):
        web_git.review_range_access(str(repo), "--output=x..HEAD")


def test_rows_listed_from_a_nested_folder_open_their_own_diff(repo):
    """The pane opened in a subfolder lists root-relative rows; each row's diff is that exact
    file (glob characters taken literally), and a row leaving the repository is refused."""
    from fastapi import HTTPException

    from hermes_cli.web_routers.git import _diff_target

    nested = repo / "apps" / "desktop"
    nested.mkdir(parents=True)
    (nested / "keep.ts").write_text("k\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "nested folder")
    start = web_git.review_snapshot(str(nested))
    (nested / "w[1]*.ts").write_text("pinned\n", encoding="utf-8")
    (nested / "w1x.ts").write_text("glob sibling\n", encoding="utf-8")
    (repo / "app.py").write_text("edited at the top\n", encoding="utf-8")
    spec = f"{start['tree']}..{web_git.review_snapshot(str(nested))['tree']}"

    rows = _paths(web_git.review_list(str(nested), "range", spec))
    assert rows == ["app.py", "apps/desktop/w1x.ts", "apps/desktop/w[1]*.ts"]
    diffs = {row: web_git.review_diff(str(nested), _diff_target(row, str(nested), None, row=True), "range", spec, False)
             for row in rows}
    assert "+edited at the top" in diffs["app.py"]
    assert "+pinned" in diffs["apps/desktop/w[1]*.ts"] and "glob sibling" not in diffs["apps/desktop/w[1]*.ts"]
    assert "+glob sibling" in diffs["apps/desktop/w1x.ts"]
    uncommitted = web_git.review_list(str(nested), "uncommitted", None)["files"]
    assert {r["path"]: r["added"] for r in uncommitted if r["status"] == "?"} == {
        "apps/desktop/w1x.ts": 1, "apps/desktop/w[1]*.ts": 1}
    assert "+pinned" in web_git.review_diff(str(nested), "apps/desktop/w[1]*.ts", "uncommitted", None, False)

    (repo.parent / "outside.txt").write_text("secret\n", encoding="utf-8")
    for escape in ("../outside.txt", str(repo.parent / "outside.txt")):
        with pytest.raises(HTTPException):
            _diff_target(escape, str(nested), None, row=True)
    with pytest.raises(RuntimeError):
        web_git.review_diff(str(nested), "../outside.txt", "range", spec, False)

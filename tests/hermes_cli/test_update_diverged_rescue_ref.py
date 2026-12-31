"""Divergent updates must retain local commits and a named recovery point."""

from __future__ import annotations

import subprocess

import pytest

from hermes_cli import update_cmd


GIT = ["git"]


def _git(repo, *args, check=True):
    return subprocess.run(
        GIT + list(args), cwd=repo, capture_output=True, text=True, check=check)


def _commit(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "commit", "-q", "-m", f"add {name}")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture()
def diverged_checkout(tmp_path):
    """A checkout on ``main`` carrying a local commit its ``origin/main`` does not have."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _commit(upstream, "shared.txt", "shared\n")
    _commit(upstream, "upstream-only.txt", "upstream\n")

    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "reset", "-q", "--hard", "HEAD~1")          # back to the shared commit
    _git(checkout, "config", "user.name", "Fixture")
    _git(checkout, "config", "user.email", "fixture@example.invalid")
    local_sha = _commit(checkout, "local-fix.txt", "local\n")  # diverges from origin/main
    return checkout, local_sha


def _rescue_refs(checkout):
    out = _git(checkout, "for-each-ref", "--format=%(refname) %(objectname)",
               "refs/hermes-update-backups/").stdout
    return dict(line.split() for line in out.splitlines() if line.strip())


def test_hermes_update_keeps_local_commit_behind_a_rescue_ref(
        diverged_checkout, monkeypatch, capsys):
    checkout, local_sha = diverged_checkout
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    origin = _git(checkout, "rev-parse", "origin/main").stdout.strip()

    update_cmd._pull_updates(
        GIT, "main", None, prompt_for_restore=False, gw_input_fn=None,
        discard_local_changes=False, keep_stash=False)

    assert _git(checkout, "show", "-s", "--format=%P").stdout.split() == [local_sha, origin]
    assert (checkout / "local-fix.txt").read_text() == "local\n"
    assert (checkout / "upstream-only.txt").read_text() == "upstream\n"
    refs = _rescue_refs(checkout)
    assert list(refs.values()) == [local_sha]
    ref = next(iter(refs))
    assert ref.startswith("refs/hermes-update-backups/diverged-main-")
    assert ref in capsys.readouterr().out


def test_unrelated_histories_report_git_refusal_without_abort(diverged_checkout, monkeypatch, capsys):
    checkout, _ = diverged_checkout
    _git(checkout, "checkout", "-q", "--orphan", "unrelated")
    local_sha = _commit(checkout, "other.txt", "other\n")
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    stops = []
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    real_run = update_cmd._git_run

    def guard(git_cmd, args, *rest, **kwargs):
        assert args != ["merge", "--abort"]
        return real_run(git_cmd, args, *rest, **kwargs)

    monkeypatch.setattr(update_cmd, "_git_run", guard)
    with pytest.raises(SystemExit):
        update_cmd._reconcile_diverged_checkout(GIT, "main", local_sha)
    assert stops == ["checkout_move_failed"]
    assert "unrelated histories" in capsys.readouterr().out
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == local_sha
    assert local_sha in _rescue_refs(checkout).values()


@pytest.mark.parametrize("failure", [
    None, "abort_error", "abort_exception", "marker_left", "malformed_marker",
    "stat_error", "path_error", "probe_error", "probe_exception",
])
def test_merge_conflict_requires_verified_abort(diverged_checkout, monkeypatch, capsys, failure):
    checkout, _ = diverged_checkout
    local_sha = _commit(checkout, "shared.txt", "local change\n")
    _commit(checkout.parent / "upstream", "shared.txt", "remote change\n")
    _git(checkout, "fetch", "-q", "origin")
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    stops = []
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    marker = checkout / ".git" / "MERGE_HEAD"
    real_run = update_cmd._git_run
    aborted = False

    def run(git_cmd, args, *rest, **kwargs):
        nonlocal aborted
        if args == ["merge", "--abort"]:
            aborted = True
            if failure == "abort_exception":
                raise OSError("abort failed")
            if failure == "abort_error":
                return subprocess.CompletedProcess(args, 1, "", "abort failed")
            if failure == "malformed_marker":
                marker.write_text("not-a-valid-commit\n", encoding="utf-8")
                return subprocess.CompletedProcess(args, 0, "", "")
            if failure == "marker_left":
                return subprocess.CompletedProcess(args, 0, "", "")
        if aborted and args == ["rev-parse", "--git-path", "MERGE_HEAD"] and failure == "path_error":
            raise OSError("path unavailable")
        if aborted and args == ["rev-parse", "-q", "--verify", "MERGE_HEAD"]:
            if failure == "probe_error":
                return subprocess.CompletedProcess(args, 128, "", "probe failed")
            if failure == "probe_exception":
                raise OSError("probe failed")
        return real_run(git_cmd, args, *rest, **kwargs)

    if failure == "stat_error":
        real_lstat = type(marker).lstat

        def lstat(path):
            if aborted and path == marker:
                raise PermissionError("cannot inspect marker")
            return real_lstat(path)

        monkeypatch.setattr(type(marker), "lstat", lstat)
    monkeypatch.setattr(update_cmd, "_git_run", run)
    with pytest.raises(SystemExit):
        update_cmd._pull_updates(
            GIT, "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False)

    assert aborted
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == local_sha
    assert local_sha in _rescue_refs(checkout).values()
    output = capsys.readouterr().out
    if failure:
        assert stops == ["merge_abort_failed"]
        assert "could not verify" in output
        if failure == "malformed_marker":
            assert marker.read_text() == "not-a-valid-commit\n"
    else:
        assert stops == ["merge_conflict"]
        assert not marker.exists()
        assert (checkout / "shared.txt").read_text() == "local change\n"
        assert not _git(checkout, "status", "--porcelain").stdout


@pytest.fixture()
def fast_forward_checkout(tmp_path):
    """A checkout whose HEAD is strictly behind origin/main."""
    upstream = tmp_path / "linear-upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    first = _commit(upstream, "shared.txt", "shared\n")
    _commit(upstream, "upstream-only.txt", "upstream\n")

    checkout = tmp_path / "linear-checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "reset", "-q", "--hard", first)
    return checkout, first


def test_live_index_lock_is_reported_without_false_divergence(
        fast_forward_checkout, monkeypatch, capsys):
    checkout, before = fast_forward_checkout
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    (checkout / ".git" / "index.lock").touch()

    with pytest.raises(SystemExit) as exc:
        update_cmd._pull_updates(
            GIT, "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False)

    assert exc.value.code == 1
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == before
    assert _rescue_refs(checkout) == {}
    out = capsys.readouterr().out
    assert "index.lock" in out
    assert "HEAD is still an ancestor of origin/main" in out
    assert "Local history has diverged" not in out
    assert "Fast-forward not possible (history diverged)" not in out
    assert "git reset --hard" not in out


def test_operational_ff_failure_preserves_git_error_without_reset(
        fast_forward_checkout, monkeypatch, capsys):
    checkout, before = fast_forward_checkout
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    real_git_run = update_cmd._git_run

    def fail_merge(git_cmd, args, *rest, **kwargs):
        if args[:2] == ["merge", "--ff-only"]:
            return subprocess.CompletedProcess(
                git_cmd + args, 128, stdout="",
                stderr="fatal: unable to read tree: RPC failed; transfer closed")
        return real_git_run(git_cmd, args, *rest, **kwargs)

    monkeypatch.setattr(update_cmd, "_git_run", fail_merge)

    with pytest.raises(SystemExit) as exc:
        update_cmd._pull_updates(
            GIT, "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False)

    assert exc.value.code == 1
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == before
    assert _rescue_refs(checkout) == {}
    out = capsys.readouterr().out
    assert "RPC failed; transfer closed" in out
    assert "HEAD is still an ancestor of origin/main" in out
    assert "Local history has diverged" not in out
    assert "git reset --hard" not in out


def test_custom_branch_safety_tag_ignores_users_tag_signing(tmp_path, monkeypatch):
    """A user's ``tag.gpgSign=true`` must not cost the custom-branch merge its recovery tag.

    Signing turns ``git tag <name>`` into an annotated tag that asks an editor for its message:
    headless that fails (tag silently missing), on a TTY the update hangs on an invisible editor.
    """
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _commit(upstream, "shared.txt", "shared\n")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "checkout", "-q", "-b", "my-fork")
    local_sha = _commit(checkout, "local-fix.txt", "local\n")
    _commit(upstream, "upstream-only.txt", "upstream\n")
    _git(checkout, "fetch", "-q")
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("tag.gpgSign", "true")):
        _git(checkout, "config", key, value)
    monkeypatch.setenv("GIT_EDITOR", "false")  # an editor that never yields a message
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)

    update_cmd._reconcile_diverged_checkout(GIT, "main", local_sha)

    tags = _git(checkout, "tag", "-l", "pre-update-*").stdout.split()
    assert len(tags) == 1, "the merge needs its recovery tag"
    assert _git(checkout, "cat-file", "-t", tags[0]).stdout.strip() == "commit"  # lightweight
    assert _git(checkout, "rev-parse", tags[0]).stdout.strip() == local_sha
    assert _git(checkout, "merge-base", "--is-ancestor", "origin/main", "HEAD", check=False).returncode == 0

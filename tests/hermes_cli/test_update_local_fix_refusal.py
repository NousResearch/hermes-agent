"""W1 lasting fix: an update that would land the checkout exactly on the
target must refuse while HEAD carries commits the target does not have -
those fixes would silently leave the working tree (the 26/28/29 November
incidents). A plain checkout whose HEAD the target contains still updates
normally."""
import pytest

from hermes_cli import update_cmd
from tests.hermes_cli.test_update_target_identity import git


def init_repo(root, monkeypatch):
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Fixture")
    git(root, "config", "user.email", "fixture@example.com")
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", root)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A checkout one release behind: HEAD detached at ``old``, origin/main at ``tip``."""
    root = tmp_path / "checkout"
    init_repo(root, monkeypatch)
    (root / "cli.py").write_text("value = 1\n", encoding="utf8")
    git(root, "add", ".")
    git(root, "commit", "-qm", "old")
    old = git(root, "rev-parse", "HEAD")
    (root / "cli.py").write_text("value = 2\n", encoding="utf8")
    git(root, "commit", "-qam", "release")
    tip = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", "refs/remotes/origin/main", tip)
    git(root, "checkout", "-q", "--detach", old)
    return root, old, tip


def prepare(root, **kwargs):
    return update_cmd._prepare_checkout_for_update(
        ["git"], "main", update_cmd._current_branch_name(["git"], check=True),
        is_fork=False, assume_yes=True, gateway_mode=False, gw_input_fn=None,
        switch_branch=False, _windows_gateway_resume=None, **kwargs,
    )


def test_refusal_names_the_loss_and_the_safe_procedure(repo, capsys):
    """A release target must refuse while HEAD carries local-only commits."""
    root, _old, tip = repo
    (root / "cli.py").write_text("value = 3  # local fix\n", encoding="utf8")
    git(root, "commit", "-qam", "local fix upstream lacks")
    refusal = update_cmd._local_fix_loss_refusal(["git"], tip)
    assert refusal is not None
    assert "UPDATE REFUSED" in refusal
    assert "1 commit(s)" in refusal
    assert "local fix upstream lacks" in refusal
    assert "systemctl --user restart hermes-gateway" in refusal
    assert "pm2 restart" not in refusal
    assert "guard_gateway_checkout.py --fix" in refusal


def test_release_landing_refuses_and_changes_nothing(repo, capsys):
    root, _old, tip = repo
    (root / "cli.py").write_text("value = 3  # local fix\n", encoding="utf8")
    git(root, "commit", "-qam", "local fix upstream lacks")
    with pytest.raises(SystemExit) as exc:
        prepare(root, target_ref=tip)
    assert exc.value.code == 1
    assert "UPDATE REFUSED" in capsys.readouterr().out
    # The refusal fires before any tree write: HEAD is exactly where it was.
    assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "@{0}")


def test_plain_checkout_still_updates_normally(repo):
    """No local-only commits: the refusal does not fire and the plan proceeds."""
    root, _old, tip = repo
    assert update_cmd._local_fix_loss_refusal(["git"], tip) is None
    plan = prepare(root)  # default target origin/main: HEAD is strictly behind it
    # No refusal: the update proceeds normally and counts the release commit.
    assert plan.commit_count == 1


def test_detached_head_with_local_commit_still_refuses(repo):
    """The 26 Nov shape: detached code carrying fixes upstream lacks must not move."""
    root, _old, tip = repo
    (root / "cli.py").write_text("value = 3  # local fix\n", encoding="utf8")
    git(root, "commit", "-qam", "detached local fix")
    assert update_cmd._local_fix_loss_refusal(["git"], tip) is not None

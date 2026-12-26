"""Git commands that destroy like ``reset --hard`` / ``push --force`` ask like them.

``git checkout --force`` and ``git switch --discard-changes`` throw away uncommitted edits, and
``git push --mirror`` / ``--prune`` delete every remote branch missing locally. The everyday
spellings next to them, which git itself refuses when work would be lost, never ask.
"""

import pytest

from approval.detection.patterns import _approval_key_aliases
from approval.gate import detect_dangerous_command


@pytest.mark.parametrize("command", [
    "git push --mirror origin",
    "git push origin --mirr",
    "git -C /srv/app push --mirror origin",
    "git push --prune origin 'refs/heads/*'",
    "git fetch && git push origin --prune",
    "git checkout -f",
    "git checkout --force main",
    "git checkout -qf main",
    "git checkout main -f",
    "git -C \"/my repo\" checkout -f main",
    "git switch -f main",
    "git switch --discard-changes main",
    "git --no-pager switch --force main",
    "cd /r && git switch main --discard-changes",
])
def test_destructive_git_forms_ask(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "git push origin mirror-sync",
    "git push --porcelain --progress origin main",
    "git push origin feature/x --no-prune",
    "git fetch --all --prune",
    "git remote prune origin",
    "git checkout main",
    "git checkout -b fix-f",
    "git checkout -bf",
    "git checkout --track origin/feature-f",
    "git checkout main && rm -f build.log",
    "git checkout -q main; grep -f patterns.txt log",
    "git checkout-index -f -- app.py",
    "git switch main",
    "git switch -c fix/force",
    "git switch --force-create tmp",
    "git switch --detach HEAD~1",
    "git checkout $(cut -d' ' -f1 ref.txt)",
    "git checkout `ls -tf`",
    "git checkout main  # no -f needed",
    "git checkout -- -file",
    "git push origin main # --prune old refs",
])
def test_everyday_git_forms_do_not_ask(command):
    assert detect_dangerous_command(command)[0] is False


def test_an_approved_force_push_does_not_cover_deleting_branches():
    for command in ("git push --mirror origin", "git push --force --mirror origin"):
        key = detect_dangerous_command(command)[1]
        assert "deletes remote branches" in key
        assert r"git\s+push" not in _approval_key_aliases(key)  # the key older versions stored for force pushes

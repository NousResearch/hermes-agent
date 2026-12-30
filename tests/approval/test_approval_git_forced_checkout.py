"""Git commands that destroy like ``reset --hard`` / ``push --force`` ask like them.

``git checkout --force`` and ``git switch --discard-changes`` throw away uncommitted edits, and
``git push --mirror`` / ``--prune`` delete every remote branch missing locally. The everyday
spellings next to them, rehearsals, and text that only mentions them never ask.
"""

import pytest

from approval.detection.patterns import _approval_key_aliases
from approval.gate import detect_dangerous_command


@pytest.mark.parametrize("command", [
    "git push --mirror origin",
    "git push origin --mirr",
    "git push --prune origin 'refs/heads/*'",
    "git fetch && git push origin --prune",
    "git checkout -f",
    "git checkout '--force' main",
    "git checkout main -qf",
    "git -C \"/my repo\" checkout -f main",
    "cd /r && git switch main --discard-changes",
    "git --no-pager switch -f main",
    "timeout 60 sudo -nu app git checkout -f",
    "ssh host 'cd app && git checkout -f'",
    "ssh host <<'EOF'\ncd app\ngit checkout -f\nEOF",
    "cat <<'EOF' | ssh host 'cd app && bash -s'\ngit checkout -f\nEOF",
    "git checkout --no-force -f main",
    "git switch --discard-changes --no-force main",
    "find . -name .git -execdir git checkout -f \\;",
    "git commit -m \"$(git checkout -f)\"",
])
def test_destructive_git_forms_ask(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "git push --mirror --dry-run origin",
    "git push -vn --prune origin",
    "git push --prune --no-prune origin",
    "git push -o --prune origin main",
    "git push origin main # --prune old refs",
    "git fetch --all --prune",
    "git checkout -bf",
    "git checkout -f --no-force main",
    "git checkout -qf --no-force main",
    "git switch -f --no-force main",
    "ssh host 'git commit -F -' <<'EOF'\ngit checkout -f\nEOF",
    "ssh host 'cd app; cat > notes.md' <<'EOF'\ngit push --mirror origin\nEOF",
    "cat <<'EOF' | ssh host 'cat > notes.md'\ngit checkout -f\nEOF",
    "git checkout main && rm -f build.log",
    "git checkout-index -f -- app.py",
    "git switch --force-create tmp",
    "git checkout $(cut -d' ' -f1 ref.txt)",
    "git checkout -- -file",
    "git commit -m 'git checkout -f and git push --mirror'",
    "git commit -m \"$(cat <<'EOF'\nfix: ask first\n\ngit checkout -f\ngit push --mirror origin\nEOF\n)\"",
    "git commit -F - <<'EOF'\nfix: ask first\n\ngit checkout -f\nEOF",
    "gh pr create --title t --body 'use git switch --discard-changes'",
    "ssh host \"echo 'git checkout -f'\"",
    "echo 'a; git checkout -f'",
])
def test_everyday_git_forms_do_not_ask(command):
    assert detect_dangerous_command(command)[0] is False


def test_an_approved_force_push_does_not_cover_deleting_branches():
    for command in ("git push --mirror origin", "git push --force --mirror origin"):
        key = detect_dangerous_command(command)[1]
        assert "deletes remote branches" in key
        assert r"git\s+push" not in _approval_key_aliases(key)  # the key older versions stored for force pushes

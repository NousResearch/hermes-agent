"""Git commands that destroy like ``reset --hard`` / ``push --force`` ask like them.

``git push --mirror`` / ``--prune`` delete every remote branch missing locally. The everyday
spellings next to them, which git itself refuses when work would be lost, never ask.
"""

import pytest

from approval.gate import detect_dangerous_command


@pytest.mark.parametrize("command", [
    "git push --mirror origin",
    "git push origin --mirr",
    "git -C /srv/app push --mirror origin",
    "git push --prune origin 'refs/heads/*'",
    "git fetch && git push origin --prune",
])
def test_destructive_git_forms_ask(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "git push origin mirror-sync",
    "git push --porcelain --progress origin main",
    "git push origin feature/x --no-prune",
    "git fetch --all --prune",
    "git remote prune origin",
])
def test_everyday_git_forms_do_not_ask(command):
    assert detect_dangerous_command(command)[0] is False

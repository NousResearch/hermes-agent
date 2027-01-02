"""The passive update check bounds the downgrade guard's git probes as a set (#148759, #155862).

Each probe used to get its own 20 s timeout, so two stalled probes outlived both `hermes --version`'s
15 s Desktop budget and `hermes:api`'s 30 s. What the probes cannot answer inside one shared budget
stays unknown, which the guard treats as never a reason to refuse: the GitHub verdict decides.
"""
import subprocess
import time

import pytest

from hermes_cli import source_check as sc
from hermes_cli import update_downgrade_guard as guard


@pytest.mark.platforms("posix")
def test_stalled_guard_probes_share_one_budget_and_defer_to_github(tmp_path, monkeypatch):
    """Every probe that would read objects stalls; the check answers inside one budget with the
    GitHub verdict instead of after 20 s per probe."""
    root = tmp_path / "checkout"
    root.mkdir()
    for args in (["init", "-q"], ["-c", "user.name=F", "-c", "user.email=f@example.invalid",
                                   "commit", "-q", "--allow-empty", "-m", "release"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    release = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, encoding="utf-8").strip()
    stalling_git = tmp_path / "git"
    script = '#!/bin/sh\ncase " $* " in *" --missing=print "*) ;; *) sleep 60;; esac\nexec git "$@"\n'
    stalling_git.write_text(script, encoding="utf-8")
    stalling_git.chmod(0o755)
    asked = []
    monkeypatch.setattr(sc, "_github_predates_runtime", lambda repository, sha, cache: asked.append(sha) or True)
    monkeypatch.setattr(guard, "_ledgered_profiles", lambda home: [("", tmp_path)])
    co = sc._Checkout(root=root, git=str(stalling_git), embedded=None, head="a" * 40, current_branch="main",
                      origin="https://github.com/NousResearch/hermes-agent.git",
                      repository="NousResearch/hermes-agent", dirty=False)

    started = time.monotonic()
    assert sc._update_refuses(co, release, tmp_path / "home") is True
    assert time.monotonic() - started < 8  # one 5 s budget, not 20 s per probe
    assert asked == [release]

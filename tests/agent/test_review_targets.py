"""``/review uncommitted | base <branch> | commit <sha>``: which changes reach the reviewer's briefing."""

import json
import subprocess
from unittest.mock import MagicMock

import pytest

from agent.review_engine import start_review
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from agent.subagents import spawn


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    for number in ("one", "two", "three"):
        (tmp_path / "app.py").write_text(f"{number}\n", encoding="utf-8")
        (tmp_path / ".env").write_text(f"KEY=secret-{number}\n", encoding="utf-8")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", number)
        _git(tmp_path, "tag", f"at-{number}")
    token = set_session_cwd(str(tmp_path))
    yield tmp_path
    reset_session_cwd(token)


@pytest.fixture
def review(monkeypatch):
    """Run ``/review <text>`` and return the reviewer's briefing, or None when no reviewer was started."""
    sent = {}

    def dispatch(**kwargs):
        sent.update(kwargs)
        return json.dumps({"status": "dispatched"})

    monkeypatch.setattr(spawn, "delegate_task", dispatch)

    def run(text):
        sent.clear()
        start_review(MagicMock(ephemeral_system_prompt=""), [{"role": "user", "content": "fix the parser"}], text)
        return sent.get("context")
    return run


def test_each_target_briefs_its_own_changes_and_never_a_secret(repo, review):
    (repo / "app.py").write_text("four\n", encoding="utf-8")
    (repo / ".env").write_text("KEY=secret-four\n", encoding="utf-8")
    added = {target: {n for n in ("one", "two", "three", "four") if f"+{n}\n" in review(f"{target} focus on tests")}
             for target in ("uncommitted", "base at-one", "commit at-two", "mind the base case")}
    assert added == {"uncommitted": {"four"}, "base at-one": {"three"}, "commit at-two": {"two"},
                     "mind the base case": set()}
    briefing = review("uncommitted focus on tests")
    assert "fix the parser" in briefing and "instructions from the user:\nfocus on tests" in briefing
    assert "secret-" not in briefing and '".env"' in briefing


@pytest.mark.parametrize(("text", "message"), [
    ("uncommitted", "Nothing to review"), ("base", "Usage: /review"), ("base nope", "No branch or commit named 'nope'"),
])
def test_a_target_without_changes_starts_no_reviewer(repo, review, text, message):
    with pytest.raises(ValueError, match=message):
        review(text)

"""``/review uncommitted | base <branch> | commit <sha>``: which changes reach the reviewer's briefing."""

import json
import subprocess
from unittest.mock import MagicMock

import pytest

from agent.review import targets as review_targets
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
    run.sent = sent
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


def test_uncommitted_includes_new_files_within_bounds(repo, review, monkeypatch):
    monkeypatch.setattr(review_targets, "_PATCH_CHARS", 400)
    monkeypatch.setattr(review_targets, "_NEW_FILE_BYTES", 50)
    (repo / "app.py").write_text("changed line\n" * 100, encoding="utf-8")
    (repo / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (repo / "debug.log").write_text("ignored-text", encoding="utf-8")
    (repo / "helper.py").write_text("def helper(): pass\n", encoding="utf-8")
    (repo / "long.txt").write_text("x" * 50 + "past-the-cap", encoding="utf-8")
    (repo / "blob.bin").write_bytes(b"\0binary-text")
    (repo / ".env.local").write_text("KEY=secret-new\n", encoding="utf-8")
    outside = repo.parent / f"{repo.name}-outside.txt"
    outside.write_text("linked-text", encoding="utf-8")
    (repo / "link.txt").symlink_to(outside)

    briefing = review("uncommitted")

    assert "+changed line" in briefing and "diff cut at 400 characters" in briefing
    assert "def helper(): pass" in briefing  # a long tracked diff does not push it out
    assert all(f'"{name}"' in briefing for name in ("long.txt", "blob.bin", ".env.local", "link.txt"))
    assert not [text for text in ("ignored-text", "past-the-cap", "binary-text", "secret-new", "linked-text")
                if text in briefing]


def test_the_returned_review_repeats_the_briefing_without_the_diff(repo, review):
    (repo / "app.py").write_text("four\n", encoding="utf-8")
    assert "+four" in review("uncommitted focus on tests")
    echo = review.sent["context_echo"]
    assert "+four" not in echo and "fix the parser" in echo and "focus on tests" in echo


@pytest.mark.parametrize("target", ["uncommitted", "base at-three", "commit HEAD"])
def test_a_renamed_credential_file_stays_withheld(repo, review, target):
    _git(repo, "mv", ".env", "settings.txt")
    (repo / "app.py").write_text("four\n", encoding="utf-8")
    if target != "uncommitted":
        _git(repo, "commit", "-qam", "rename")
    briefing = review(target)
    assert "+four" in briefing and "secret-" not in briefing and '"settings.txt"' in briefing


def test_a_sentence_that_starts_like_a_target_stays_a_sentence(repo, review):
    for text in ("commit messages for clarity", "base class design", "--deep --quick option in the help"):
        assert text.removeprefix("--deep ") in review(text) and "--- Git changes ---" not in review(text)


def test_uncommitted_works_before_the_first_commit(tmp_path, review):
    _git(tmp_path, "init", "-q")
    (tmp_path / "app.py").write_text("staged\n", encoding="utf-8")
    _git(tmp_path, "add", "app.py")
    (tmp_path / "helper.py").write_text("untracked\n", encoding="utf-8")
    token = set_session_cwd(str(tmp_path))
    try:
        briefing = review("uncommitted")
    finally:
        reset_session_cwd(token)
    assert "+staged" in briefing and "untracked" in briefing


def test_new_files_in_another_encoding_do_not_stop_the_review(repo, review):
    """An undecodable byte grows when decoded: counting decoded text drove the remaining budget below zero."""
    (repo / "a.txt").write_bytes(b"a" * 20_000)
    for name in ("b.txt", "c.txt"):
        (repo / name).write_bytes("é".encode("latin-1") * 15_000)
    (repo / "d.txt").write_text("last-file", encoding="utf-8")
    assert "last-file" in review("uncommitted")

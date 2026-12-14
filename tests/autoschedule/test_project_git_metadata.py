"""The project discovery git-metadata extractor, and the field-separator it uses.

Line coverage put project_discovery.py at 329/400 (82.2%), and the largest
behavioural cluster inside the remaining 71 was `_get_git_metadata` (lines
456-511, ~20 statements): all four git invocations and their parses were
untouched by any test.

The parse was also DEFECTIVE. It asked git for `--format=%H|%s|%an|%ad` and read
the result positionally with `split("|", 3)`. With `maxsplit=3`, a commit subject
that contains a pipe still produces exactly four parts - so the
`len(parts) == 4` guard still passes - but the subject's tail lands in the author
and the author lands in the date. Measured before the fix:

    'abc123|fix|thing|Alice|Mon Dec 7 10:00:00 2026'
      -> hash='abc123' message='fix' author='thing' date='Alice|Mon Dec 7 ...'

That is silent corruption, not a crash, so nothing surfaced it. The fix is the
standard git idiom: `%x1f` (ASCII unit separator, 0x1F) as the field delimiter,
which cannot occur in a subject, author or date. The output dict is unchanged, and
no consumer reads `last_commit` outside this module.

The tests below monkeypatch `subprocess.run` so the git output is deterministic
and each of the four invocations is asserted, including the returncode == 0 gates
that decide whether a key appears at all.

Follows test_project_discovery_frameworks.py conventions: real projects created
on tmp_path trees, no real git calls for the parse assertions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoschedule.config.schema import ProjectConfig
from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryConfig,
    ProjectDiscoveryEngine,
)
from autoschedule.models import Project


def _discovery() -> ProjectDiscoveryEngine:
    return ProjectDiscoveryEngine(ProjectDiscoveryConfig())


def _fake_run(calls: dict[str, tuple[int, str]]):
    """Build a subprocess.run replacement keyed by the git subcommand.

    Calls not in the map raise, so a test fails loudly if the code starts
    invoking git differently than the test assumes.
    """
    import subprocess

    def _fake(argv: list[str], **kw: Any):
        # the argument after "git" identifies the call
        key = next((a for a in argv[1:] if not a.startswith("-")), "")
        if key not in calls:
            raise AssertionError(f"unexpected git invocation: {argv!r}")
        rc, out = calls[key]
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")

    return _fake


def _project(tmp_path) -> Project:
    return Project.create("P", str(tmp_path))


# --- the normal path: all four git calls ------------------------------------------------


def test_all_four_metadata_parts_are_extracted(tmp_path, monkeypatch):
    """MEASURED: one well-formed return value per git call yields all four keys.
    This is the happy path the old tests never reached - every one of these
    statements was uncovered."""
    import subprocess

    calls = {
        "branch": (0, "issa-bot-animated-icons\n"),
        "status": (0, " M a.py\n?? b.py\n"),
        "log": (
            0,
            "abc1234\x1fAdd feature X\x1fAtlas Operator\x1f"
            "Mon Dec 7 10:00:00 2026 +0100\n",
        ),
        "remote": (0, "origin\tgit@example.com:repo.git (fetch)\n"),
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({k: (rc, out) for k, (rc, out) in calls.items()}),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["branch"] == "issa-bot-animated-icons"
    assert md["uncommitted_changes"] == 2
    assert md["has_uncommitted"] is True
    assert md["last_commit"] == {
        "hash": "abc1234",
        "message": "Add feature X",
        "author": "Atlas Operator",
        "date": "Mon Dec 7 10:00:00 2026 +0100",
    }
    assert md["remotes"] == [{"name": "origin", "url": "git@example.com:repo.git"}]


def test_a_pipe_in_the_commit_subject_does_not_shift_the_fields(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the defect this module shipped. `split("|", 3)` put
    the subject's tail into the author and the author into the date, and the
    `len(parts) == 4` guard still passed, so nothing logged it. With `%x1f` the
    separator cannot appear in the subject at all, and the fields stay aligned
    however many pipes the message contains."""
    import subprocess

    calls = {
        "branch": (0, "main\n"),
        "status": (0, "\n"),
        "log": (
            0,
            "abc1234\x1fSupport A|B pipelines\x1fAtlas Operator\x1f"
            "Mon Dec 7 10:00:00 2026 +0100\n",
        ),
        "remote": (0, "\n"),
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({k: (rc, out) for k, (rc, out) in calls.items()}),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["last_commit"]["message"] == "Support A|B pipelines"
    assert md["last_commit"]["author"] == "Atlas Operator"
    assert md["last_commit"]["date"] == "Mon Dec 7 10:00:00 2026 +0100"
    assert "|" not in md["last_commit"]["author"]
    assert not md["last_commit"]["date"].startswith("Atlas")


def test_several_pipes_in_the_subject_keep_the_fields_aligned(tmp_path, monkeypatch):
    import subprocess

    calls = {
        "branch": (0, "main\n"),
        "status": (0, "\n"),
        "log": (
            0,
            "abc1234\x1ffix a|b|c|d handling\x1fAlice|Bob\x1f"
            "Tue Jan 1 00:00:00 2025 +0000\n",
        ),
        "remote": (0, "\n"),
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({k: (rc, out) for k, (rc, out) in calls.items()}),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["last_commit"]["message"] == "fix a|b|c|d handling"
    assert md["last_commit"]["author"] == "Alice|Bob"
    assert md["last_commit"]["date"] == "Tue Jan 1 00:00:00 2025 +0000"


def test_an_empty_commit_message_is_preserved(tmp_path, monkeypatch):
    """MEASURED: an empty subject yields an empty `message` key rather than a
    missing one - the four fields are positional, so emptiness is a value."""
    import subprocess

    calls = {
        "branch": (0, "main\n"),
        "status": (0, "\n"),
        "log": (0, "abc1234\x1f\x1fAlice\x1fTue Jan 1 00:00:00 2025 +0000\n"),
        "remote": (0, "\n"),
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({k: (rc, out) for k, (rc, out) in calls.items()}),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["last_commit"]["message"] == ""
    assert md["last_commit"]["author"] == "Alice"


# --- the per-call returncode gates -------------------------------------------------------


def test_a_failing_git_call_leaves_its_key_absent(tmp_path, monkeypatch):
    """MEASURED, REPORTED: every key is gated on `returncode == 0` for THAT call,
    so a git that is present but failing (not-a-repo, permission, no remotes)
    leaves the individual key absent rather than aborting the whole metadata
    extraction. The extractor is best-effort by design."""
    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run(
            {
                "branch": (128, ""),  # not a git repo
                "status": (0, " M a.py\n"),
                "log": (0, "abc1234\x1fmsg\x1fAlice\x1fTue Jan 1 00:00:00 2025\n"),
                "remote": (1, ""),  # no remotes
            }
        ),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert "branch" not in md
    assert md["uncommitted_changes"] == 1
    assert "remotes" not in md
    assert md["last_commit"]["hash"] == "abc1234"


def test_an_empty_status_yields_zero_changes(tmp_path, monkeypatch):
    """MEASURED: a clean working tree gives `uncommitted_changes` 0 and
    `has_uncommitted` False - the `if result.stdout.strip() else []` guard keeps
    a lone newline from counting as one change."""
    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run(
            {
                "branch": (0, "main\n"),
                "status": (0, "\n"),
                "log": (0, "abc\x1fm\x1fa\x1fd\n"),
                "remote": (0, "\n"),
            }
        ),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["uncommitted_changes"] == 0
    assert md["has_uncommitted"] is False


def test_a_remote_line_with_fewer_than_two_fields_is_skipped(tmp_path, monkeypatch):
    """MEASURED: `git remote -v` lines are parsed with `split()` and require at
    least two fields, so a malformed or empty line is skipped instead of raising."""
    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run(
            {
                "branch": (0, "main\n"),
                "status": (0, "\n"),
                "log": (0, "abc\x1fm\x1fa\x1fd\n"),
                "remote": (
                    0,
                    "origin\tgit@example.com:repo.git (fetch)\n\ngarbage-onefield\n",
                ),
            }
        ),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md["remotes"] == [{"name": "origin", "url": "git@example.com:repo.git"}]


def test_a_short_log_line_skips_only_last_commit_not_the_rest(tmp_path, monkeypatch):
    """MEASURED, REPORTED: when git returns fewer than four fields the
    `len(parts) == 4` guard skips the key entirely - no `last_commit` at all,
    and no warning. A caller must treat that key as Optional.

    The remote here is deliberately NON-EMPTY: the guard's real contract is that
    it skips ONE malformed key and lets the extraction continue, so the later
    `remotes` key must still appear. With an empty remote, a mutation that
    removed the guard and let an IndexError abort the whole method would be
    invisible, because an aborted method also has no `last_commit`."""
    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run(
            {
                "branch": (0, "main\n"),
                "status": (0, "\n"),
                "log": (0, "abc123\x1fmsg only\n"),
                "remote": (0, "origin\tgit@example.com:repo.git (fetch)\n"),
            }
        ),
    )

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert "last_commit" not in md
    assert md["remotes"] == [{"name": "origin", "url": "git@example.com:repo.git"}]
    assert md["branch"] == "main"


def test_a_hard_git_failure_returns_empty_metadata(tmp_path, monkeypatch):
    """MEASURED, REPORTED: the whole method is wrapped in one broad
    `except Exception` that logs at DEBUG and returns whatever it collected.
    So a git that EXPLODES (spawn failure, OSError) leaves metadata partial
    rather than failing the scan - a design choice, now pinned."""
    import subprocess

    def _boom(argv, **kw):
        raise OSError("git binary missing")

    monkeypatch.setattr(subprocess, "run", _boom)

    md = _discovery()._get_git_metadata(Path(tmp_path))

    assert md == {}

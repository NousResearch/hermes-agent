"""``active_pr`` is a duplicate-work guard, not a tombstone.

A merged or closed PR is finished work and must release the card. The lookup
runs as the assignee profile's own GitHub login, the cache is scoped to that
profile, and one dispatch pass spends a bounded amount of time on lookups.
An unknown answer keeps the hold.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_respawn_guard as guard

PR_URL = "https://github.com/NousResearch/hermes-agent/pull/282"
OWNER, REPO, NUMBER = "NousResearch", "hermes-agent", 282


def _live_profile(home: Path, name: str, token: str) -> Path:
    profile = home / "profiles" / name
    profile.mkdir(parents=True)
    (profile / ".env").write_text(f"GH_TOKEN={token}\n", encoding="utf-8")
    return profile


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _live_profile(home, "dev", "dev-token")
    kb.init_db()
    return home


@pytest.fixture(autouse=True)
def _clean_pr_state_cache():
    """The state cache and pass budget are process-local; never leak across tests."""
    guard._respawn_guard_pr_state_cache.clear()
    guard.end_respawn_guard_pr_lookup_pass()
    yield
    guard._respawn_guard_pr_state_cache.clear()
    guard.end_respawn_guard_pr_lookup_pass()


def _card_with_comment(conn, body: str, title: str = "pr card", assignee: str = "dev") -> str:
    tid = kb.create_task(conn, title=title, assignee=assignee)
    kb.add_comment(conn, tid, author=assignee, body=body)
    return tid


def _cache_key(home: Path, profile: str = "dev") -> tuple[str, str, str, int]:
    return (str(home / "profiles" / profile), OWNER.lower(), REPO.lower(), NUMBER)


@pytest.mark.parametrize("state", ["MERGED", "CLOSED"])
def test_merged_or_closed_pr_comment_does_not_guard(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """A finished PR is not duplicate work: the card may spawn again."""
    seen: list[tuple[str, str, int]] = []

    def _lookup(owner: str, repo: str, number: int, **_kwargs) -> str:
        seen.append((owner, repo, number))
        return state

    monkeypatch.setattr(guard, "_lookup_pr_state", _lookup)
    with kbc.connect() as conn:
        assert (
            kbd.check_respawn_guard(
                conn, _card_with_comment(conn, f"Opened {PR_URL} for review.")
            )
            is None
        )
    assert seen == [(OWNER, REPO, NUMBER)], (
        "owner/repo/number must come from the comment URL"
    )


def test_open_pr_comment_still_guards(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OPEN PR remains the duplicate-PR signal ``active_pr`` was built for."""
    monkeypatch.setattr(guard, "_lookup_pr_state", lambda *args, **kwargs: "OPEN")
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL} for review.")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


@pytest.mark.parametrize("failure", ["missing-gh", "gh-error", "bad-json", "timeout"])
def test_lookup_failure_still_guards(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """No answer from ``gh`` must fail closed, exactly like the pre-lookup guard."""

    def _run(*_a, **kwargs):
        if failure == "missing-gh":
            raise FileNotFoundError("gh")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd="gh", timeout=kwargs.get("timeout", 5))
        if failure == "gh-error":
            return subprocess.CompletedProcess(["gh"], 1, "", "not logged in")
        return subprocess.CompletedProcess(["gh"], 0, "not json", "")

    monkeypatch.setattr(guard.subprocess, "run", _run)
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL} for review.")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
    # The failure is cached too: a broken gh is not re-probed on every tick.
    assert guard._respawn_guard_pr_state_cache[_cache_key(kanban_home)][1] is None


def test_non_pr_comment_is_unaffected(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A comment with no PR URL never consults GitHub and never guards."""
    calls: list[tuple] = []
    monkeypatch.setattr(guard, "_lookup_pr_state", lambda *a, **k: calls.append(a) or "OPEN")
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, "All tests pass; see the summary above.")
        assert kbd.check_respawn_guard(conn, tid) is None
    assert calls == []


def test_pr_state_is_cached_per_repo_and_number(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two cards citing the same PR cost one lookup inside the TTL."""
    calls: list[tuple[str, str, int]] = []

    def _lookup(owner: str, repo: str, number: int, **_kwargs) -> str:
        calls.append((owner, repo, number))
        return "MERGED"

    monkeypatch.setattr(guard, "_lookup_pr_state", _lookup)
    with kbc.connect() as conn:
        first = _card_with_comment(conn, f"Opened {PR_URL}", title="first")
        second = _card_with_comment(conn, f"Also {PR_URL}", title="second")
        assert kbd.check_respawn_guard(conn, first) is None
        assert kbd.check_respawn_guard(conn, second) is None
    assert calls == [(OWNER, REPO, NUMBER)]


def test_pr_state_cache_expires(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached answer is reused only inside the TTL."""
    clock = {"now": 1_000.0}
    monkeypatch.setattr(guard.time, "monotonic", lambda: clock["now"])
    calls: list[int] = []

    def _lookup(owner: str, repo: str, number: int, **_kwargs) -> str:
        calls.append(number)
        return "MERGED"

    monkeypatch.setattr(guard, "_lookup_pr_state", _lookup)
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL}")
        guard.begin_respawn_guard_pr_lookup_pass(budget=10_000)
        assert kbd.check_respawn_guard(conn, tid) is None
        clock["now"] += guard._RESPAWN_GUARD_PR_STATE_TTL - 1
        guard.begin_respawn_guard_pr_lookup_pass(budget=10_000)
        assert kbd.check_respawn_guard(conn, tid) is None
        clock["now"] += 2
        guard.begin_respawn_guard_pr_lookup_pass(budget=10_000)
        assert kbd.check_respawn_guard(conn, tid) is None
    assert calls == [NUMBER, NUMBER]


def test_one_open_pr_in_a_mixed_comment_still_guards(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed PR beside an open one must not lift the guard for the open one."""
    states = {"1": "CLOSED", "2": "OPEN"}
    monkeypatch.setattr(
        guard,
        "_lookup_pr_state",
        lambda owner, repo, number, **_kwargs: states[str(number)],
    )
    with kbc.connect() as conn:
        tid = _card_with_comment(
            conn,
            "Landed https://github.com/o/r/pull/1, follow-up https://github.com/o/r/pull/2.",
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"state": "MERGED", "mergedAt": "2026-11-24T00:00:00Z"}, "MERGED"),
        ({"state": "CLOSED", "mergedAt": None}, "CLOSED"),
        ({"state": "OPEN", "mergedAt": None}, "OPEN"),
        ({"state": "open", "mergedAt": None}, "OPEN"),
        ({"state": "SOMETHING_NEW", "mergedAt": None}, None),
    ],
)
def test_lookup_pr_state_parses_gh_json(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch, payload: dict, expected: str | None
) -> None:
    """Pin the ``gh`` invocation and the state mapping it feeds the guard."""
    calls: list[list[str]] = []

    def _run(cmd, **_kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr(guard.subprocess, "run", _run)
    profile = str(kanban_home / "profiles" / "dev")
    assert guard._lookup_pr_state(OWNER, REPO, NUMBER, profile_home=profile) == expected
    assert calls == [
        [
            "gh",
            "pr",
            "view",
            str(NUMBER),
            "--repo",
            f"{OWNER}/{REPO}",
            "--json",
            "state,mergedAt",
        ]
    ]


def test_lookup_uses_the_assignee_profiles_github_credentials(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gh child gets the assignee's own token, never the ambient login."""
    monkeypatch.setenv("GH_TOKEN", "ambient-token")
    seen: list[str | None] = []

    def _run(cmd, **kwargs):
        env = kwargs.get("env") or {}
        seen.append(env.get("GH_TOKEN"))
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"state": "MERGED", "mergedAt": "t"}), "")

    monkeypatch.setattr(guard.subprocess, "run", _run)
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL}")
        assert kbd.check_respawn_guard(conn, tid) is None
    assert seen == ["dev-token"]


def test_same_pr_is_looked_up_separately_for_each_profile(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One profile's answer must not decide another profile's guard."""
    _live_profile(kanban_home, "alice", "alice-token")
    _live_profile(kanban_home, "bob", "bob-token")
    answers = {"alice-token": "MERGED", "bob-token": None}

    def _run(cmd, **kwargs):
        token = (kwargs.get("env") or {}).get("GH_TOKEN")
        state = answers[token]
        if state is None:
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 404")
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"state": state, "mergedAt": "t"}), "",
        )

    monkeypatch.setattr(guard.subprocess, "run", _run)
    with kbc.connect() as conn:
        alice = _card_with_comment(conn, f"Opened {PR_URL}", title="alice", assignee="alice")
        bob = _card_with_comment(conn, f"Opened {PR_URL}", title="bob", assignee="bob")
        assert kbd.check_respawn_guard(conn, alice) is None
        assert kbd.check_respawn_guard(conn, bob) == "active_pr"
        # Reverse direction: bob's cached failure must not hide alice's merge.
        guard._respawn_guard_pr_state_cache.clear()
        answers["alice-token"] = None
        answers["bob-token"] = "CLOSED"
        assert kbd.check_respawn_guard(conn, alice) == "active_pr"
        assert kbd.check_respawn_guard(conn, bob) is None


def test_missing_assignee_profile_keeps_the_guard(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An assignee whose profile cannot be resolved is unknown, not ambient."""
    monkeypatch.setenv("GH_TOKEN", "ambient-token")
    calls: list[object] = []
    monkeypatch.setattr(guard.subprocess, "run", lambda *a, **k: calls.append(k) or None)
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL}", assignee="ghost")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
    assert calls == []


def test_pass_budget_leaves_unverified_prs_guarded(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the pass budget is spent, later PRs stay held and are not cached."""
    clock = {"now": 50.0}
    monkeypatch.setattr(guard.time, "monotonic", lambda: clock["now"])
    calls: list[int] = []

    def _lookup(owner: str, repo: str, number: int, **kwargs) -> str:
        calls.append(number)
        clock["now"] += float(kwargs.get("timeout") or guard._RESPAWN_GUARD_PR_LOOKUP_TIMEOUT)
        return "MERGED"

    monkeypatch.setattr(guard, "_lookup_pr_state", _lookup)
    guard.begin_respawn_guard_pr_lookup_pass(budget=5)
    with kbc.connect() as conn:
        first = _card_with_comment(
            conn, "Opened https://github.com/o/r/pull/1", title="first",
        )
        second = _card_with_comment(
            conn, "Opened https://github.com/o/r/pull/2", title="second",
        )
        assert kbd.check_respawn_guard(conn, first) is None
        assert kbd.check_respawn_guard(conn, second) == "active_pr"
    assert calls == [1]
    assert not any(key[3] == 2 for key in guard._respawn_guard_pr_state_cache)

    # The skipped lookup is not a cached failure: the next pass can release it.
    guard.begin_respawn_guard_pr_lookup_pass(budget=5)
    with kbc.connect() as conn:
        assert kbd.check_respawn_guard(conn, second) is None
    assert calls == [1, 2]


def test_dispatch_pass_opens_and_closes_the_lookup_budget(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dispatch tick shares one budget, then leaves no expired deadline behind."""
    seen: list[float | None] = []
    real_begin = guard.begin_respawn_guard_pr_lookup_pass

    def _begin(budget=None):
        real_begin(budget)
        seen.append(guard._pr_lookup_pass_deadline)

    monkeypatch.setattr(guard, "begin_respawn_guard_pr_lookup_pass", _begin)
    monkeypatch.setattr(guard, "_lookup_pr_state", lambda *a, **k: "OPEN")
    with kbc.connect() as conn:
        _card_with_comment(conn, f"Opened {PR_URL}")
        kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: None, dry_run=True)
    assert seen and seen[0] is not None
    assert guard._pr_lookup_pass_deadline is None


def test_direct_guard_check_does_not_leave_a_pass_deadline(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A guard check outside dispatch uses the per-lookup timeout and leaves no deadline."""
    timeouts: list[float | None] = []

    def _lookup(owner: str, repo: str, number: int, **kwargs) -> str:
        timeouts.append(kwargs.get("timeout"))
        return "MERGED"

    monkeypatch.setattr(guard, "_lookup_pr_state", _lookup)
    with kbc.connect() as conn:
        tid = _card_with_comment(conn, f"Opened {PR_URL}")
        assert kbd.check_respawn_guard(conn, tid) is None
    assert timeouts == [float(guard._RESPAWN_GUARD_PR_LOOKUP_TIMEOUT)]
    assert guard._pr_lookup_pass_deadline is None

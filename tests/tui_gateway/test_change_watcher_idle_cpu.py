"""Idle-CPU, cooldown, backoff, and scope-settling contracts for ``tui_gateway.change_watcher``.

Regression tests for #165447 and #163930:
- Slow signature probes must stamp completion time (not start time) and apply cost-aware backoff
  so a multi-second walk never spins back-to-back on every 0.5 s loop tick.
- Unchanged ``skills.changed`` polls back off while idle and reset immediately on a real change.
- Publishing a new ``(home, project)`` scope in ``_skill_commands_by_key`` without any skill
  changing on disk must not broadcast a spurious ``skills.changed`` event.
- Repeated ticks over an unchanged served-profile set reuse resolved home paths instead of
  calling ``Path.resolve()`` on every 0.5 s tick.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import agent.skill_commands as sc
import tools.skills_tool as st
from tui_gateway import server


@pytest.fixture()
def isolated_watcher(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "skills").mkdir(parents=True)
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")

    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    if hasattr(server, "_change_backoff"):
        monkeypatch.setattr(server, "_change_backoff", {})
    if hasattr(server, "_watched_homes_cache"):
        monkeypatch.setattr(server, "_watched_homes_cache", None)
    server._reset_change_notice_state()

    events: list[tuple[str, dict | None]] = []
    monkeypatch.setattr(
        server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload))
    )
    return home, events


def test_slow_probe_honors_post_completion_cooldown_and_cost_backoff(isolated_watcher, monkeypatch):
    """A 3 s signature probe must not re-run 0.5 s after finishing (pre-probe stamping bug)."""
    _home, _events = isolated_watcher
    clock = [0.0]
    run_starts: list[float] = []

    def slow_probe():
        run_starts.append(clock[0])
        clock[0] += 3.0
        return (("", None, ("steady",)),)

    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": (5.0, slow_probe, dict)})

    # Simulate 20 loop iterations (each sleeping 0.5 s between passes).
    for _ in range(20):
        server._broadcast_watched_changes()
        clock[0] += 0.5

    # First run at t=0.0 finishes at t=3.0; 20 * 0.5s = 10s later (t=13.0) is still within
    # the cost-aware cooldown (3.0s * 20 = 60s), so it must have run only once.
    assert run_starts == [0.0]

    # Once past the 60 s cooldown from completion (t >= 63.0), it runs again.
    clock[0] = 63.5
    server._broadcast_watched_changes()
    assert run_starts == [0.0, 63.5]


def test_non_tree_watch_does_not_get_60s_cost_cooldown_after_transient_stall(isolated_watcher, monkeypatch):
    """A transient GIL/IO stall on a fast watch (like sessions.changed) must not mute it for 60 s."""
    _home, events = isolated_watcher
    clock = [100.0]
    sig = ["v1"]
    calls = [0]

    def probe():
        calls[0] += 1
        if calls[0] == 1:
            clock[0] += 3.0  # transient 3 s stall on first probe
        return sig[0]

    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"sessions.changed": (0.5, probe, dict)})
    monkeypatch.setattr(server, "_CHANGE_BROADCAST_FLOOR_S", {})

    server._broadcast_watched_changes()  # t=100..103, establishes baseline "v1"
    sig[0] = "v2"
    clock[0] = 103.6  # just past the 0.5 s base interval after completion at 103.0
    server._broadcast_watched_changes()
    assert ("sessions.changed", {}) in events


def test_skills_watch_backs_off_at_idle_and_resets_on_change(isolated_watcher, monkeypatch):
    """An unchanged skills watch backs off toward 30 s at idle and resets to base interval on change."""
    _home, events = isolated_watcher
    clock = [0.0]
    current_sig = [("v1",)]
    run_times: list[float] = []

    def probe():
        run_times.append(clock[0])
        return (("", None, tuple(current_sig)),)

    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        server,
        "_CHANGE_WATCHES",
        {"skills.changed": (server._CHANGE_WATCHES["skills.changed"][0], probe, *server._CHANGE_WATCHES["skills.changed"][2:])},
    )

    # Drive 120 simulated seconds at 0.5 s loop cadence with no skill changes.
    for _ in range(241):
        server._broadcast_watched_changes()
        clock[0] += 0.5

    # With idle backoff (5 -> 10 -> 20 -> 30s), 120 s should run <= 8 times (not 60 times at 2 s).
    assert len(run_times) <= 8
    assert events == []

    # Trigger a real skill change and advance past the current idle interval.
    current_sig[:] = [("v2",)]
    clock[0] = run_times[-1] + 30.5
    server._broadcast_watched_changes()
    assert ("skills.changed", {}) in events

    # After a real change, cadence resets to the base interval (5 s), not stuck at 30 s.
    after_change_t = run_times[-1]
    clock[0] = after_change_t + 5.5
    server._broadcast_watched_changes()
    assert run_times[-1] == after_change_t + 5.5


def test_publishing_a_new_scope_without_skill_changes_does_not_broadcast_skills_changed(
    isolated_watcher, monkeypatch, tmp_path
):
    """Opening a session in a new repo publishes its scope; without a real skill change on disk,
    that scope addition must not broadcast ``skills.changed`` to every connected client."""
    home, events = isolated_watcher
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(st, "SKILLS_DIR", home / "skills")
    monkeypatch.setattr(sc, "_skill_commands_by_key", {})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": server._CHANGE_WATCHES["skills.changed"]})

    repo_b = tmp_path / "repo-b"
    (repo_b / ".git").mkdir(parents=True)
    (repo_b / ".hermes" / "skills").mkdir(parents=True)
    (home / "config.yaml").write_text(
        f"skills:\n  trusted_project_dirs:\n    - {repo_b}\n", encoding="utf-8"
    )

    server._broadcast_watched_changes(now=0.0)
    assert events == []

    # A new session publishes repo_b's scope, with zero disk changes.
    sc._skill_commands_by_key[("local", str(home), str(repo_b))] = {}
    server._broadcast_watched_changes(now=10.0)
    assert events == []

    # Installing a real skill in repo_b after its scope was seeded DOES broadcast.
    new_skill = repo_b / ".hermes" / "skills" / "fresh-skill"
    new_skill.mkdir()
    (new_skill / "SKILL.md").write_text("---\nname: fresh-skill\ndescription: d\n---\nbody\n", encoding="utf-8")
    server._broadcast_watched_changes(now=20.0)
    assert events == [("skills.changed", {})]


def test_explicit_now_follows_the_live_backoff_rules(isolated_watcher, monkeypatch):
    """``_broadcast_watched_changes(now=...)`` pins the clock but keeps the same due/backoff path
    as the live loop: an unchanged skills poll backs off instead of re-running every base interval."""
    _home, _events = isolated_watcher
    run_times: list[float] = []
    entry = server._CHANGE_WATCHES["skills.changed"]

    def probe():
        run_times.append(len(run_times))
        return (("", None, ("steady",)),)

    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": (entry[0], probe, *entry[2:])})
    base = entry[0]
    server._broadcast_watched_changes(now=0.0)  # seed: next due after base
    server._broadcast_watched_changes(now=base)  # unchanged: interval doubles
    assert len(run_times) == 2
    server._broadcast_watched_changes(now=2 * base)  # within the doubled interval: skipped
    assert len(run_times) == 2
    server._broadcast_watched_changes(now=3 * base)
    assert len(run_times) == 3


def _publish_repo_scope(home, repo, monkeypatch):
    """Stand in for an open TUI fetching *repo*'s catalog: publishes its scope and baseline sig."""
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    st.clear_skills_cache()
    token = set_session_cwd(str(repo))
    try:
        return sc.get_skill_commands()
    finally:
        reset_session_cwd(token)


@pytest.fixture()
def repo_b_scope(isolated_watcher, monkeypatch, tmp_path):
    home, events = isolated_watcher
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(st, "SKILLS_DIR", home / "skills")
    monkeypatch.setattr(sc, "_skill_commands_by_key", {})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": server._CHANGE_WATCHES["skills.changed"]})
    repo_a, repo_b = tmp_path / "repo-a", tmp_path / "repo-b"
    for repo in (repo_a, repo_b):
        (repo / ".git").mkdir(parents=True)
        (repo / ".hermes" / "skills").mkdir(parents=True)
    (home / "config.yaml").write_text(
        f"skills:\n  trusted_project_dirs:\n    - {repo_a}\n    - {repo_b}\n", encoding="utf-8"
    )
    monkeypatch.chdir(repo_a)
    return home, events, repo_b


def test_skill_installed_before_a_new_scope_is_first_watched_still_broadcasts(repo_b_scope, monkeypatch):
    """A TUI fetches repo B's catalog, then a skill lands in B before the watcher's next poll first
    includes B. B is absent from the previous signature, so the diff must compare it against the
    baseline its command map was published at, or the TUI never hears ``skills.changed``."""
    home, events, repo_b = repo_b_scope
    server._broadcast_watched_changes(now=0.0)  # seeds without B
    assert events == []

    assert "/late-skill" not in _publish_repo_scope(home, repo_b, monkeypatch)
    late = repo_b / ".hermes" / "skills" / "late-skill"
    late.mkdir()
    (late / "SKILL.md").write_text("---\nname: late-skill\ndescription: d\n---\nbody\n", encoding="utf-8")

    server._broadcast_watched_changes(now=10.0)  # first poll that includes B
    assert events == [("skills.changed", {})]


def test_new_scope_matching_its_published_baseline_stays_quiet(repo_b_scope, monkeypatch):
    """A scope whose live signature equals the baseline it was published at is not a change."""
    home, events, repo_b = repo_b_scope
    server._broadcast_watched_changes(now=0.0)
    _publish_repo_scope(home, repo_b, monkeypatch)
    server._broadcast_watched_changes(now=10.0)
    assert events == []


def test_watched_profile_homes_reuses_resolved_paths_across_idle_ticks(isolated_watcher, monkeypatch, tmp_path):
    """Steady-state 0.5 s ticks must not re-run ``Path.resolve()`` for unchanged served homes."""
    _home, _events = isolated_watcher
    coder = tmp_path / "profiles" / "coder"
    ops = tmp_path / "profiles" / "ops"
    coder.mkdir(parents=True)
    ops.mkdir(parents=True)
    monkeypatch.setattr(server, "_served_profile_homes", {coder, ops})

    resolve_calls = 0
    real_resolve = Path.resolve

    def counting_resolve(self, *args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting_resolve)

    first = server._watched_profile_homes()
    after_first = resolve_calls
    assert after_first > 0

    for _ in range(10):
        assert server._watched_profile_homes() == first

    assert resolve_calls == after_first

    # Adding a new served profile invalidates the cache immediately.
    extra = tmp_path / "profiles" / "extra"
    extra.mkdir(parents=True)
    server._served_profile_homes.add(extra)
    updated = server._watched_profile_homes()
    assert extra in updated.values()
    assert resolve_calls > after_first


def test_a_large_roster_is_resolved_once_not_on_every_tick(isolated_watcher, monkeypatch, tmp_path):
    """Two paths per served home overflowed the path cache past 128 profiles: every tick emptied it and resolved
    all of them again (#180911)."""
    homes = [tmp_path / "profiles" / f"p{i}" for i in range(300)]
    monkeypatch.setattr(server, "_served_profile_homes", set(homes))

    def tick():
        for home in server._served_skin_roots():
            server._resolve_path_cached(home / "state.db")

    tick()
    resolved = []
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: (resolved.append(self), real(self, *a, **k))[1])
    tick()
    assert resolved == []

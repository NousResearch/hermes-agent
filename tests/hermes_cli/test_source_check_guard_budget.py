"""The passive update check bounds the downgrade guard's git probes (#148759, #155862).

The guard asks git whether the offered release descends from HEAD and whether it defines the
runtime ledger. When the offered release commit is not in the local object store those probes are
expensive: on a 2.5M-object blobless clone (Linux, git 2.43.0) `git cat-file -e <absent sha>` took
46.3 s and 512 MB RSS, and `merge-base --is-ancestor` / `rev-list --missing=error` were still
running at the 20 s probe cap. `GIT_TRACE` under `GIT_NO_LAZY_FETCH=1` shows no fetch child, so this
is git's promisor-pack walk rather than a download — probing existence first is no shortcut. Against
a present commit the same probes take 0.1 s, so the cost is bimodal in clone size and git version
(it did not reproduce on Windows with git 2.55: 0.04 s).

Treated as a set with one 20 s timeout each, those probes outlived the 30 s Desktop gives
``hermes:api`` and the 15 s it gives ``hermes --version``.

What the probes cannot answer inside the budget stays *unknown*, which the guard already treats as
"never a reason to refuse"; the caller then falls through to the GitHub verdict it already consults.
"""
import sys
import textwrap
import time

import pytest

from hermes_cli import source_check as sc
from hermes_cli import update_downgrade_guard as guard


@pytest.fixture
def checkout(tmp_path):
    return sc._Checkout(root=tmp_path, git="git", embedded=None, head="a" * 40,
                        current_branch="main",
                        origin="https://github.com/NousResearch/hermes-agent.git",
                        repository="NousResearch/hermes-agent", dirty=False)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Drive the real `_update_refuses` through stubbed probes, ledgers and network.

    Each recorded probe advances a fake clock by the whole timeout it was given, which is what a
    `merge-base` against an absent release commit costs in practice. Both probe seams and
    `_github_predates_runtime` are stubbed so nothing here reaches git, the network or a real
    session store.
    """
    state = {"seen": [], "now": 1000.0, "remote": None, "remote_asked": [], "scan_cost": 0.0}

    def fake_probe(*args, timeout=5, **_kwargs):
        state["seen"].append(timeout)
        state["now"] += timeout  # git ran until its timeout and answered nothing

    def fake_remote(repository, sha, cache_file):
        state["remote_asked"].append(sha)
        return state["remote"]

    def fake_ledgered(home):
        state["now"] += state["scan_cost"]  # the scan itself is on the clock
        return [("", tmp_path)]

    # Patch both seams: the guard may bound its probes through `_guard_probe_run` or `_git_run`,
    # and these tests are about the budget arithmetic, not about which runner carries it.
    monkeypatch.setattr(sc, "_guard_probe_run", fake_probe)
    monkeypatch.setattr(sc, "_git_run", fake_probe)
    monkeypatch.setattr(sc, "_monotonic", lambda: state["now"])
    monkeypatch.setattr(sc, "_github_predates_runtime", fake_remote)
    monkeypatch.setattr(guard, "_ledgered_profiles", fake_ledgered)
    state["home"] = tmp_path / "home"
    return state


def test_the_guard_spends_one_budget_instead_of_twenty_seconds_per_probe(checkout, harness):
    """Two probes at the old per-probe timeout were 40 s of a 15 s caller budget."""
    assert sc._update_refuses(checkout, "b" * 40, harness["home"]) is False
    assert harness["seen"], "the guard never ran a probe"
    assert harness["seen"][0] == pytest.approx(sc._GUARD_BUDGET_SECONDS)
    assert sum(harness["seen"]) <= sc._GUARD_BUDGET_SECONDS, harness["seen"]


def test_the_budget_starts_at_the_first_probe_not_at_the_ledger_scan(checkout, harness):
    """A slow ledger scan runs before the probes and must not eat the git budget.

    The cost is charged *inside* the stubbed scan, so an implementation that starts the deadline on
    entry to `_update_refuses` hands the first probe almost nothing and fails here.
    """
    harness["scan_cost"] = sc._GUARD_BUDGET_SECONDS * 3

    assert sc._update_refuses(checkout, "b" * 40, harness["home"]) is False
    assert harness["seen"][0] == pytest.approx(sc._GUARD_BUDGET_SECONDS), harness["seen"]


def test_a_probe_below_the_floor_is_not_spawned(checkout, harness, monkeypatch):
    """Once less than `_MIN_PROBE_SECONDS` is left, no process is started at all.

    The first probe answers (not an ancestor) but eats all but a sliver of the budget, so the next
    probe would be a spawn that could only be killed — what the floor exists to avoid.
    """
    assert sc._MIN_PROBE_SECONDS < sc._GUARD_BUDGET_SECONDS  # the floor is below the budget

    def slow_first_probe(argv, *, timeout, cwd=None, env=None):
        harness["seen"].append(timeout)
        harness["now"] += timeout - sc._MIN_PROBE_SECONDS / 2  # leaves less than the floor
        return 1  # not an ancestor: the guard would go on to the schema probe

    monkeypatch.setattr(sc, "_guard_probe_run", slow_first_probe)
    assert sc._update_refuses(checkout, "b" * 40, harness["home"]) is False
    assert len(harness["seen"]) == 1, harness["seen"]


def test_a_stalled_guard_still_reports_the_github_verdict(checkout, harness):
    """A timed-out probe is unknown, not "not a downgrade": a release GitHub says predates the
    runtime is still held, which is what makes the budget safe rather than merely fast."""
    harness["remote"] = True
    assert sc._update_refuses(checkout, "b" * 40, harness["home"]) is True
    assert harness["remote_asked"] == ["b" * 40]


def test_a_readable_local_schema_still_answers_without_the_network(checkout, monkeypatch):
    """Semantics are unchanged: a schema the probes can read decides locally, no remote call."""
    asked: list[str] = []
    commands: list[str] = []
    answers = {"merge-base": 1, "rev-list": 0, "grep": 0}  # not ancestry; readable schema: no refusal

    def fake_probe_run(argv, *, timeout, cwd=None, env=None):
        commands.append(argv[1])
        return answers[argv[1]] if argv[1] in answers else -1

    monkeypatch.setattr(sc, "_guard_probe_run", fake_probe_run)
    monkeypatch.setattr(sc, "_github_predates_runtime",
                        lambda repository, sha, cache: asked.append(sha))
    monkeypatch.setattr(guard, "_ledgered_profiles", lambda home: [("", checkout.root)])

    assert sc._update_refuses(checkout, "b" * 40, checkout.root / "home") is False
    assert commands == ["merge-base", "rev-list", "grep"], commands  # no probe went unmodelled
    assert asked == []


def test_a_forward_release_answers_on_the_first_probe(checkout, harness, monkeypatch):
    """The common case — the release descends from HEAD — costs one probe, not the deadline."""
    def fake_probe_run(argv, *, timeout, cwd=None, env=None):
        harness["seen"].append(timeout)
        return 0

    monkeypatch.setattr(sc, "_guard_probe_run", fake_probe_run)
    assert sc._update_refuses(checkout, "b" * 40, harness["home"]) is False
    assert harness["seen"] == [pytest.approx(sc._GUARD_BUDGET_SECONDS)], harness["seen"]


def test_the_guard_runs_its_probes_through_the_bounded_runner(tmp_path, monkeypatch):
    """`bounded_probe_run`, not bare `subprocess.run`, and with lazy fetch disabled.

    `run()`'s post-timeout cleanup is unbounded on Windows (measured there: 2 s timeout, 10.1 s
    wall, with a grandchild holding the pipes), so a time budget needs a bounded kill.
    `bounded_probe_run` exists for that class (#68609 / #66037). This test pins that the guard uses
    it and keeps `GIT_NO_LAZY_FETCH`; the wall-clock proof is the real-subprocess test below.
    """
    calls: list[tuple[list[str], float, dict]] = []
    from hermes_cli import _subprocess_compat

    def fake_bounded(argv, *, timeout, **kwargs):
        calls.append((list(argv), timeout, kwargs))
        # a probe that timed out

    monkeypatch.setattr(_subprocess_compat, "bounded_probe_run", fake_bounded)
    monkeypatch.setattr(sc, "_github_predates_runtime", lambda *a: None)
    monkeypatch.setattr(guard, "_ledgered_profiles", lambda home: [("", tmp_path)])
    co = sc._Checkout(root=tmp_path, git="git", embedded=None, head="a" * 40,
                      current_branch="main",
                      origin="https://github.com/NousResearch/hermes-agent.git",
                      repository="NousResearch/hermes-agent", dirty=False)

    assert sc._update_refuses(co, "b" * 40, tmp_path / "home") is False
    assert calls, "the guard did not go through bounded_probe_run"
    argv, timeout, kwargs = calls[0]
    assert argv[:2] == ["git", "merge-base"]
    assert timeout <= sc._GUARD_BUDGET_SECONDS
    assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"


def test_a_timed_out_probe_reads_as_unknown_not_a_definite_answer():
    """The contract the budget rests on, proved against a real child process.

    A killed probe that came back with an exit code would be read by `target_predates_runtime` as a
    definite "not an ancestor", which could offer a downgrade the updater refuses. `None` keeps it
    unknown.
    """
    start = time.monotonic()
    code = sc._guard_probe_run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)
    elapsed = time.monotonic() - start
    assert code is None
    assert elapsed < 5, f"a 0.5 s probe took {elapsed:.1f}s"


def test_a_grandchild_holding_the_pipes_cannot_outlive_the_timeout(tmp_path):
    """The same contract when the child leaves a descendant holding the captured handles."""
    holder = tmp_path / "holder.py"
    holder.write_text(textwrap.dedent("""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        time.sleep(30)
    """), encoding="utf-8")

    start = time.monotonic()
    code = sc._guard_probe_run([sys.executable, str(holder)], timeout=0.5)
    elapsed = time.monotonic() - start
    assert code is None
    assert elapsed < 8, f"a 0.5 s probe took {elapsed:.1f}s with a pipe-holding descendant"


def test_an_unusable_git_is_unknown_not_a_crash(tmp_path):
    """A missing git binary must read as unknown; an exception here would become `check-failed`."""
    assert sc._guard_probe_run([str(tmp_path / "no-such-git"), "rev-parse", "HEAD"], timeout=5) is None

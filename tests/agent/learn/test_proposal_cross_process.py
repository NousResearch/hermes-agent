"""Cross-process invariants for the persisted /learn proposal store (agent/learn/proposal.py).

The CLI and the gateway are separate processes sharing ``$HERMES_HOME/learn/proposals``; each
child below builds its own ``ProposalStore`` on that directory, exactly like they do.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from tests.waiting import wait_until

REPO = Path(__file__).resolve().parents[3]

CHILD = textwrap.dedent(
    """
    import json, os, sys
    from tests.waiting import wait_until
    from pathlib import Path
    from agent.learn.proposal import Current, LessonKind, ProposalError, ProposalScope, ProposalStore

    op, state, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    scope = ProposalScope("s1", "default", "/repo")
    store = ProposalStore(state)

    def wait_for(name):
        wait_until((work / name).exists, timeout=20, what=name)

    def slow_reader(kind, destination):
        if op in ("approve", "stage"):
            wait_until(lambda: len(list(work.glob("entered-" + op + "-*"))) == 2,
                       timeout=20, what="both contenders started")
        if destination != "AGENTS.md":
            return Current(None, "/repo/" + destination, "absent")
        return Current("old\\n", "/repo/AGENTS.md", "old")

    def payload(after):
        return {"lessons": [{"kind": "rule", "destination": "AGENTS.md", "evidence": "e",
                             "reason": "r", "before": "old\\n", "after": after}]}

    def result(**kw):
        print(json.dumps(kw))

    if op in ("approve", "stage"):
        (work / ("ready-" + str(os.getpid()))).touch()
    if op == "approve":
        view = json.loads((work / "view.json").read_text())
        wait_for("go")
        (work / ("entered-approve-" + str(os.getpid()))).touch()
        def apply(changes):
            with open(work / "applied.log", "a") as fh:
                fh.write(sys.argv[4] + "\\n")
        try:
            store.approve(scope, view["version"], view["digest"], slow_reader, apply)
            result(ok=True)
        except ProposalError as exc:
            result(ok=False, error=str(exc))
    elif op == "stage":
        wait_for("go")
        (work / ("entered-stage-" + str(os.getpid()))).touch()
        view = store.stage(scope, payload(sys.argv[4]), slow_reader)
        result(version=view.version, digest=view.digest)
    elif op == "turn":  # a model turn: begin, think (no lock held), then stage with its token
        token = store.begin(scope)
        (work / ("began-" + sys.argv[4])).write_text(str(token))
        wait_for("finish-" + sys.argv[4])
        try:
            view = store.stage(scope, payload(sys.argv[4]), slow_reader, generation=token)
            result(ok=True, version=view.version)
        except ProposalError as exc:
            result(ok=False, error=str(exc))
    """
)


def _spawn(op, state, work, arg=""):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERMES_", "PYTHON"))}
    env["PYTHONPATH"] = str(REPO)
    return subprocess.Popen(
        [sys.executable, "-c", CHILD, op, str(state), str(work), arg],
        cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )


def _result(proc):
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    return json.loads(out.strip().splitlines()[-1])


def _wait_file(path: Path) -> None:
    wait_until(path.exists, timeout=20, what=path.name)


def test_separate_processes_get_one_approval_and_unique_versions(tmp_path):
    from agent.learn.proposal import Current, ProposalScope, ProposalStore

    state, work = tmp_path / "proposals", tmp_path / "work"
    work.mkdir()
    view = ProposalStore(state).stage(
        ProposalScope("s1", "default", "/repo"),
        {"lessons": [{"kind": "rule", "destination": "AGENTS.md", "evidence": "e", "reason": "r",
                      "before": "old\n", "after": "v1\n"}]},
        lambda k, d: Current("old\n", "/repo/AGENTS.md", "old"))
    (work / "view.json").write_text(json.dumps({"version": view.version, "digest": view.digest}))
    approvers = [_spawn("approve", state, work, name) for name in ("cli", "gateway")]
    for child in approvers:
        _wait_file(work / f"ready-{child.pid}")
    (work / "go").write_text("")
    outcomes = [_result(p) for p in approvers]
    assert len((work / "applied.log").read_text().splitlines()) == 1, outcomes
    assert sorted(o["ok"] for o in outcomes) == [False, True], outcomes

    # Two processes revising at once must never mint the same (or an already used) version.
    (work / "go").unlink()
    stagers = [_spawn("stage", state, work, f"rule {n}\n") for n in (1, 2)]
    for child in stagers:
        _wait_file(work / f"ready-{child.pid}")
    (work / "go").write_text("")
    assert sorted(_result(p)["version"] for p in stagers) == [view.version + 1, view.version + 2]


def test_newer_turn_or_approval_window_never_resurrects_a_stale_revision(tmp_path):
    from agent.learn.proposal import Current, ProposalScope, ProposalStore

    state, work = tmp_path / "proposals", tmp_path / "work"
    work.mkdir()
    scope = ProposalScope("s1", "default", "/repo")
    store = ProposalStore(state)
    v1 = store.stage(scope, {"lessons": [{"kind": "rule", "destination": "AGENTS.md", "evidence": "e",
                                          "reason": "r", "before": "old\n", "after": "v1\n"}]},
                     lambda k, d: Current("old\n", "/repo/AGENTS.md", "old"))

    old_turn = _spawn("turn", state, work, "old")  # gateway: /learn --revise starts a model turn
    _wait_file(work / "began-old")
    # While that turn is thinking, no lock is held and the reviewed v1 is already withdrawn.
    assert store.pending(scope) is None
    try:
        store.approve(scope, v1.version, v1.digest, lambda k, d: Current("old\n", "/repo/AGENTS.md", "old"),
                      lambda c: None)
        raise AssertionError("v1 approved while a revision was in flight")
    except Exception as exc:
        assert "no pending" in str(exc)
    assert old_turn.poll() is None  # still waiting for finish-old, not the child timeout

    new_turn = _spawn("turn", state, work, "new")  # a newer revision (CLI) starts and finishes first
    _wait_file(work / "began-new")
    (work / "finish-new").write_text("")
    assert _result(new_turn)["ok"] is True
    (work / "finish-old").write_text("")  # the older turn's answer arrives last
    old = _result(old_turn)
    assert old["ok"] is False and "stale" in old["error"]
    pending = store.pending(scope)
    assert pending is not None and pending.lessons[0].after == "new"

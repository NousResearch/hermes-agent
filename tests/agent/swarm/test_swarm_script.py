"""A swarm script's steps: recorded, replayed on resume, and rerun from the first one that differs."""

import threading

import pytest

from agent.swarm import runtime, script
from agent.swarm.journal import Journal
from agent.swarm.runtime import AgentRun


class Agents:
    """Stands in for the engine: answers every prompt and remembers what it was asked."""

    def __init__(self):
        self.asked, self.failing, self.lock = [], set(), threading.Lock()

    def __call__(self, prompt, **_):
        with self.lock:
            self.asked.append(prompt)
        if prompt == "die":
            raise KeyboardInterrupt  # the process ends here
        if prompt in self.failing:
            return AgentRun("", None, "failed", None, "c", "no")
        return AgentRun(f"<{prompt}>", None, "completed", None, "c")


@pytest.fixture
def swarm(tmp_path, monkeypatch):
    agents = Agents()
    monkeypatch.setattr(script, "run_agent", agents)
    monkeypatch.setattr(runtime, "_slots", None)
    monkeypatch.setattr(runtime, "_stopped", threading.Event())
    (tmp_path / "results").mkdir()

    def attempt(body, **options):
        """One process running *body*; what it asked the model, and the journal it leaves."""
        agents.asked.clear()
        journal = Journal(tmp_path / "journal.jsonl", write=True)
        execution = script.Execution(journal, tmp_path / "results", **options)
        try:
            with script.executing(execution):
                body()
            journal.forget_unreached()
        finally:
            journal.close()
        return sorted(agents.asked), journal

    attempt.agents, attempt.folder = agents, tmp_path
    return attempt


def _pipeline(items, *, stage="check", last="end"):
    def body():
        plan = script.agent("plan").text
        rows = script.map_items(f"{stage} {{item}} {plan}", items)
        script.agent(last + "".join(r.text for r in rows))
    return body


def test_a_killed_run_resumes_without_asking_for_a_finished_step(swarm):
    def dies():
        script.agent("plan")
        script.map_items("check {item} <plan>", ["a", "b"])
        script.agent("die")

    with pytest.raises(KeyboardInterrupt):
        swarm(dies)
    with open(swarm.folder / "journal.jsonl", "a", encoding="utf-8") as torn:
        torn.write('{"e": "end", "pos": "3", "sta')  # the kill cut the line it was writing
    asked, journal = swarm(_pipeline(["a", "b"]))
    assert asked == ["end<check a <plan>><check b <plan>>"]
    assert journal.cut_off == ["die"]
    assert swarm(_pipeline(["a", "b"]))[0] == []


def test_an_edit_reruns_the_changed_step_and_everything_after_it(swarm):
    swarm(_pipeline(["a", "b", "c"]))
    asked, journal = swarm(_pipeline(["b", "x", "a", "c"]))  # one item added, the others moved
    assert asked == ["check x <plan>", "end<check b <plan>><check x <plan>><check a <plan>><check c <plan>>"]
    assert journal.difference["why"] == "list"

    def last_step_ignores_the_map():
        script.agent("plan")
        script.map_items("other {item}", ["a"])
        script.agent("end<check b <plan>><check x <plan>><check a <plan>><check c <plan>>")

    asked, journal = swarm(last_step_ignores_the_map)
    assert len(asked) == 2  # the same last prompt is asked again: what came before it is different now
    assert journal.counts() == {"finished": 3, "failed": 0, "running": 0, "waiting": 0}


def test_one_failed_item_leaves_the_rest_and_is_tried_again_on_resume(swarm):
    swarm.agents.failing = {"do 4"}
    seen = []

    def body():
        runs = script.map_items("do {item}", range(6))
        seen[:] = [run.ok for run in runs]
        script.parallel([lambda: script.agent("x"), lambda: 1 / 0])

    _, journal = swarm(body)
    assert seen == [True, True, True, True, False, True]
    assert journal.counts()["failed"] == 1
    swarm.agents.failing = set()
    assert swarm(body)[0] == ["do 4", "x"]
    assert all(seen)


def test_a_failed_pilot_pauses_before_the_rest_of_the_list(swarm):
    swarm.agents.failing = {"do 1"}
    body = lambda: script.map_items("do {item}", range(50), pilot=2)
    with pytest.raises(script.SwarmPaused):
        swarm(body)
    assert sorted(swarm.agents.asked) == ["do 0", "do 1"]
    asked, journal = swarm(body, skip_pilot=True)
    assert len(asked) == 49 and journal.counts()["failed"] == 1


def test_a_stop_ends_the_script_and_records_no_failure(swarm, monkeypatch):
    def stopped_while_working(prompt, **_):
        runtime._stopped.set()
        return AgentRun("", None, "interrupted", None, "c", "stopped")

    monkeypatch.setattr(script, "run_agent", stopped_while_working)

    def body():
        try:
            script.map_items("do {item}", range(30), pilot=0)
        except Exception:
            pytest.fail("a script's own except must not swallow the stop")

    with pytest.raises(script.SwarmStopped):
        swarm(body)
    counts = Journal(swarm.folder / "journal.jsonl").counts()
    assert counts["failed"] == 0 and counts["finished"] == 0

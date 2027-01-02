"""A swarm script's steps: recorded, replayed on resume, and rerun from the first one that differs."""

import os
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


def _reviews(*branches):
    """A parallel of branches that each run their steps in a row, and a last step whose own prompt never changes."""
    def body():
        script.parallel([lambda steps=steps: [script.agent(step) for step in steps] for steps in branches])
        script.agent("count")
    return body


@pytest.mark.parametrize("edited, asked_again, difference", [
    ([["ui", "a11y"], ["api"]], ["count"], ("text", "removed")),
    ([["ui", "text"], ["api"]], ["count", "text"], ("text", "changed")),  # it moved up to the removed one's place
    ([["ui", "a11y", "text"], []], ["count"], ("api", "removed")),
    ([["ui", "a11y", "text"]], ["count"], ("parallel", "list")),
    ([["api"]], ["api", "count"], ("parallel", "list")),
    ([["ui", "a11y", "text"], ["api"]], [], None),
], ids=["last-step", "middle-step", "every-step-of-a-branch", "last-branch", "first-branch", "unchanged"])
def test_a_shorter_parallel_reruns_what_was_built_on_it(swarm, edited, asked_again, difference):
    swarm(_reviews(["ui", "a11y", "text"], ["api"]))
    asked, journal = swarm(_reviews(*edited))
    assert asked == asked_again
    assert journal.difference == (difference and dict(zip(("label", "why"), difference)))
    assert swarm(_reviews(*edited))[0] == []


def test_a_shorter_nested_branch_reruns_the_steps_after_every_level(swarm):
    def body(inner):
        def outer():
            script.parallel([lambda: [script.agent(step) for step in inner]])
            script.agent("after the inner one")
        return lambda: (script.parallel([outer, lambda: script.agent("sibling")]), script.agent("last"))

    swarm(body(["a", "b"]))
    assert swarm(body(["a"]))[0] == ["after the inner one", "last"]


def test_a_step_belongs_to_the_folder_it_really_works_in(swarm, monkeypatch):
    for name in ("one", "two"):
        (swarm.folder / name).mkdir()

    def body(folder):
        def run():
            monkeypatch.chdir(swarm.folder / folder)
            script.agent("here")
            script.agent("dot", cwd=".")
            script.map_items("item {item}", ["x"])
        return run

    swarm(body("one"))
    assert swarm(body("one"))[0] == []
    assert swarm(body("two"))[0] == ["dot", "here", "item x"]
    os.symlink(swarm.folder / "two", swarm.folder / "link")
    assert swarm(body("link"))[0] == []  # the same folder under another name


def test_an_error_between_two_agents_of_a_branch_keeps_the_finished_ones(swarm):
    down = []

    def branch():
        script.agent("first")
        if down:
            raise ConnectionError("for a moment")
        script.agent("second")

    def body():
        script.parallel([branch])
        script.agent("final")

    swarm(body)
    down.append(True)
    assert swarm(body)[0] == []
    down.clear()
    asked, journal = swarm(body)
    assert asked == [] and journal.difference is None


def test_a_stop_keeps_the_waiting_functions_of_a_parallel_from_starting(swarm):
    ran = []

    def call(name):
        ran.append(name)
        runtime._stopped.set()

    with pytest.raises(script.SwarmStopped):
        swarm(lambda: script.parallel([lambda: call("a"), lambda: call("b")], limit=1))
    assert ran == ["a"]

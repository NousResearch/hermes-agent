"""A tool-search benchmark run deletes the temporary home it allocated, whatever HERMES_HOME says by then."""

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVALS = Path(__file__).resolve().parents[3] / "evals" / "tool_search"

SCENARIO = {"id": "s", "description": "", "prompt": "", "correct": [], "distractors": [], "family": "D"}


@pytest.mark.parametrize("script, run", [
    ("tool_search_livetest", lambda m, out: m.run_one_scenario(SCENARIO, True, out)),
    ("tool_search_livetest2", lambda m, out: m.run_one(SCENARIO, "enabled", 1, out)),
    ("tool_search_livetest_ue", lambda m, out: m.run_one(SCENARIO, "bridge", "small", 1, out)),
    ("tool_search_livetest_ue_disc", lambda m, out: m.run_one(SCENARIO, "bridge", 1, out)),
    ("tool_search_livetest_ue_hard", lambda m, out: m.run_one(SCENARIO, "bridge", 1, out)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_run_that_repoints_hermes_home_deletes_only_its_own_home(tmp_path, monkeypatch, script, run):
    monkeypatch.syspath_prepend(str(EVALS))
    monkeypatch.setenv("HERMES_HOME", os.environ["HERMES_HOME"])  # the run overwrites it: restore it afterwards
    module, base = importlib.import_module(script), importlib.import_module("tool_search_livetest")
    allocated, unrelated = tmp_path / "allocated" / ".hermes", tmp_path / "unrelated" / ".hermes"
    for home in (allocated, unrelated):
        home.mkdir(parents=True)

    class RepointingAgent:
        def __init__(self, **_kwargs):
            os.environ["HERMES_HOME"] = str(unrelated)

        def run_conversation(self, **_kwargs):
            return {"final_response": "", "messages": []}

    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=RepointingAgent))
    monkeypatch.setattr(base, "setup_isolated_home", lambda *_args, **_kwargs: allocated)
    monkeypatch.setattr(base, "FIXTURE_NOTES", tmp_path / "notes.txt")
    monkeypatch.setattr(base, "reset_module_state", lambda: None)  # it would drop the stub agent
    for register in ("register_fake_tools", "register_epic_tools", "register_epic_tools_adversarial"):
        for owner in (module, base):
            if hasattr(owner, register):
                monkeypatch.setattr(owner, register, lambda *_args: 0)

    record = run(module, tmp_path)

    assert record["error"] is None
    assert os.environ["HERMES_HOME"] == str(unrelated)
    assert unrelated.is_dir() and not allocated.parent.exists()

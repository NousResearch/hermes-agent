"""Identical-ARGS streak (#67889): the same (tool, args) call repeated with nothing between, whatever it returns.

The result-keyed identical-call streak never forms when a call's output differs every time (a command that prints
random or timestamped data, a background launch that returns a fresh pid). Field case: a model re-ran one
`terminal` command that printed a random array ~420 times in one turn, and no guard fired. This streak steers at
``identical_args_steer_after`` and halts the turn at ``identical_args_halt_after``, ignoring the result.

These assert behavior contracts, not message snapshots.
"""

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController

CMD = {"command": "python -c \"import numpy as np; print(np.random.randint(-127, 127, 32))\""}


def _run(controller, n, tool="terminal", args=None, vary=True):
    """Observe n consecutive calls; each result differs when vary=True (the field shape)."""
    out = []
    for i in range(n):
        out.append(controller.observe_call(tool, args or CMD, f"[{i} {i * 7 % 13} {i * 11 % 17}]" if vary else "same"))
    return out


def _steers(observations):
    return [o.steer for o in observations]


def test_no_steer_below_threshold():
    c = ToolCallGuardrailController()
    assert all(s is None for s in _steers(_run(c, 7)))


def test_steers_at_threshold_even_though_every_result_differs():
    c = ToolCallGuardrailController()
    obs = _run(c, 8)
    assert obs[-1].steer is not None
    assert obs[-1].steer.action == "steer"
    assert obs[-1].steer.code == "identical_args_streak_steer"
    assert obs[-1].notice  # the steer rides the tool result
    assert c.halt_decision is None


def test_steer_count_rises_while_replaying():
    c = ToolCallGuardrailController()
    obs = _run(c, 12)
    counts = [o.steer.count for o in obs[7:]]
    assert counts == sorted(counts) and counts[0] == 8 and counts[-1] == 12


def test_halts_at_halt_threshold():
    c = ToolCallGuardrailController()
    obs = _run(c, 16)
    assert obs[-1].steer.action == "halt"
    assert obs[-1].steer.code == "identical_args_streak_halt"
    assert c.halt_decision is not None and c.halt_decision.should_halt


def test_halt_does_not_depend_on_hard_stop_enabled():
    cfg = ToolCallGuardrailConfig(hard_stop_enabled=False)
    c = ToolCallGuardrailController(cfg)
    _run(c, 16)
    assert c.halt_decision is not None


def test_any_other_call_in_between_resets_the_streak():
    c = ToolCallGuardrailController()
    _run(c, 7)
    c.observe_call("write_file", {"path": "q8.py", "content": "x"}, "ok")
    assert all(s is None for s in _steers(_run(c, 7)))


def test_different_arguments_never_streak():
    c = ToolCallGuardrailController()
    obs = [c.observe_call("terminal", {"command": f"python bench.py --size {i}"}, f"t={i}") for i in range(20)]
    assert all(o.steer is None for o in obs)
    assert c.halt_decision is None


def test_pollers_are_exempt():
    c = ToolCallGuardrailController()
    obs = _run(c, 20, tool="process_manage", args={"action": "poll", "id": "p1"})
    assert all(o.steer is None for o in obs)
    assert c.halt_decision is None


def test_resets_per_turn():
    c = ToolCallGuardrailController()
    _run(c, 7)
    c.reset_for_turn()
    assert all(s is None for s in _steers(_run(c, 7)))


def test_zero_disables_each_step():
    c = ToolCallGuardrailController(ToolCallGuardrailConfig(identical_args_steer_after=0, identical_args_halt_after=0))
    obs = _run(c, 30)
    assert all(o.steer is None for o in obs)
    assert c.halt_decision is None


def test_config_from_mapping_nested_and_flat():
    nested = ToolCallGuardrailConfig.from_mapping(
        {"warn_after": {"identical_args": 4}, "hard_stop_after": {"identical_args": 0}})
    assert nested.identical_args_steer_after == 4 and nested.identical_args_halt_after == 0
    flat = ToolCallGuardrailConfig.from_mapping({"identical_args_steer_after": 6, "identical_args_halt_after": 9})
    assert flat.identical_args_steer_after == 6 and flat.identical_args_halt_after == 9
    default = ToolCallGuardrailConfig.from_mapping({})
    assert default.identical_args_steer_after == 8 and default.identical_args_halt_after == 16


def test_identical_results_still_use_the_existing_streak_first():
    # Byte-identical results keep the original, earlier steer (no_progress_block_after = 5); this patch only adds
    # coverage for the changing-result shape.
    c = ToolCallGuardrailController()
    obs = _run(c, 5, vary=False)
    assert obs[-1].steer is not None and obs[-1].steer.code == "identical_call_streak_steer"

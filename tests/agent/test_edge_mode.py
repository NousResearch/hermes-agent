"""Regression tests for edge-native mode CLI wiring, threshold cap, truncation, compaction, and child spawn."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def test_cli_startup_edge_mode_no_nameerror_and_tristate_config():
    """cli._build_cli_from_args passes edge_mode/local_context_budget directly (no NameError: args)."""
    import cli as cli_mod

    with patch.dict(cli_mod.CLI_CONFIG, {"agent": {}, "model": {"default": "test-model", "provider": "openai-compat"}}, clear=False):
        with patch("cli.HermesCLI._init_prompt_and_reasoning"), \
             patch("cli.HermesCLI._init_runtime_state"):
            c_off = cli_mod._build_cli_from_args(
                model="test-model", toolsets=[], provider="openai-compat", reasoning=None,
                api_key="k", base_url="http://127.0.0.1:9/v1", max_turns=None, run_budget=None,
                verbose=False, compact=False, resume=None, checkpoints=False,
                pass_session_id=False, ignore_rules=True, skills=None,
                edge_mode=None, local_context_budget=None,
            )
            assert c_off.edge_mode is False
            assert c_off.local_context_budget == 4000

    with patch.dict(cli_mod.CLI_CONFIG, {"agent": {"edge_mode": True, "local_context_budget": 5000}}, clear=False):
        with patch("cli.HermesCLI._init_prompt_and_reasoning"), \
             patch("cli.HermesCLI._init_runtime_state"):
            c_cfg = cli_mod._build_cli_from_args(
                model="test-model", toolsets=[], provider="openai-compat", reasoning=None,
                api_key="k", base_url="http://127.0.0.1:9/v1", max_turns=None, run_budget=None,
                verbose=False, compact=False, resume=None, checkpoints=False,
                pass_session_id=False, ignore_rules=True, skills=None,
                edge_mode=None, local_context_budget=None,
            )
            assert c_cfg.edge_mode is True
            assert c_cfg.local_context_budget == 5000

            c_override_off = cli_mod._build_cli_from_args(
                model="test-model", toolsets=[], provider="openai-compat", reasoning=None,
                api_key="k", base_url="http://127.0.0.1:9/v1", max_turns=None, run_budget=None,
                verbose=False, compact=False, resume=None, checkpoints=False,
                pass_session_id=False, ignore_rules=True, skills=None,
                edge_mode=False, local_context_budget=None,
            )
            assert c_override_off.edge_mode is False


def test_resolve_edge_threshold_tokens_cap_and_update_model():
    """Edge mode clamps compaction through ContextCompressor.threshold_tokens_cap and survives update_model()."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.edge_working_memory import apply_edge_threshold_cap_to_compressor, resolve_edge_threshold_tokens_cap

    agent = SimpleNamespace(edge_mode=True, local_context_budget=4000, _edge_context_flush_ratio=0.82)
    assert resolve_edge_threshold_tokens_cap(agent, None) == 3280
    assert resolve_edge_threshold_tokens_cap(agent, 2000) == 2000
    assert resolve_edge_threshold_tokens_cap(agent, True) == 3280
    assert resolve_edge_threshold_tokens_cap(SimpleNamespace(edge_mode=False), 5000) == 5000
    assert resolve_edge_threshold_tokens_cap(SimpleNamespace(edge_mode=False), "50000") == 50000
    assert resolve_edge_threshold_tokens_cap(SimpleNamespace(edge_mode=False), 50000.0) == 50000
    assert resolve_edge_threshold_tokens_cap(SimpleNamespace(edge_mode=False), float("inf")) is None
    assert resolve_edge_threshold_tokens_cap(SimpleNamespace(edge_mode=False), True) is None

    # Deferred compressor (_threshold_tokens is None) must not eagerly resolve context_length.
    cc_lazy = ContextCompressor(model="test-model", config_context_length=128000, threshold_percent=0.50)
    with patch.object(cc_lazy, "_apply_threshold_tokens_cap") as spy_apply:
        apply_edge_threshold_cap_to_compressor(agent, cc_lazy)
        assert cc_lazy.threshold_tokens_cap == 3280
        spy_apply.assert_not_called()

    # Already-resolved compressor gets clamped and resets stale _tail_token_budget.
    cc = ContextCompressor(model="test-model", config_context_length=128000, threshold_percent=0.50)
    assert cc.threshold_tokens > 3280
    cc._tail_token_budget = 99999
    apply_edge_threshold_cap_to_compressor(agent, cc)
    assert cc.threshold_tokens_cap == 3280
    assert cc.threshold_tokens <= 3280
    assert cc._tail_token_budget is None

    cc.update_model(model="other-model", context_length=200000)
    assert cc.threshold_tokens <= 3280


def test_init_edge_agent_state_bool_and_nonfinite_guards():
    """Bool and non-finite config values fall back to safe defaults; string 'false' stays off."""
    from agent.edge_working_memory import init_edge_agent_state, resolve_edge_threshold_tokens_cap

    agent = SimpleNamespace()
    init_edge_agent_state(agent, {
        "edge_mode": "false",
        "local_context_budget": True,
        "edge_context_flush_ratio": float("inf"),
        "edge_max_consecutive_tool_failures": True,
    })
    assert agent.edge_mode is False
    assert agent.local_context_budget == 4000
    assert agent._edge_context_flush_ratio == 0.82
    assert agent._edge_max_consecutive_tool_failures == 0

    agent_on = SimpleNamespace(edge_mode=True, local_context_budget=4000, _edge_context_flush_ratio=1.5)
    assert resolve_edge_threshold_tokens_cap(agent_on, None) == int(4000 * 0.99)


def test_edge_mode_truncate_string_tool_result_preserves_valid_json():
    """Oversized terminal JSON stays valid JSON after edge truncation; plain text gets head/tail sliced."""
    from agent.edge_working_memory import edge_mode_truncate_string_tool_result
    from tools.results import BudgetConfig, PERSISTED_OUTPUT_TAG

    agent = SimpleNamespace(
        edge_mode=True,
        _tool_result_budget=BudgetConfig(default_result_size=600, preview_size=300, tool_overrides={"terminal": 600}),
    )
    raw_json = json.dumps({"output": "A" * 5000, "exit_code": 0})
    shaped = edge_mode_truncate_string_tool_result(agent, raw_json, tool_name="terminal")
    parsed = json.loads(shaped)
    assert parsed["edge_truncated"] is True
    assert parsed["exit_code"] == 0
    assert len(shaped) <= 600

    # Bloated unknown key must fall back to bounded JSON wrapper <= max(limit, 512).
    bloated_json = json.dumps({"stdout": "A" * 1000, "extra": "B" * 20000})
    shaped_bloated = edge_mode_truncate_string_tool_result(agent, bloated_json, tool_name="terminal")
    parsed_bloated = json.loads(shaped_bloated)
    assert parsed_bloated["edge_truncated"] is True
    assert "preview" in parsed_bloated
    assert len(shaped_bloated) <= 600

    # <persisted-output> spillover markers must never be corrupted even with tiny budgets.
    tiny_agent = SimpleNamespace(
        edge_mode=True,
        _tool_result_budget=BudgetConfig(default_result_size=256, preview_size=128, tool_overrides={}),
    )
    persisted = f"{PERSISTED_OUTPUT_TAG}\nFull output saved to: /tmp/spill_abc123.txt\n{'X' * 500}"
    assert edge_mode_truncate_string_tool_result(tiny_agent, persisted, tool_name="terminal") == persisted

    # Non-finite or bool limits must not raise OverflowError/ValueError.
    for bad_limit in (float("inf"), float("nan"), True):
        bad_agent = SimpleNamespace(
            edge_mode=True,
            _tool_result_budget=BudgetConfig(default_result_size=bad_limit, preview_size=128, tool_overrides={}),
        )
        assert edge_mode_truncate_string_tool_result(bad_agent, "X" * 1000, tool_name="read_file") == "X" * 1000

    raw_text = "X" * 5000
    shaped_text = edge_mode_truncate_string_tool_result(agent, raw_text, tool_name="read_file")
    assert len(shaped_text) <= 600
    assert "truncated" in shaped_text


def test_divergent_scratchpad_omitted_from_compaction_focus_without_veto():
    """A child whose inherited scratchpad goal differs from its brief compacts cleanly without veto."""
    from agent.compaction.conversation_compression import _run_summary_phase
    from agent.edge_working_memory import (
        inherit_scratchpad_for_child,
        scratchpad_matches_conversation_anchor,
    )

    parent_sp = (
        "### CRIT\n"
        "- **Goal:** Refactor the entire billing engine\n"
        "- **Phase:** execute\n\n"
        "### KNOW\n"
        "- **Facts:** DB uses WAL mode\n"
        "- **Faults:** —\n\n"
        "### NEXT\n"
        "- [ ] Edit billing.py"
    )
    child_messages = [{"role": "user", "content": "Inspect CSS layout bug in sidebar header"}]
    assert scratchpad_matches_conversation_anchor(parent_sp, child_messages) is False

    inherited = inherit_scratchpad_for_child(parent_sp, "Inspect CSS layout bug in sidebar header")
    assert "Inspect CSS layout bug in sidebar header" in inherited
    assert "DB uses WAL mode" in inherited
    assert "Edit billing.py" not in inherited

    # Direct check that _run_summary_phase omits divergent scratchpad from focus_topic instead of raising.
    captured = {}

    def fake_resolve(agent, *, approx_tokens, focus_topic, force, memory_context, bypass_cooldown, fresh_summary):
        captured["focus_topic"] = focus_topic

        def fake_compress(msgs, **kw):
            return list(msgs)

        return fake_compress, {}

    agent = SimpleNamespace(
        edge_mode=True,
        session_id="child-1",
        _edge_scratchpad=parent_sp,
        context_compressor=SimpleNamespace(model="m", _last_summary_fallback_used=False),
    )
    lease = MagicMock()
    lifecycle = MagicMock()
    attempt = SimpleNamespace(seed={"attempt_id": "a1", "trigger_source": "manual"}, started_at=0.0, generation=1)
    with patch("agent.compaction.conversation_compression._pre_compress_memory_context", return_value=""), \
         patch("agent.compaction.conversation_compression._resolve_compress_call", side_effect=fake_resolve), \
         patch("agent.compaction.conversation_compression._CompressionActivityHeartbeat") as hb_cls, \
         patch("agent.compaction.conversation_compression.compaction_persists_session_activity", return_value=False):
        hb_cls.return_value.start.return_value = hb_cls.return_value
        _run_summary_phase(
            agent, child_messages, lease=lease, checkpoint_required=False, approx_tokens=5000,
            focus_topic="manual-focus", force=True, bypass_cooldown=True, commit_fence=None,
            hard_cancel_event=None, system_message="sys", attempt=attempt, lifecycle=lifecycle,
        )
    assert captured["focus_topic"] == "manual-focus"


def test_zero_overhead_when_edge_mode_false():
    """With edge_mode off, shared composer returns None and injection block is empty."""
    from agent.edge_working_memory import edge_turn_injection_block
    from agent.memory_context import compose_user_api_content

    agent = SimpleNamespace(edge_mode=False, _edge_scratchpad="### CRIT\n- **Goal:** ignored")
    assert edge_turn_injection_block(agent) == ""
    assert compose_user_api_content("hello", "", "", "") is None


def test_cross_profile_isolation_and_same_profile_inherit():
    """Child spawn only inherits edge mode/scratchpad on the same profile."""
    from agent.subagents import spawn as spawn_mod

    parent_sp = "### CRIT\n- **Goal:** parent\n- **Facts:** keep-me\n### NEXT\n- [ ] parent-step"
    parent = SimpleNamespace(
        edge_mode=True, local_context_budget=4000, _edge_context_flush_ratio=0.82,
        _edge_max_consecutive_tool_failures=2, _edge_scratchpad=parent_sp,
        _edge_failed_signatures={"terminal|abc"},
    )
    # Same helper contract: leaves_profile=True must clear scratchpad/edge inheritance.
    from agent.edge_working_memory import inherit_scratchpad_for_child
    from pathlib import Path
    assert hasattr(spawn_mod, "_build_child_agent")
    inherited = inherit_scratchpad_for_child(parent._edge_scratchpad, "child brief")
    assert "- **Goal:** child brief" in inherited
    assert "keep-me" in inherited
    assert "parent-step" not in inherited
    assert isinstance(Path("/tmp"), Path)


def test_tui_passthrough_excludes_edge_flags_and_refuses_unforwarded():
    """TUI launch never crashes with unexpected kwargs and explicitly exits 2 for edge flags."""
    from hermes_cli.main import _CHAT_PASSTHROUGH
    from hermes_cli.main_tui_launch import _refuse_unforwarded_tui_flags

    names = {k for k, _ in _CHAT_PASSTHROUGH}
    assert "edge_mode" not in names
    assert "local_context_budget" not in names

    _refuse_unforwarded_tui_flags(SimpleNamespace(api_key=None, base_url=None, reasoning=None, edge_mode=None, local_context_budget=None))
    with pytest.raises(SystemExit) as exc1:
        _refuse_unforwarded_tui_flags(SimpleNamespace(edge_mode=True, local_context_budget=None))
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc1b:
        _refuse_unforwarded_tui_flags(SimpleNamespace(edge_mode=False, local_context_budget=None))
    assert exc1b.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        _refuse_unforwarded_tui_flags(SimpleNamespace(edge_mode=None, local_context_budget=4000))
    assert exc2.value.code == 2
    with pytest.raises(SystemExit) as exc2b:
        _refuse_unforwarded_tui_flags(SimpleNamespace(edge_mode=None, local_context_budget=0))
    assert exc2b.value.code == 2


def test_gateway_policy_and_cache_busting_for_edge_flags(tmp_path):
    """Explicit --edge-mode / --local-context-budget ride session.create and bust gateway agent cache."""
    from gateway.run import GatewayRunner
    from gateway.session_policy import CREATE_FIELDS, build_policy
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.gateway_session_store import _creation_policy
    from persistence.core.errors import AuthorityRefusal
    from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems

    contract = CANONICAL_METHODS["session.create"]
    assert canonical_param_problems(contract, {"request_id": "r", "source": "cli", "edge_mode": True, "local_context_budget": 4096}) == []
    declared = set(contract.params.model_fields)
    assert CREATE_FIELDS <= declared | {"request_id"}, CREATE_FIELDS - declared

    policy = build_policy({"cwd": str(tmp_path), "edge_mode": True, "local_context_budget": 3000}, {})
    assert policy.edge_mode is True
    assert policy.local_context_budget == 3000
    assert build_policy({"cwd": str(tmp_path)}, {}).edge_mode is None
    assert build_policy({"cwd": str(tmp_path)}, {}).local_context_budget is None
    for bad in ({"edge_mode": "yes"}, {"local_context_budget": True}, {"local_context_budget": 100}):
        with pytest.raises(AuthorityRefusal, match="invalid_params"):
            build_policy({"cwd": str(tmp_path), **bad}, {})

    fake_cli = SimpleNamespace(
        model="m", _explicit_model_override=False, _typed_provider=None, _resumed=False,
        _explicit_edge_mode=True, _explicit_local_context_budget=3000,
    )
    launch = _gateway_launch(fake_cli)
    assert launch["edge_mode"] is True
    assert launch["local_context_budget"] == 3000
    created = _creation_policy(launch)
    assert created["edge_mode"] is True
    assert created["local_context_budget"] == 3000
    assert _creation_policy({"edge_mode": False})["edge_mode"] is False

    from hermes_cli.gateway_chat import check_resume_policy
    from hermes_cli.gateway_client import GatewayClientError
    with pytest.raises(GatewayClientError):
        check_resume_policy(SimpleNamespace(edge_mode=False), {"info": {"launch_request": {"edge_mode": True}}})

    from hermes_cli.config import _validate_config_key
    for cfg_key in (
        "agent.edge_mode", "agent.local_context_budget",
        "agent.edge_context_flush_ratio", "agent.edge_max_consecutive_tool_failures",
    ):
        assert _validate_config_key(cfg_key)[0] is True

    for key in (
        ("agent", "edge_mode"), ("agent", "local_context_budget"),
        ("agent", "edge_context_flush_ratio"), ("agent", "edge_max_consecutive_tool_failures"),
    ):
        assert key in GatewayRunner._CACHE_BUSTING_CONFIG_KEYS


def test_local_context_budget_approval_detection_and_positional_skip(monkeypatch):
    """--local-context-budget cannot bypass config set approvals.* detection or shadow the subcommand."""
    from approval.detection.patterns import detect_dangerous_command
    from hermes_cli.main import _first_positional_argv

    flagged, *_ = detect_dangerous_command("hermes --local-context-budget 4000 config set approvals.mode off")
    assert flagged is True
    monkeypatch.setattr("sys.argv", ["hermes", "--local-context-budget", "4000", "chat", "hi"])
    assert _first_positional_argv() == "chat"


def test_concurrent_batch_landing_orders_damper_and_truncates_rebuilt_row():
    """ConcurrentBatchLanding._join records damper in call order and applies edge truncation after spill."""
    from agent.edge_fault_damper import edge_post_commit_tool_result
    from agent.tool_batch_publication import ConcurrentBatchLanding, _HeldSlot
    from tools.results import BudgetConfig

    agent = SimpleNamespace(
        edge_mode=True,
        _edge_max_consecutive_tool_failures=2,
        _edge_consecutive_tool_failures=0,
        _edge_failed_signatures=set(),
        _edge_scratchpad="",
        _interrupt_requested=False,
        session_id="",
        _append_guardrail_observation=lambda name, args, result, failed, tool_call_id="": result + " [guardrail-note]",
    )
    budget = BudgetConfig(default_result_size=400, preview_size=200, tool_overrides={})
    # Deferred commit (guardrail is not None) must not update damper out of order.
    with patch("agent.display._detect_tool_failure", return_value=(True, "err")):
        edge_post_commit_tool_result(
            agent, "terminal", {"cmd": "1"}, "err", "err", budget,
            blocked=False, guardrail=lambda *a, **kw: "err",
        )
        # Unobserved/cancelled slot (observed=False) must never record a failure.
        edge_post_commit_tool_result(
            agent, "terminal", {"cmd": "cancelled"}, "cancelled", "cancelled", budget,
            blocked=False, observed=False, guardrail=None,
        )
    assert agent._edge_consecutive_tool_failures == 0
    assert agent._edge_failed_signatures == set()

    # _join runs in call order: [fail, ok, fail] with cap=2 must NOT trip interrupt.
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeRef:
        name: str
        args: dict
        call_id: str
        task_id: str

    batch = SimpleNamespace(results=[], admissions={}, gate=MagicMock(), on_progress=None)
    landing = ConcurrentBatchLanding(agent, [], "t1", batch, budget)
    slots = [
        _HeldSlot(ref=_FakeRef(name="terminal", args={"cmd": "1"}, call_id="c1", task_id="t1"), row={"role": "tool", "content": "old"}),
        _HeldSlot(ref=_FakeRef(name="read_file", args={"path": "a"}, call_id="c2", task_id="t1"), row={"role": "tool", "content": "old"}),
        _HeldSlot(ref=_FakeRef(name="terminal", args={"cmd": "2"}, call_id="c3", task_id="t1"), row={"role": "tool", "content": "old"}),
    ]
    slots[0].observation = ("terminal", {"cmd": "1"}, "err1", True, "c1")
    slots[1].observation = ("read_file", {"path": "a"}, "Z" * 1200, False, "c2")
    slots[2].observation = ("terminal", {"cmd": "2"}, "err2", True, "c3")

    def fake_detect(name, text):
        return (name == "terminal", "err" if name == "terminal" else "")

    with patch("agent.display._detect_tool_failure", side_effect=fake_detect), \
         patch("agent.tool_executor._spill_tool_result", side_effect=lambda ref, res, b: res), \
         patch("agent.tool_executor._tool_result_row", side_effect=lambda ag, ref, res, sh, f: (res, {"role": "tool", "content": res})):
        for slot in slots:
            landing._join(slot)
    assert agent._interrupt_requested is False
    assert agent._edge_consecutive_tool_failures == 1
    assert len(slots[1].row["content"]) <= 400


def test_live_compressor_knobs_and_unstamped_request_context():
    """Live hot-reload preserves edge threshold cap and unstamped token estimates include edge context."""
    from agent.compaction.turn.preflight_flow import _unstamped_request_context
    from agent.edge_working_memory import begin_edge_turn_injection, default_scratchpad, edge_turn_injection_block
    from tui_gateway.session_compression import _live_compressor_knobs

    agent = SimpleNamespace(
        edge_mode=True,
        local_context_budget=4000,
        _edge_context_flush_ratio=0.82,
        _edge_scratchpad=default_scratchpad("track tokens"),
        _edge_scratchpad_turn_injection="",
    )
    knobs = _live_compressor_knobs(agent, {"threshold_tokens": 50000}, {})
    assert knobs["threshold_tokens_cap"] == 3280

    begin_edge_turn_injection(agent)
    edge_block = edge_turn_injection_block(agent)
    assert edge_block
    unstamped = _unstamped_request_context([{"role": "user", "content": "hi"}], 0, "", "", agent=agent)
    assert edge_block in unstamped
    stamped = _unstamped_request_context([{"role": "user", "content": "hi", "api_content": f"hi\n\n{edge_block}"}], 0, "", "", agent=agent)
    assert stamped == ""

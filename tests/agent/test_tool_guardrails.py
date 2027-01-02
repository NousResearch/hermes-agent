"""Pure tool-call guardrail primitive tests."""

import json

import pytest

from agent.tool_guardrails import (
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
    ToolCallSignature,
    canonical_tool_args,
    classify_tool_failure,
)


def test_tool_call_signature_hashes_canonical_nested_unicode_args_without_exposing_raw_args():
    args_a = {
        "z": [{"β": "☤", "a": 1}],
        "a": {"y": 2, "x": "secret-token-value"},
    }
    args_b = {
        "a": {"x": "secret-token-value", "y": 2},
        "z": [{"a": 1, "β": "☤"}],
    }

    assert canonical_tool_args(args_a) == canonical_tool_args(args_b)
    sig_a = ToolCallSignature.from_call("web_search", args_a)
    sig_b = ToolCallSignature.from_call("web_search", args_b)

    assert sig_a == sig_b
    assert len(sig_a.args_hash) == 64
    metadata = sig_a.to_metadata()
    assert metadata == {"tool_name": "web_search", "args_hash": sig_a.args_hash}
    assert "secret-token-value" not in json.dumps(metadata)
    assert "☤" not in json.dumps(metadata)




def test_config_parses_nested_warn_and_hard_stop_thresholds():
    cfg = ToolCallGuardrailConfig.from_mapping(
        {
            "warnings_enabled": False,
            "hard_stop_enabled": True,
            "warn_after": {
                "exact_failure": 3,
                "same_tool_failure": 4,
                "idempotent_no_progress": 5,
            },
            "hard_stop_after": {
                "exact_failure": 6,
                "same_tool_failure": 7,
                "idempotent_no_progress": 8,
            },
        }
    )

    assert cfg.warnings_enabled is False
    assert cfg.hard_stop_enabled is True
    assert cfg.exact_failure_warn_after == 3
    assert cfg.same_tool_failure_warn_after == 4
    assert cfg.no_progress_warn_after == 5
    assert cfg.exact_failure_block_after == 6
    assert cfg.same_tool_failure_halt_after == 7
    assert cfg.no_progress_block_after == 8


def test_gateway_platform_defaults_to_hard_stop_without_changing_interactive_defaults():
    interactive_configs = [
        ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        for platform in ("cli", "tui", "desktop", "acp")
    ]
    telegram_cfg = ToolCallGuardrailConfig.from_mapping({}, platform="telegram")
    cron_cfg = ToolCallGuardrailConfig.from_mapping({}, platform="cron")

    assert all(cfg.hard_stop_enabled is False for cfg in interactive_configs)
    assert telegram_cfg.hard_stop_enabled is True
    assert cron_cfg.hard_stop_enabled is True


def test_non_interactive_hard_stop_can_be_disabled_explicitly():
    cfg = ToolCallGuardrailConfig.from_mapping(
        {"non_interactive_hard_stop_enabled": False},
        platform="telegram",
    )

    assert cfg.hard_stop_enabled is False
    assert cfg.non_interactive_hard_stop_enabled is False


def test_default_repeated_identical_failed_call_warns_then_steers_without_halting():
    controller = ToolCallGuardrailController()
    args = {"query": "same"}

    decisions = []
    for _ in range(5):
        assert controller.before_call("web_search", args).action == "allow"
        decisions.append(
            controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
        )

    assert decisions[0].action == "allow"
    assert [d.action for d in decisions[1:]] == ["warn", "warn", "warn", "warn"]
    assert {d.code for d in decisions[1:]} == {"repeated_exact_failure_warning"}
    # #96247: the 6th identical attempt is not run, it is steered; nothing stops the turn.
    steer = controller.before_call("web_search", args)
    assert (steer.action, steer.code, steer.count) == ("steer", "repeated_exact_failure_steer", 6)
    assert not steer.allows_execution and not steer.should_halt
    assert controller.halt_decision is None


def test_hard_stop_enabled_blocks_repeated_exact_failure_before_next_execution():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            hard_stop_enabled=True,
            exact_failure_warn_after=2,
            exact_failure_block_after=2,
            same_tool_failure_halt_after=99,
        )
    )
    args = {"query": "same"}

    assert controller.before_call("web_search", args).action == "allow"
    first = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert first.action == "allow"

    assert controller.before_call("web_search", args).action == "allow"
    second = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert second.action == "warn"
    assert second.code == "repeated_exact_failure_warning"

    blocked = controller.before_call("web_search", args)
    assert blocked.action == "steer"
    assert blocked.code == "repeated_exact_failure_steer"
    assert blocked.count == 3














def test_skill_read_tools_are_idempotent_and_block_repeated_identical_success_output():
    cases = [
        (
            "skill_view",
            {"name": "gui-agent-ml-operations"},
            '{"success":true,"name":"gui-agent-ml-operations","content":"same"}',
        ),
        (
            "skills_list",
            {"category": "mlops"},
            '{"success":true,"skills":[{"name":"gui-agent-ml-operations"}]}',
        ),
    ]

    for tool_name, args, result in cases:
        controller = ToolCallGuardrailController(
            ToolCallGuardrailConfig(
                hard_stop_enabled=True,
                no_progress_warn_after=2,
                no_progress_block_after=2,
            )
        )

        assert controller.before_call(tool_name, args).action == "allow"
        assert controller.after_call(tool_name, args, result, failed=False).action == "allow"
        assert controller.before_call(tool_name, args).action == "allow"
        warn = controller.after_call(tool_name, args, result, failed=False)
        assert warn.action == "warn"
        assert warn.code == "idempotent_no_progress_warning"

        blocked = controller.before_call(tool_name, args)
        assert blocked.action == "steer"
        assert blocked.code == "idempotent_no_progress_steer"


def test_mutating_or_unknown_tools_are_not_blocked_for_repeated_identical_success_output_by_default():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(no_progress_warn_after=2, no_progress_block_after=2)
    )

    for _ in range(3):
        assert controller.before_call("write_file", {"path": "/tmp/x", "content": "x"}).action == "allow"
        assert controller.after_call("write_file", {"path": "/tmp/x", "content": "x"}, "ok", failed=False).action == "allow"
        assert controller.before_call("custom_tool", {"x": 1}).action == "allow"
        assert controller.after_call("custom_tool", {"x": 1}, "ok", failed=False).action == "allow"


def test_identical_call_streak_steers_any_tool_without_halting():
    # #89069 / #100849 bundle: a model replaying the same SUCCESSFUL
    # terminal/skill_view call with a byte-identical result is not covered by
    # the idempotent_tools no-progress check. The consecutive-identical
    # streak (observe_call) is tool-agnostic; #96247: it steers, never halts.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(no_progress_block_after=5))
    args = {"command": "hermes config get memory.provider"}
    for i in range(1, 5):
        controller.after_call("terminal", args, "local\n", failed=False)
        assert controller.observe_call("terminal", args, "local\n", failed=False).steer is None, f"steered early at {i}"

    controller.after_call("terminal", args, "local\n", failed=False)
    observation = controller.observe_call("terminal", args, "local\n", failed=False)
    steer = observation.steer
    assert steer is not None and not steer.should_halt and controller.halt_decision is None
    assert steer.code == "identical_call_streak_steer"
    assert steer.tool_name == "terminal" and steer.count == 5
    assert "5 times in a row" in observation.notice


def test_a_landed_edit_lets_a_read_refused_as_unchanged_run_again():
    """A read refused as unchanged must run again once a mutation lands: the edit may change
    exactly what it reads (search -> patch -> same search)."""
    controller = ToolCallGuardrailController()
    args, result = {"pattern": "TODO", "path": "src"}, '{"matches": ["src/a.py:1"]}'
    for _ in range(5):
        controller.before_call("search_files", args)
        controller.after_call("search_files", args, result, failed=False)
    assert controller.before_call("search_files", args).action == "steer"
    controller.after_call("patch", {"path": "src/a.py"}, '{"success": true, "diff": "..."}', failed=False)
    assert controller.before_call("search_files", args).allows_execution


def test_identical_call_streak_spares_pollers_and_changed_results():
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(no_progress_block_after=2))
    for _ in range(6):  # an unchanged poll is legitimate progress
        poll = controller.observe_call("process_manage", {"action": "poll", "session_id": "p1"}, "running", failed=False)
        assert poll.steer is None and poll.notice is None
    for i in range(6):  # a changed result resets the streak
        changed = controller.observe_call("terminal", {"command": "date"}, f"t{i}", failed=False)
        assert changed.steer is None and changed.notice is None


@pytest.mark.parametrize("tool_name, args", [
    ("terminal", {"command": "check progress"}),
    ("browser_exec", {"code": "page.scroll(); print(page.text())"}),
    ("computer_use", {"action": "scroll", "direction": "down"}),
    ("job_poll", {"id": "j1"}),
    ("delegate_task", {"action": "list"}),
    ("cronjob", {"action": "status", "job_id": "c1"}),
    ("read_file", {"path": "growing.log"}),
    ("read_terminal", {}),
    ("read_window_below", {}),
    ("kanban_show", {"task_id": "t1"}),
    ("tool_search", {"query": "status"}),
])
def test_successful_replay_streak_spares_observation_and_resets_on_any_break(tool_name, args):
    """#137170: changing-output observation never counts; for a state-changing call a failure, a
    different call or a new turn restarts the streak, so only an unbroken replay is blocked."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    for i in range(8):
        assert controller.before_call(tool_name, args).allows_execution
        result = json.dumps({"output": f"progress {i}"})
        controller.after_call(tool_name, args, result, failed=False)
        assert controller.observe_call(tool_name, args, result).kind != "identical_success_streak"
    assert controller.halt_decision is None

    comment = {"task_id": "t1", "body": "approved"}

    def replay(n: int) -> None:
        for i in range(n):
            assert controller.before_call("kanban_comment", comment).allows_execution
            controller.after_call("kanban_comment", comment, json.dumps({"ok": True, "comment_id": i}), failed=False)

    for interruption in ("failure", "other_call", "turn"):
        replay(4)
        if interruption == "turn":
            controller.reset_for_turn()
        else:
            other = comment if interruption == "failure" else {"task_id": "t1", "body": "different"}
            controller.before_call("kanban_comment", other)
            controller.after_call("kanban_comment", other, '{"error": "x"}', failed=interruption == "failure")
    replay(5)
    blocked = controller.before_call("kanban_comment", comment)
    assert (blocked.action, blocked.code, blocked.count) == ("steer", "repeated_successful_call_steer", 6)


def test_tool_search_reissued_between_other_searches_is_bounded():
    """#96247: one bridge query re-issued with an unchanged answer between other searches escapes
    the consecutive streak and the cycle detector; the no-progress detector warns and then blocks."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    stuck = {"query": "recon outcome variance report"}
    same_hits = json.dumps({"matches": ["mcp__a__recon_outstanding"], "total_available": 17})
    decisions = []
    for i in range(5):
        assert controller.before_call("tool_search", stuck).allows_execution
        decisions.append(controller.after_call("tool_search", stuck, same_hits, failed=False))
        other = {"query": f"recon ledger {i}"}
        controller.before_call("tool_search", other)
        controller.after_call("tool_search", other, json.dumps({"matches": [f"m{i}"]}), failed=False)
    assert decisions[1].code == "idempotent_no_progress_warning"
    blocked = controller.before_call("tool_search", stuck)
    assert (blocked.action, blocked.code) == ("steer", "idempotent_no_progress_steer")






# ── Per-turn runaway-loop caps (Claude Code v2.1.212, Week 29) ──────────────

from agent.tool_guardrails import LoopCapConfig






def test_loop_cap_zero_disables_and_junk_falls_back():
    # 0 is a legitimate "unlimited" value; negatives / junk fall back to default.
    assert LoopCapConfig.from_mapping({"max_web_searches": 0}).max_web_searches == 0
    assert LoopCapConfig.from_mapping({"max_web_searches": -5}).max_web_searches == LoopCapConfig().max_web_searches
    assert LoopCapConfig.from_mapping({"max_subagents": "nope"}).max_subagents == LoopCapConfig().max_subagents


def test_web_search_cap_blocks_after_limit_regardless_of_hard_stop():
    # Loop caps fire even with hard_stop_enabled=False (the per-turn loop
    # detector's flag). Each distinct query avoids the loop detector so we know
    # the block came from the loop cap, not exact-failure repetition.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            hard_stop_enabled=False,
            loop_caps=LoopCapConfig(max_web_searches=3),
        )
    )
    for i in range(3):
        assert controller.before_call("web_search", {"query": f"q{i}"}).action == "allow"
    decision = controller.before_call("web_search", {"query": "q4"})
    assert decision.action == "block"
    assert decision.code == "loop_web_search_cap"
    assert decision.should_halt is True












# ── Legitimate flows must survive hard stops (Teknium, Sep 2026) ────────────
# Hard stops default ON for unattended platforms. These pin the flows that
# must NEVER be cut off there: edit -> re-run loops, diagnostic sweeps of
# distinct red commands, and browser retry-after-action — while the pure
# replay (same call, nothing changed between attempts) is still stopped.

_HARD = lambda: ToolCallGuardrailController(
    ToolCallGuardrailConfig(hard_stop_enabled=True)
)
_PYTEST = {"command": "pytest tests/test_x.py -q"}
_RED = '{"output": "1 failed", "exit_code": 1}'


def _run_red(c, args=_PYTEST):
    assert c.before_call("terminal", args).allows_execution
    return c.after_call("terminal", args, _RED, failed=True)


def test_fix_retest_loop_is_never_hard_stopped():
    c = _HARD()
    for i in range(12):
        d = _run_red(c)
        assert not d.should_halt, f"halted on red run {i + 1}"
        # the model edits between runs — a landed mutation is progress
        c.after_call("patch", {"path": "x.py", "old_string": "a", "new_string": f"b{i}"},
                     '{"success": true, "diff": "..."}', failed=False)
    assert c.halt_decision is None
    assert c.before_call("terminal", _PYTEST).allows_execution


def test_intervening_mutation_resets_the_replay_streak_only_once():
    # 4 reds, one edit, then 4 reds with NO edit: the second run of 4 is a
    # fresh streak, and the 5th unchanged retry after it is blocked.
    c = _HARD()
    for _ in range(4):
        _run_red(c)
    c.after_call("write_file", {"path": "x.py", "content": "y"}, '{"bytes_written": 1}', failed=False)
    for _ in range(5):
        assert c.before_call("terminal", _PYTEST).allows_execution
        c.after_call("terminal", _PYTEST, _RED, failed=True)
    assert c.before_call("terminal", _PYTEST).action == "steer"


def test_distinct_failing_terminal_commands_warn_but_never_halt():
    # A diagnostic sweep: grep with no matches, missing binaries, red builds.
    c = _HARD()
    for i in range(12):
        args = {"command": f"grep -q needle{i} haystack.txt"}
        d = c.after_call("terminal", args, _RED, failed=True)
        assert not d.should_halt, f"same_tool halt on distinct command #{i + 1}"
    assert c.halt_decision is None
    # ...while a non-tolerant tool failing 8 distinct ways still halts.
    c2 = _HARD()
    last = None
    for i in range(8):
        last = c2.after_call("send_message", {"to": f"u{i}"}, '{"error": "no route"}', failed=True)
    assert last.should_halt and last.code == "same_tool_failure_halt"


def test_browser_retry_after_action_is_not_a_replay():
    c = _HARD()
    nav = {"url": "https://example.test/app"}
    for _ in range(8):
        assert c.before_call("browser_navigate", nav).allows_execution
        c.after_call("browser_navigate", nav, '{"error": "timeout"}', failed=True)
        c.after_call("browser_click", {"selector": "#retry"}, '{"ok": true}', failed=False)
    assert c.halt_decision is None


def test_supervised_task_platforms_keep_warning_only_default():
    for platform in ("subagent", "api_server", "cli"):
        cfg = ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        assert cfg.hard_stop_enabled is False, platform
    for platform in ("telegram", "discord", "cron", "kanban"):
        cfg = ToolCallGuardrailConfig.from_mapping({}, platform=platform)
        assert cfg.hard_stop_enabled is True, platform


def test_harness_refusals_are_not_tool_failures_on_either_classifier(tmp_path):
    """Every loop refusal the file tools emit (read dedup block, consecutive-read block,
    repeated-search block) carries `"error"` for the model's benefit -- exactly what the
    substring tests key on. Neither `classify_tool_failure` nor the executor's live seam
    `_detect_tool_failure` may count them, or the cheap refusal feeds the streak that
    fires `repeated_exact_failure_block` over calls that never failed."""
    from agent.display import _detect_tool_failure
    from tools.builtin.files.tool import _dedup_stub_or_block, read_file_tool, search_tool

    target = tmp_path / "responses.ts"
    target.write_text("export const x = 1;\n" * 30, encoding="utf-8")

    task = {"dedup_hits": {}}
    for _ in range(3):
        dedup_block = _dedup_stub_or_block(task, (str(target), 1, 999), str(target))
    consecutive_block = [read_file_tool(str(target), offset=1, limit=5, task_id="t-read") for _ in range(4)][-1]
    search_block = [search_tool("const x", path=str(tmp_path), task_id="t-search") for _ in range(4)][-1]

    for refusal in (dedup_block, consecutive_block, search_block):
        assert json.loads(refusal)["error"].startswith("BLOCKED"), refusal
        assert classify_tool_failure("read_file", refusal) == (False, ""), refusal
        assert _detect_tool_failure("read_file", refusal) == (False, ""), refusal


def test_a_real_tool_error_is_still_a_failure():
    """The exemption is keyed on the marker, not on the word: a body that
    genuinely failed still counts, or the streak that stops a real loop is gone."""
    from agent.display import _detect_tool_failure

    real = '{"error": "ENOENT: no such file"}'
    assert classify_tool_failure("read_file", real)[0] is True
    assert _detect_tool_failure("read_file", real)[0] is True
    # The marker is only honoured as the literal boolean, never as truthy prose.
    assert classify_tool_failure("read_file", '{"error": "x", "guardrail_refusal": "yes"}')[0] is True


def test_identical_streak_ignores_volatile_execution_metadata():
    # execute_code results carry per-call metadata (execution_count, duration_seconds) that
    # changes on every run. Hashing it made each empty replay look "new", so a model re-ran
    # the same empty probe 147 times without the identical-call halt ever firing.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=5)
    )
    args = {"code": "import subprocess\nprint(subprocess.run(['true']).returncode) if False else None"}

    def result(n):
        return json.dumps({
            "status": "success", "output": "", "exit_code": 0, "tool_calls_made": 0,
            "duration_seconds": 1.0 + n / 100,
            "kernel": {"mode": "session", "reused": True, "execution_count": 100 + n, "state_reset": False},
            "stdout_truncated": False, "stdout_bytes_captured": 0,
        })

    for i in range(4):
        assert controller.observe_call("execute_code", args, result(i), failed=False).steer is None, f"steered early at {i}"
    steer = controller.observe_call("execute_code", args, result(4), failed=False).steer
    assert steer is not None, "volatile metadata defeated the identical-call streak"
    assert steer.code == "identical_call_streak_steer"


def test_identical_streak_still_resets_when_real_output_changes():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"code": "print(1)"}
    for i in range(6):
        out = json.dumps({"status": "success", "output": f"line {i}", "duration_seconds": 1.0,
                          "kernel": {"execution_count": i}})
        steer = controller.observe_call("execute_code", args, out, failed=False).steer
        assert steer is None, "different real output must not count as a replay"


def test_other_tools_keep_duration_and_execution_count_as_real_output():
    # Only execute_code's known metadata locations are volatile. For any other tool these keys
    # can be the actual answer (e.g. a job-status tool reporting how long a job ran), so results
    # that differ only there are different results and must not form an identical streak.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"job": "build-42"}
    for i in range(6):
        out = json.dumps({"status": "done", "duration_seconds": 10 + i,
                          "stats": {"execution_count": 100 + i}})
        steer = controller.observe_call("mcp_ci_job_status", args, out, failed=False).steer
        assert steer is None, "a real change in duration_seconds/execution_count was treated as a replay"


def test_execute_code_replay_streak_notice_fires_on_warn_only_desktop_config():
    # #124072: on an interactive surface hard stops are off, so the appended notice is
    # the only signal the model gets. 186 no-op print("...") cells whose results differed
    # only in kernel.execution_count / duration_seconds produced zero notices.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    args = {"code": 'print("...")'}

    def result(n):
        return json.dumps({
            "status": "success", "output": "...\n", "exit_code": 0, "tool_calls_made": 0,
            "duration_seconds": 0.001 * n,
            "kernel": {"mode": "session", "reused": True, "execution_count": n, "state_reset": False},
            "stdout_truncated": False, "stdout_bytes_captured": 4, "stdout_bytes_total": 4,
            "stdout_bytes_omitted": 0,
        })

    notices = [
        controller.observe_call("execute_code", args, result(i), tool_call_id=f"c{i}").notice
        for i in range(1, 7)
    ]
    assert notices[:2] == [None, None]
    assert all(n is not None and "consecutive identical call to execute_code" in n for n in notices[2:]), notices
    assert controller.halt_decision is None, "warn-only surfaces must not halt"


@pytest.mark.parametrize("prior_ordinary_failures", [0, 2])
@pytest.mark.parametrize("result,throttled", [
    (json.dumps({"error": "Slack API error: ratelimited. Retry after 1 seconds."}), True),
    (json.dumps({"ok": False, "error": "busy", "retry_after": 30}), True),
    (json.dumps({"error": "channel_not_found"}), False),  # control: a real replay still warns
])
def test_rate_limited_retry_is_not_a_replay_but_stays_bounded(result, throttled, prior_ordinary_failures):
    """Retrying a throttled read after its cooldown must not draw the "stop retrying unchanged"
    warning (even after earlier ordinary failures with the same args), yet an endpoint that never
    recovers still halts unattended runs on the per-tool cap."""
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="webhook"))
    tool, args = "mcp_slack_history", {"channel": "C123"}
    for _ in range(prior_ordinary_failures):
        controller.after_call(tool, args, json.dumps({"error": "upstream timeout"}))
    controller.after_call(tool, args, result)
    retry = controller.after_call(tool, args, result)
    assert (retry.code == "repeated_exact_failure_warning") is not throttled, retry
    for _ in range(10):
        if not controller.before_call(tool, args).allows_execution:
            break
        if controller.after_call(tool, args, result).action == "halt":
            break
    else:
        raise AssertionError("a permanently failing endpoint must still halt or block")



@pytest.mark.parametrize("pad", [0, 60, 75, 80, 90])
def test_repeated_result_note_hides_secrets_in_the_arguments(monkeypatch, pad):
    """#168092: the note repeats the call's arguments, so a secret in them is hidden, also at the length limit."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    token = "ghp_" + "Qz7" * 12
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig())
    args = {"command": f"echo {'x' * pad} {token}"}
    large_output = json.dumps({"output": "ok " * 300, "exit_code": 0})

    controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_1")
    note = controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_2").stub

    assert note is not None and f'Args: {{"command":"echo {"x" * pad}' in note
    assert token[:9] not in note


@pytest.mark.parametrize("before", ["\n", "\t", "\x1b[32m", "\\"])
@pytest.mark.parametrize("wrap", [lambda text: text, lambda text: [{"text": text}], lambda text: {text: 1}])
def test_repeated_result_note_hides_a_secret_behind_an_escaped_character(monkeypatch, before, wrap):
    """JSON writes a line break as a backslash and a letter; the token behind it is still a token."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    token = "ghp_" + "Qz7" * 12
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig())
    args = {"command": wrap(f"echo {before}{token}"), "zlong": "z" * 5000}
    large_output = json.dumps({"output": "ok " * 300, "exit_code": 0})

    controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_1")
    note = controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_2").stub

    assert note is not None and "echo" in note and "zzz…]" in note
    assert token[:9] not in note


def test_repeated_result_note_hides_a_value_its_name_makes_secret_and_marks_a_cut_string(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig())
    args = {"command": f"echo {'ghp_' + 'Qz7' * 12} " + "z" * 5000, "password": "correct-horse-battery"}
    large_output = json.dumps({"output": "ok " * 300, "exit_code": 0})
    for call_args in (args, {"password": args["password"]}):
        controller.observe_call("terminal", call_args, large_output, failed=False, tool_call_id="call_1")
        note = controller.observe_call("terminal", call_args, large_output, failed=False, tool_call_id="call_2").stub
        assert note is not None and "correct-horse" not in note
        assert ('z…"' in note) == (call_args is args)


def test_repeated_result_note_shows_arguments_without_a_secret_as_they_are():
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig())
    args = {"command": "a\nb " * 100, "n": 3, "paths": ["x", None]}
    large_output = json.dumps({"output": "ok " * 300, "exit_code": 0})

    controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_1")
    note = controller.observe_call("terminal", args, large_output, failed=False, tool_call_id="call_2").stub

    assert note is not None and note.endswith(f"Args: {canonical_tool_args(args)[:120]}…]")


def _browser_records_result(page_created: str, records: int = 0) -> str:
    return json.dumps({
        "success": True,
        "exit_code": 0,
        "output": (
            f"PARTY FIND ON: DOE, JOHN\n{records} RECORDS\n\nNo Matching Records\n\n"
            f"New Search\n\n\nMain Menu\n\nThis page was created on {page_created}\n\n"
        ),
        "workspace": "/tmp/hermes-browser-workspace",
    })


_BROWSER_RECORDS_ARGS = {
    "code": (
        "new_tab(\"https://records.example.gov/PartyNameForm.asp\")\n"
        "wait_for_load()\n"
        "fill_input(\"#avname\", \"DOE, JOHN\")\n"
        "print(js(\"document.body.innerText.slice(0,800)\"))\n"
    ),
}


def test_result_hash_ignores_embedded_datetimes_but_not_content():
    from agent.tool_guardrails import _result_hash

    # The same zero-result page, fetched twice: only its own creation stamp moved.
    assert _result_hash(_browser_records_result("1/1/2027 4:59:55 PM"), "browser_exec") == \
        _result_hash(_browser_records_result("1/1/2027 5:03:16 PM"), "browser_exec")
    # ISO 8601 stamps embedded in output are volatile the same way.
    iso_a = json.dumps({"output": "fetched at 2027-01-01T17:03:24Z, 0 hits"})
    iso_b = json.dumps({"output": "fetched at 2027-01-01T17:11:02Z, 0 hits"})
    assert _result_hash(iso_a, "web_extract") == _result_hash(iso_b, "web_extract")
    # Plain (non-JSON) results get the same treatment.
    assert _result_hash("0 results, page created Jan 1, 2027 4:59 PM", "terminal") == \
        _result_hash("0 results, page created Jan 1, 2027 5:03 PM", "terminal")
    # Genuinely different content still hashes differently.
    assert _result_hash(_browser_records_result("1/1/2027 4:59:55 PM", records=0), "browser_exec") != \
        _result_hash(_browser_records_result("1/1/2027 4:59:55 PM", records=3), "browser_exec")
    # Conservative scope: a bare HH:MM:SS is a duration or media position, i.e. real
    # output, so results differing only there must NOT collapse into one.
    dur_a = json.dumps({"output": "elapsed 00:01:23"})
    dur_b = json.dumps({"output": "elapsed 00:04:56"})
    assert _result_hash(dur_a, "terminal") != _result_hash(dur_b, "terminal")


def test_browser_exec_identical_streak_steers_despite_page_timestamp():
    # Regression for a live loop: a model re-issued one byte-identical browser_exec
    # records search 25 times; every result succeeded with "0 RECORDS" and differed
    # only in the page's own "This page was created on ..." stamp, so the identical-call
    # streak never formed and nothing steered. browser_exec drives live UI, so the
    # successful-replay refusal stays out of scope; the tool-agnostic streak steer is
    # the coverage, and it must fire on the warn-only desktop surface without halting.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    stamps = ["1/1/2027 4:59:31 PM", "1/1/2027 4:59:39 PM", "1/1/2027 4:59:47 PM",
              "1/1/2027 4:59:55 PM", "1/1/2027 5:00:04 PM"]
    observations = [
        controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, _browser_records_result(s), failed=False)
        for s in stamps
    ]
    assert [o.notice is not None for o in observations] == [False, False, True, True, True], observations
    assert "consecutive identical call to browser_exec" in (observations[2].notice or "")
    assert all(o.steer is None for o in observations[:4]), "steered before the block threshold"
    steer = observations[4].steer
    assert steer is not None, "page timestamp defeated the identical-call streak for browser_exec"
    assert steer.code == "identical_call_streak_steer"
    assert controller.halt_decision is None, "warn-only surfaces must not halt"


def test_browser_exec_streak_resets_when_output_really_changes():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    for i in range(6):
        result = _browser_records_result("1/1/2027 4:59:55 PM", records=i)
        observation = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, failed=False)
        assert observation.steer is None, "different real output must not count as a replay"
        assert observation.notice is None


@pytest.mark.parametrize("platform", ["cli", "desktop", "telegram"])
def test_polling_a_file_where_only_the_stamp_moves_is_never_refused(platform):
    # The normalized hash feeds the advisory streak, never a refusal: polling a
    # status file whose only change is the heartbeat stamp must keep being
    # served (the moving stamp is the sign the job is alive), while the streak
    # note and steer still fire. The no-progress refusal keys on exact
    # identity, so it only ever refuses a genuinely unchanged result.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig.from_mapping({}, platform=platform)
    )
    args = {"path": "status.json"}

    def poll(stamp: str):
        before = controller.before_call("read_file", args)
        result = json.dumps({
            "job": 42, "state": "running", "last_heartbeat": stamp,
            "detail": "x" * 500,  # past the stub threshold: re-stamps must not stub
        })
        after = controller.after_call("read_file", args, result, failed=False)
        observation = controller.observe_call("read_file", args, result, failed=False)
        return before, after, observation

    observations = []
    for n in range(1, 8):
        before, after, observation = poll(f"2027-01-02T12:0{n}:00Z")
        assert before.allows_execution, f"poll {n} refused: {before.code}"
        assert after.action == "allow", (
            f"poll {n} warned as no-progress although the heartbeat moved: {after.code}"
        )
        assert observation.stub is None, f"poll {n} stubbed although the heartbeat moved"
        observations.append(observation)
    assert [o.notice is not None for o in observations] == [
        False, False, True, True, True, True, True
    ], observations
    assert all(o.steer is None for o in observations[:4]), "steered before the block threshold"
    assert all(
        o.steer is not None
        and o.steer.code == "identical_call_streak_steer"
        and not o.steer.should_halt
        for o in observations[4:]
    ), "the advisory streak steer must still fire on a re-stamping poll"
    assert controller.halt_decision is None

    # The boundary cuts both ways: once the stamp stops moving the result is
    # genuinely unchanged, so the no-progress warning and refusal return.
    frozen = "2027-01-02T12:07:00Z"
    for n in range(1, 5):
        before, after, _ = poll(frozen)
        assert before.allows_execution, f"frozen poll {n} refused early: {before.code}"
        assert after.code == "idempotent_no_progress_warning", (
            f"frozen poll {n} did not warn: {after.code}"
        )
    refused = controller.before_call("read_file", args)
    assert not refused.allows_execution and refused.code == "idempotent_no_progress_steer", (
        "a genuinely unchanged result must still be refused"
    )


def test_datetime_normalization_keeps_other_tools_content_sensitive():
    # Generalizing the hash must not blunt the streak for other tools: results that
    # differ in substance still reset it, exactly as before.
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, no_progress_block_after=3)
    )
    args = {"command": "cat status.txt"}
    for i in range(6):
        out = f"build finished at 2027-01-01T17:0{i}:00Z with {i} warnings"
        observation = controller.observe_call("terminal", args, out, failed=False)
        assert observation.steer is None, "changing real output was treated as a replay"


def test_result_hash_survives_deeply_nested_json():
    # The normalization walk is iterative: a result nested past the Python recursion
    # limit (which the C JSON parser accepts) must hash, not raise RecursionError.
    from agent.tool_guardrails import _result_hash

    def nested(stamp: str) -> str:
        s = json.dumps({"output": f"page created on {stamp}"})
        for _ in range(1500):
            s = '{"a": ' + s + "}"
        return s

    assert _result_hash(nested("1/1/2027 4:59:55 PM"), "web_extract") == \
        _result_hash(nested("1/1/2027 5:03:16 PM"), "web_extract")


def test_result_hash_leaves_non_date_content_alone():
    from agent.tool_guardrails import _normalize_volatile_text as norm

    # Counters, ratios, paths, ids and ordinary words that merely resemble dates.
    assert norm("Tests: 0/5/100") != norm("Tests: 95/5/100")
    assert norm("ratio 100/20/300") != norm("ratio 199/88/777")
    assert norm("/data/01/02/100/out.json") != norm("/data/01/02/101/out.json")
    assert norm("interface Gi0/1/24 up") != norm("interface Gi0/1/25 up")
    assert norm("Order #1024-01-01 pending") != norm("Order #1024-99-99 pending")
    assert norm("Market 12 2027 open") != norm("Market 15 2027 open")
    # A bare duration on the next line is not swallowed by a date above it.
    assert norm("Date: 1/1/2027\nelapsed 00:01:23") != norm("Date: 1/1/2027\nelapsed 00:04:56")
    assert norm("elapsed 00:01:23\namount: 5") != norm("elapsed 00:04:56\namount: 5")
    # ... while real stamps in the shapes pages and servers actually emit do collapse.
    assert norm("Date: Fri, 01 Jan 2027 17:03:24 GMT") == norm("Date: Fri, 01 Jan 2027 18:44:01 GMT")
    assert norm("JANUARY 1, 2027 4:59:55 PM") == norm("JANUARY 1, 2027 5:03:16 PM")
    assert norm("log 2027-01-01 17:03:24,123 done") == norm("log 2027-01-01 17:03:25,123 done")
    # Comma fractions are NOT normalized (indistinguishable from CSV columns), so a
    # pair differing only in comma milliseconds stays distinct: a documented limit.
    assert norm("log 2027-01-01 17:03:24,123 done") != norm("log 2027-01-01 17:03:24,999 done")


def test_stub_never_replaces_a_result_that_only_restamped():
    # The reference stub says "byte-identical ... it has not changed", so it keys on
    # exact identity: two >=512-char results differing only in the page stamp are both
    # delivered whole, while a truly byte-identical repeat is stubbed from the 2nd call.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    padding = "x" * 400

    def result(stamp: str) -> str:
        return json.dumps({
            "success": True, "exit_code": 0,
            "output": f"PARTY FIND\n0 RECORDS\n{padding}\nThis page was created on {stamp}\n",
            "workspace": "/tmp/hermes-browser-workspace",
        })

    first = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result("1/1/2027 4:59:55 PM"), tool_call_id="c1")
    second = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result("1/1/2027 5:00:04 PM"), tool_call_id="c2")
    assert first.stub is None and second.stub is None, "a merely re-stamped result was stubbed as byte-identical"

    controller2 = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    same = result("1/1/2027 4:59:55 PM")
    controller2.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, same, tool_call_id="c1")
    repeat = controller2.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, same, tool_call_id="c2")
    assert repeat.stub is not None and "byte-identical" in repeat.stub


def test_normalize_volatile_never_drops_dict_entries():
    # Dict keys are NOT normalized: two timestamp keys that would normalize to the
    # same placeholder must both survive, or entries would silently vanish and the
    # hash would depend on key order.
    from agent.tool_guardrails import _normalize_volatile

    value = {"2027-01-01T17:03:24Z": "a", "2027-01-01T17:03:25Z": "b", "plain": "c"}
    cleaned = _normalize_volatile(value)
    assert len(cleaned) == 3 and cleaned["plain"] == "c"
    assert set(cleaned) == set(value)


def test_result_hash_fencing_round_three():
    from agent.tool_guardrails import _normalize_volatile_text as norm

    # A number directly before a "D Mon YYYY" date is a count, not part of the date.
    assert norm("Count: 41 Jan 2027") != norm("Count: 49 Jan 2027")
    assert norm("Page 101 Jan 2027") != norm("Page 102 Jan 2027")
    # Slash dates inside paths are path segments, not dates.
    assert norm("/data/01/02/2027/out.json") != norm("/data/01/03/2027/out.json")
    # CSV neighbours of a time are columns, not fractional seconds.
    assert norm("2027-01-01 12:00:00,0,ok") != norm("2027-01-01 12:00:00,5,ok")
    assert norm("2027-01-01 12:00,42,ok") != norm("2027-01-01 12:00,99,ok")
    # A meridiem glued to an identifier is part of the identifier.
    assert norm("12:00 am_flag") != norm("12:00 pm_flag")
    assert norm("2027-01-01 12:00 am_mode") != norm("2027-01-01 12:00 pm_mode")
    # Out-of-range times are not times.
    assert norm("ratio 99:99 am") != norm("ratio 88:77 pm")
    assert norm("2027-01-01 99:99") != norm("2027-01-01 88:77")
    # A long space run after a date is linear work, not quadratic backtracking.
    import time

    padded = "1/1/2027" + " " * 50000 + "x"
    start = time.monotonic()
    assert norm(padded).endswith("x")
    assert time.monotonic() - start < 5.0


def test_release_dropped_result_tracks_exact_streak():
    # After context reduction, the stub-integrity check keys on exact identity:
    # while the first result is still whole in the messages, repeats keep stubbing;
    # once it is gone, the next identical result is delivered whole again.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    padding = "x" * 400
    result = json.dumps({
        "success": True, "exit_code": 0,
        "output": f"PARTY FIND\n0 RECORDS\n{padding}\nThis page was created on 1/1/2027 4:59:55 PM\n",
        "workspace": "/tmp/hermes-browser-workspace",
    })
    controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, tool_call_id="c1")
    stubbed = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, tool_call_id="c2")
    assert stubbed.stub is not None

    controller.release_dropped_result([{"role": "tool", "tool_call_id": "c1", "content": result}])
    still = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, tool_call_id="c3")
    assert still.stub is not None, "referent still present, so the repeat should keep stubbing"

    controller.release_dropped_result([])
    whole = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, tool_call_id="c4")
    assert whole.stub is None, "referent dropped by compaction, so this repeat is delivered whole"
    again = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, result, tool_call_id="c5")
    assert again.stub is not None, "the whole delivery above is the new referent"


def test_result_hash_fencing_round_four():
    from agent.tool_guardrails import _normalize_volatile_text as norm

    # Identifier-glued stamps are identifiers, not datetimes.
    assert norm("2027-01-01 12:00 z_mode") != norm("2027-01-01 12:00 a_mode")
    assert norm("v2027-01-01") != norm("v2027-01-02")
    assert norm("Gi1/1/2024") != norm("Gi1/2/2024")
    assert norm("v1.2 Jan 2027") != norm("v1.3 Jan 2027")
    # An unquoted CSV date,duration row is two columns, not one datetime.
    assert norm("1/1/2027,00:01:23") != norm("1/1/2027,00:04:56")
    assert norm("Jan 1, 2027,00:01:23") != norm("Jan 1, 2027,00:04:56")
    # ... while the JS locale shape (comma + space) still collapses.
    assert norm("1/1/2027, 4:59:55 PM") == norm("1/1/2027, 5:03:16 PM")
    assert norm("Jan 1, 2027, 17:03:24") == norm("Jan 1, 2027, 18:44:01")


def test_release_dropped_result_with_restamped_referent():
    # The referent in messages was re-stamped (same normalized hash, different exact
    # hash): the integrity check must treat it as dropped, deliver the next repeat
    # whole, and re-anchor the stub on that delivery.
    controller = ToolCallGuardrailController(ToolCallGuardrailConfig.from_mapping({}, platform="desktop"))
    padding = "x" * 400

    def result(stamp: str) -> str:
        return json.dumps({
            "success": True, "exit_code": 0,
            "output": f"PARTY FIND\n0 RECORDS\n{padding}\nThis page was created on {stamp}\n",
            "workspace": "/tmp/hermes-browser-workspace",
        })

    r1, r2 = result("1/1/2027 4:59:55 PM"), result("1/1/2027 5:00:04 PM")
    controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, r1, tool_call_id="c1")
    controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, r2, tool_call_id="c2")
    third = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, r2, tool_call_id="c3")
    assert third.stub is not None and "tool_call_id c2" in third.stub

    controller.release_dropped_result([{"role": "tool", "tool_call_id": "c2", "content": r1}])
    whole = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, r2, tool_call_id="c4")
    assert whole.stub is None, "re-stamped referent counts as dropped; this repeat is delivered whole"
    again = controller.observe_call("browser_exec", _BROWSER_RECORDS_ARGS, r2, tool_call_id="c5")
    assert again.stub is not None and "tool_call_id c4" in again.stub


def test_result_hash_fencing_round_five():
    from agent.tool_guardrails import _normalize_volatile_text as norm

    # Markdown emphasis underscores are delimiters, not identifier glue.
    assert norm("_This page was created on 1/1/2027 4:59:55 PM_") == \
        norm("_This page was created on 1/1/2027 5:03:16 PM_")
    assert norm("__2027-01-01 17:03:24__") == norm("__2027-01-01 18:44:01__")
    # ... while snake_case identifiers stay distinct.
    assert norm("foo_2027-01-01") != norm("foo_2027-01-02")
    assert norm("2027-01-01_v2") != norm("2027-01-02_v2")
    assert norm("2027-01-01 12:00:05_ms") != norm("2027-01-01 12:01:05_ms")
    # Non-ASCII neighbours do not fence a stamp off (re.ASCII guards).
    assert norm("更新日時2027-01-01 17:03:24") == norm("更新日時2027-01-01 18:44:01")
    assert norm("Updated 2027-01-01 17:03:24¹") == norm("Updated 2027-01-01 18:44:01¹")
    # A half-time is never sliced out of an identifier-glued HH:MM:SS.
    assert norm("2027-01-01T12:00:00z_mode") == "2027-01-01T12:00:00z_mode"
    assert norm("2027-01-01T12:00:00.123z_mode") == "2027-01-01T12:00:00.123z_mode"
    # Timezone offsets are range-checked; bogus offsets stay part of the text.
    assert norm("2027-01-01T17:03:24+0000") == norm("2027-01-01T18:44:01+0530")
    assert norm("2027-01-01T17:03:24+99:99") != norm("2027-01-01T17:03:24+88:88")
    # A letter glued to a bare meridiem time leaves it untouched.
    assert norm("x12:00 PM") == "x12:00 PM"
    assert norm("at 4:59:55 PM") == norm("at 5:03:16 PM")

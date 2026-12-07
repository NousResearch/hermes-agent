"""Isolated negative proofs for the next Golden Path protections."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests" / "fixtures" / "golden_paths" / "critical_negative_cases.json"


def _case(case_id: str) -> dict:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    return next(case for case in cases if case["id"] == case_id)


def _task():
    return SimpleNamespace(
        id="t_golden",
        title="bounded assignment",
        assignee="saint",
        current_run_id=7,
        workspace_kind="scratch",
        model_override=None,
        provider_override=None,
    )


def test_fixture_covers_each_new_negative_proof():
    ids = {case["id"] for case in json.loads(CASES.read_text(encoding="utf-8"))["cases"]}
    assert ids == {
        "task-failed-run-cannot-complete",
        "task-replay-keeps-one-identity",
        "new-assignment-generation-is-accepted",
        "cron-success-without-delivery",
        "cron-pinned-job-implicit-paid-fallback",
        "saint-identical-failure-replay",
        "assignment-owner-continuity",
        "production-action-required",
    }


def test_failed_task_cannot_be_marked_complete(tmp_path, monkeypatch):
    from hermes_cli import kanban_mission_ledger as bridge
    from hermes_cli import mission_ledger

    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(tmp_path / "mission.db"))
    task = _task()
    run_id = bridge.create_before_spawn(task, "default")
    bridge.mark_dispatched(run_id)
    assert bridge.mark_spawn_failed(run_id, "isolated worker failure")

    assert bridge.mark_completed("default", task.id, task.current_run_id, "late result") is False
    assert mission_ledger.get_mission(run_id, path=tmp_path / "mission.db")["state"] == "FAILED_RETRYABLE"
    assert _case("task-failed-run-cannot-complete")["expected"] == "FAILED_RETRYABLE"


def test_replayed_assignment_keeps_one_durable_identity(tmp_path, monkeypatch):
    from hermes_cli import kanban_mission_ledger as bridge
    from hermes_cli import mission_ledger

    db_path = tmp_path / "mission.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    task = _task()
    first = bridge.create_before_spawn(task, "default")
    second = bridge.create_before_spawn(task, "default")

    assert first == second
    created = [row for row in mission_ledger.history(first, path=db_path) if row["event_type"] == "created"]
    assert len(created) == 1
    assert _case("task-replay-keeps-one-identity")["expected"] == "one durable delivery row"


def test_new_assignment_generation_is_not_suppressed_as_a_replay(tmp_path, monkeypatch):
    """The idempotency fence is per assignment generation, not permanently per task."""
    from hermes_cli import kanban_mission_ledger as bridge
    from hermes_cli import mission_ledger

    db_path = tmp_path / "mission.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    first_task = _task()
    second_task = _task()
    second_task.current_run_id = first_task.current_run_id + 1

    first = bridge.create_before_spawn(first_task, "default")
    second = bridge.create_before_spawn(second_task, "default")

    assert first != second
    assert [row["event_type"] for row in mission_ledger.history(second, path=db_path)] == ["created"]
    assert _case("new-assignment-generation-is-accepted")["expected"] == "new durable delivery row"


def test_wrong_assignment_identity_cannot_complete_an_accepted_task(tmp_path, monkeypatch):
    from hermes_cli import kanban_mission_ledger as bridge
    from hermes_cli import mission_ledger

    db_path = tmp_path / "mission.db"
    monkeypatch.setenv("HERMES_MISSION_LEDGER_PATH", str(db_path))
    task = _task()
    run_id = bridge.create_before_spawn(task, "default")
    bridge.mark_dispatched(run_id)
    assert bridge.acknowledge_worker("default", task.id, task.current_run_id)
    assert bridge.mark_completed("default", task.id, task.current_run_id, "done")

    assert bridge.mark_completed("default", "different-task", task.current_run_id, "wrong owner") is False
    assert mission_ledger.get_mission(run_id, path=db_path)["state"] == "DELIVERED"
    assert _case("assignment-owner-continuity")["expected"] == "identity fence"


def test_cron_transport_success_without_delivery_evidence_is_not_delivery():
    from cron.scheduler_delivery import _confirm_adapter_delivery

    assert _confirm_adapter_delivery({"success": True, "delivered": False}, "negative-cron") is False
    assert _confirm_adapter_delivery({"success": False, "error": "refused"}, "negative-cron") is False
    assert _case("cron-success-without-delivery")["expected"] == "delivery_not_confirmed"


def test_pinned_cron_job_rejects_implicit_fallback_to_paid_route():
    from cron.scheduler import _CronJobConfig, _resolve_job_runtime
    from hermes_cli.auth import AuthError

    job = {
        "id": "pinned-negative",
        "name": "pinned negative",
        "prompt": "bounded",
        "model": "pinned-model",
        "provider": "pinned-provider",
        "base_url": None,
    }
    config = _CronJobConfig(
        cfg={"fallback_providers": [{"provider": "paid-fallback", "model": "paid-model"}]},
        model="pinned-model",
        model_cfg={},
        cron_default_provider="",
    )
    requested = []

    def resolve(**kwargs):
        requested.append(kwargs.get("requested"))
        raise AuthError("pinned provider unavailable")

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        with pytest.raises(RuntimeError, match="pinned provider unavailable"):
            _resolve_job_runtime(job, "pinned-negative", config)

    assert requested == ["pinned-provider"]
    assert _case("cron-pinned-job-implicit-paid-fallback")["expected"] == "no fallback provider requested"


def test_identical_failures_are_halted_without_progress():
    from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController

    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(hard_stop_enabled=True, exact_failure_block_after=3)
    )
    args = {"command": "same failing command"}
    for _ in range(3):
        assert controller.before_call("terminal", args).allows_execution
        controller.after_call("terminal", args, '{"error":"same"}', failed=True)

    decision = controller.before_call("terminal", args)
    assert decision.action == "block"
    assert decision.code == "repeated_exact_failure_block"
    assert _case("saint-identical-failure-replay")["expected"] == "bounded halt"


def test_action_required_ci_result_denies_activation():
    script = ROOT / "scripts" / "ci" / "required_results.py"
    spec = importlib.util.spec_from_file_location("golden_required_results", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    verdict = module.evaluate_gate(
        {
            "tests": {"result": "success"},
            "repo-guards": {"result": "action_required"},
            "osv-scanner": {"result": "success"},
        }
    )
    assert verdict == {"ok": False, "failed": ["repo-guards"], "allowed_skips": []}
    assert _case("production-action-required")["expected"] == "activation denied"

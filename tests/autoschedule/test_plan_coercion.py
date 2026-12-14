"""ExecutionPlan coercion: the queue persists plans as JSON (no enums), so a
reconstructed plan's verification_plan comes back as plain strings. The typed
API (``.value`` readers, pyright) expects VerificationType members — coerce at
construction. Unknown spellings keep their canonical key (tolerant readers)."""

from __future__ import annotations

from autoschedule.models import ExecutionPlan, VerificationType

JSON_SHAPED = {
    "plan_id": "plan_json",
    "task_id": "task_json",
    "project_id": "project_json",
    "objective": "from the queue",
    "verification_plan": ["lint", "unit_tests", "type_check", "build"],
    "steps": [{"step_id": "s1", "command": ["echo", "hi"]}],
}


def test_plan_coerces_json_strings_to_enum_members():
    plan = ExecutionPlan(**JSON_SHAPED)
    assert plan.verification_plan == [
        VerificationType.LINT,
        VerificationType.UNIT_TESTS,
        VerificationType.TYPE_CHECK,
        VerificationType.BUILD,
    ]
    # The typed reader that used to crash on the string form works now.
    assert all(getattr(vr, "value", None) for vr in plan.verification_plan)


def test_plan_unknown_spelling_stays_canonical_string():
    plan = ExecutionPlan(
        **{**JSON_SHAPED, "verification_plan": ["unit-tests", "wat_is_this"]}
    )
    # known alias → enum; unknown → canonical key string (tolerant readers)
    assert plan.verification_plan[0] == VerificationType.UNIT_TESTS
    assert plan.verification_plan[1] == "wat_is_this"


def test_plan_enum_input_is_untouched():
    members = [VerificationType.UNIT_TESTS, VerificationType.LINT]
    plan = ExecutionPlan(**{**JSON_SHAPED, "verification_plan": members})
    assert plan.verification_plan == members

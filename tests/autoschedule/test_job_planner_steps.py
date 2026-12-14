"""The job planner's step layer — the per-task-type step factories, the
verification plan, the required-tool mapping, the acceptance-criteria
extraction, and the ``-m`` availability probe. The graph and the policy helpers
have their own file; the baseline put job_planner at 54% and this is the rest
of the decision surface.
"""

from __future__ import annotations

import sys
from pathlib import Path

from autoschedule.models import (
    ExecutionPlan,
    Task,
    TaskSource,
    TaskType,
    VerificationType,
    verification_key,
)
from autoschedule.scheduling.job_planner import (
    JobPlanner,
    PlannerConfig,
    _module_available,
)


def _task(**ov) -> Task:
    kw = dict(
        project_id="p",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="m:1",
    )
    kw.update(ov)
    return kw and Task.create(**kw)


def _planner(**cfg) -> JobPlanner:
    return JobPlanner(PlannerConfig(**cfg))


def _types(steps: list[dict]) -> list[str]:
    return [s["type"] for s in steps]


# --- _module_available ---------------------------------------------------------------


def test_an_unavailable_m_module_is_not_emitted():
    """A plan bakes sys.executable into the command, so a module missing from
    that interpreter is a command that cannot succeed — and a step for it is a
    guaranteed failure of the whole job, not a skipped check."""
    assert _module_available([sys.executable, "-m", "not_a_real_module_xyz"]) is False


def test_an_available_m_module_is_emitted():
    assert _module_available([sys.executable, "-m", "pytest"]) is True


def test_a_non_m_command_needs_no_assertion():
    """Not an ``-m`` command: there is nothing to check, so it passes."""
    assert _module_available(["ruff", "check", "."]) is True
    assert _module_available([]) is True


def test_an_m_flag_with_no_module_after_it_is_not_available():
    """MEASURED, REPORTED: a trailing '-m' with nothing after it yields None,
    and the guard returns False — the command is malformed, so it must not be
    emitted."""
    assert _module_available([sys.executable, "-m"]) is False


# --- the step factories -----------------------------------------------------------------


def test_every_plan_starts_with_the_inspect_step():
    planner = _planner()

    steps = planner._generate_plan_steps(_task())

    assert steps[0]["type"] == "inspect"
    assert steps[0]["name"] == "Inspect current state"
    assert steps[0]["dependencies"] == []


def test_every_plan_ends_with_the_review_step():
    planner = _planner()

    steps = planner._generate_plan_steps(_task())

    assert steps[-1]["type"] == "review"
    # The review step depends on whatever came before it.
    assert steps[-1]["dependencies"] == [steps[-2]["step_id"]]


def test_the_step_ids_are_unique():
    """Every factory mints its own uuid step_id, so no two steps can collide —
    the dependency list is only meaningful if they are distinct."""
    planner = _planner()

    steps = planner._generate_plan_steps(
        _task(
            task_type=TaskType.FEATURE,
            verification_requirements=[VerificationType.LINT],
        )
    )

    ids = [s["step_id"] for s in steps]
    assert len(ids) == len(set(ids))


def test_each_task_type_gets_its_own_step_factory():
    """MEASURED with a probe over all nine task types before being asserted —
    only FEATURE and DEPLOYMENT lead with a step of their own kind; the rest
    (security, documentation, testing, refactoring, and the two unknown types)
    lead with 'analyze', and DOCUMENTATION even ends in TWO review steps."""
    planner = _planner()
    expected = {
        TaskType.FEATURE: [
            "inspect",
            "design",
            "implement",
            "implement",
            "test",
            "review",
        ],
        TaskType.BUG: ["inspect", "debug", "analyze", "fix", "test", "review"],
        TaskType.REFACTORING: [
            "inspect",
            "analyze",
            "design",
            "refactor",
            "verify",
            "review",
        ],
        TaskType.TESTING: ["inspect", "analyze", "implement", "verify", "review"],
        TaskType.DOCUMENTATION: ["inspect", "analyze", "implement", "review", "review"],
        TaskType.SECURITY: ["inspect", "analyze", "fix", "verify", "review"],
        TaskType.DEPLOYMENT: ["inspect", "prepare", "deploy", "deploy", "review"],
        TaskType.UNKNOWN: ["inspect", "analyze", "implement", "review"],
        TaskType.TECH_DEBT: ["inspect", "analyze", "implement", "review"],
    }

    for task_type, shape in expected.items():
        steps = planner._generate_plan_steps(_task(task_type=task_type))
        assert _types(steps) == shape, task_type


def test_a_documentation_task_ends_with_two_review_steps():
    """MEASURED, REPORTED: the documentation factory emits its own review step
    and `_generate_plan_steps` appends ANOTHER — the only type with a duplicate
    tail, harmless but visible in any operator's plan view."""
    planner = _planner()

    steps = planner._generate_plan_steps(_task(task_type=TaskType.DOCUMENTATION))

    assert _types(steps)[-2:] == ["review", "review"]


def test_a_verify_step_is_added_per_verification_requirement():
    planner = _planner()

    steps = planner._generate_plan_steps(
        _task(
            task_type=TaskType.FEATURE,
            verification_requirements=[
                VerificationType.UNIT_TESTS,
                VerificationType.LINT,
            ],
        )
    )

    verify_steps = [s for s in steps if s["type"] == "verify"]
    assert [s["verification_type"] for s in verify_steps] == [
        "unit_tests",
        "lint",
    ]


def test_verify_steps_are_skipped_when_there_are_no_requirements():
    """MEASURED, REPORTED: the verify steps come from the TASK's requirements,
    not from the planner's configured defaults — `_determine_verification_plan`
    adds the defaults, but `_generate_plan_steps` reads the raw task field. So a
    task with no requirements ships a plan with NO verify steps even though the
    verification plan will later contain the defaults."""
    planner = _planner()

    steps = planner._generate_plan_steps(_task(task_type=TaskType.FEATURE))

    assert [s for s in steps if s["type"] == "verify"] == []


def test_the_step_cap_truncates_from_the_end():
    planner = _planner(max_plan_steps=3)

    steps = planner._generate_plan_steps(
        _task(
            task_type=TaskType.FEATURE,
            verification_requirements=[VerificationType.LINT],
        )
    )

    assert len(steps) == 3
    # The truncation keeps the INSPECT step and drops the rest, review included.
    assert steps[0]["type"] == "inspect"


def test_the_step_cap_default_is_twenty():
    planner = _planner()

    steps = planner._generate_plan_steps(
        _task(
            task_type=TaskType.FEATURE,
            verification_requirements=[VerificationType.LINT] * 40,
        )
    )

    assert len(steps) == 20


# --- _determine_verification_plan -------------------------------------------------------


def test_the_configured_defaults_apply_to_every_task_type():
    """The fail-closed rule from the docstring: only feature/bug/refactor used
    to receive the defaults, so a documentation, security or unknown-type task
    shipped with NO verification at all."""
    planner = _planner()

    for task_type in (
        TaskType.DOCUMENTATION,
        TaskType.SECURITY,
        TaskType.DEPLOYMENT,
        TaskType.UNKNOWN,
        TaskType.TECH_DEBT,
    ):
        plan = planner._determine_verification_plan(_task(task_type=task_type))
        assert plan == [
            VerificationType.UNIT_TESTS,
            VerificationType.LINT,
            VerificationType.TYPE_CHECK,
            VerificationType.BUILD,
        ], task_type


def test_explicit_requirements_come_first_and_are_not_duplicated():
    planner = _planner()

    plan = planner._determine_verification_plan(
        _task(verification_requirements=[VerificationType.LINT])
    )

    # LINT is already present, so the default is not appended a second time.
    assert plan[0] is VerificationType.LINT
    assert plan.count(VerificationType.LINT) == 1
    assert plan == [
        VerificationType.LINT,
        VerificationType.UNIT_TESTS,
        VerificationType.TYPE_CHECK,
        VerificationType.BUILD,
    ]


def test_a_string_requirement_is_kept_as_a_string():
    """The union is the persistence truth: a requirement whose spelling matches
    no member is kept as a STRING so tolerant readers still work — MEASURED:
    verification_key NORMALISES the hyphens to underscores, so the stored value
    that reaches the plan is the underscore spelling, not the discovery one."""
    planner = _planner()

    plan = planner._determine_verification_plan(
        _task(verification_requirements=["some-future-check"])
    )

    assert plan[0] == "some_future_check"
    assert planner._generate_plan_steps(
        _task(verification_requirements=["some-future-check"])
    )  # still plannable


def test_a_custom_default_list_is_honoured():
    planner = _planner(default_verification=[VerificationType.SECURITY_CHECK])

    assert planner._determine_verification_plan(_task()) == [
        VerificationType.SECURITY_CHECK
    ]


def test_the_defaults_do_not_defensively_copy_into_the_config():
    """MEASURED, REPORTED: `_determine_verification_plan` returns
    list(task.verification_requirements) plus appends, so the returned list is
    NOT the config's own default list — the two defaults must stay separable."""
    planner = _planner()

    plan_one = planner._determine_verification_plan(_task())
    plan_one.append("junk")

    assert planner.config.default_verification[-1] is VerificationType.BUILD


# --- _determine_required_tools ------------------------------------------------------------


def test_the_tool_mapping_per_step_type():
    planner = _planner()

    assert not set(planner._determine_required_tools(_task(), [{"type": "inspect"}]))
    assert set(planner._determine_required_tools(_task(), [{"type": "implement"}])) == {
        "file_ops",
        "terminal",
        "git",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "fix"}])) == {
        "file_ops",
        "terminal",
        "git",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "refactor"}])) == {
        "file_ops",
        "terminal",
        "git",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "test"}])) == {
        "terminal",
        "file_ops",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "verify"}])) == {
        "terminal",
        "file_ops",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "debug"}])) == {
        "terminal",
        "file_ops",
        "debugger",
    }
    assert set(planner._determine_required_tools(_task(), [{"type": "deploy"}])) == {
        "terminal",
        "docker",
        "kubectl",
    }


def test_the_tools_are_deduplicated_across_steps():
    planner = _planner()

    tools = planner._determine_required_tools(
        _task(), [{"type": "implement"}, {"type": "fix"}, {"type": "test"}]
    )

    assert tools.count("terminal") == 1


def test_a_command_step_contributes_no_tools():
    """MEASURED, REPORTED: a step of type 'command' falls through every branch,
    so it adds NOTHING to required tools — even though it runs a shell command.
    The executor gates it on its own 'capability' key instead."""
    planner = _planner()

    assert planner._determine_required_tools(_task(), [{"type": "command"}]) == []


# --- _extract_acceptance_criteria ----------------------------------------------------------


def test_criteria_come_from_an_explicit_section():
    """MEASURED, REPORTED — a real defect. `re.split(r"acceptance criteria", ...)`
    does NOT consume the heading's trailing COLON, so parts[1] begins with ':'
    and that lone colon becomes the first acceptance criterion. Every task with
    an 'Acceptance criteria:' heading therefore carries a phantom criterion
    named ':'."""
    planner = _planner()

    criteria = planner._extract_acceptance_criteria(
        _task(
            description="Summary line.\n\nACCEPTANCE CRITERIA:\n- first thing\n- second thing\n"
        )
    )

    assert criteria == [":", "first thing", "second thing"]


def test_the_section_heading_is_matched_case_insensitively():
    """The guard reads the lowercased text but the split must still fire on the
    original capitalisation — the two halves of this test used to disagree."""
    planner = _planner()

    for heading in (
        "Acceptance criteria:",
        "ACCEPTANCE CRITERIA:",
        "acceptance criteria:",
    ):
        criteria = planner._extract_acceptance_criteria(
            _task(description=f"body\n\n{heading}\n- alpha\n- beta\n")
        )
        assert criteria == [":", "alpha", "beta"], heading


def test_bullet_markers_are_stripped_of_both_kinds():
    planner = _planner()

    criteria = planner._extract_acceptance_criteria(
        _task(description="x\n\nAcceptance criteria:\n* star\n- dash\nplain\n")
    )

    assert criteria == [":", "star", "dash", "plain"]


def test_criteria_from_must_should_sentences():
    """MEASURED: the length filter is 10 CHARACTERS, and BOTH of these clear it —
    the short trailing 'must' sentence survives too."""
    planner = _planner()

    criteria = planner._extract_acceptance_criteria(
        _task(
            description="The parser. It must handle unicode input correctly. Also a short must."
        )
    )

    assert criteria == [
        "It must handle unicode input correctly",
        "Also a short must",
    ]


def test_criteria_fall_back_to_the_documented_defaults():
    planner = _planner()

    criteria = planner._extract_acceptance_criteria(_task())

    assert criteria[0] == f"Task '{_task().title}' is implemented correctly"
    assert criteria == [
        "Task 'work' is implemented correctly",
        "All tests pass",
        "Code follows project standards",
        "No regressions introduced",
    ]


def test_criteria_are_capped_at_ten():
    planner = _planner()

    description = "x\n\nAcceptance criteria:\n" + "\n".join(
        f"- criterion number {i}" for i in range(20)
    )
    criteria = planner._extract_acceptance_criteria(_task(description=description))

    assert len(criteria) == 10


def test_an_otherwise_empty_section_yields_only_the_colon():
    """MEASURED, REPORTED: because the colon survives as a criterion, the 'no
    criteria' fallback never fires for a task that HAS an empty 'Acceptance
    criteria:' heading — the documented defaults are suppressed by a single
    phantom ':'."""
    planner = _planner()

    criteria = planner._extract_acceptance_criteria(
        _task(description="body\n\nAcceptance criteria:\n\n")
    )

    assert criteria == [":"]


# --- create_plan: the assembled whole ----------------------------------------------------


def test_create_plan_assembles_every_resolved_field():
    """A smoke test of the whole method: the plan carries the task identity, the
    resolved selections are strings, and the verification plan is non-empty
    (the defaults applied)."""
    planner = _planner()
    task = _task(task_type=TaskType.FEATURE)

    plan = planner.create_plan(task, {"languages": ["python"]})

    assert isinstance(plan, ExecutionPlan)
    assert plan.task_id == task.task_id
    assert plan.project_id == task.project_id
    assert plan.objective == task.description
    assert plan.steps  # non-empty
    assert plan.verification_plan  # the defaults applied
    assert plan.selected_model  # a model was routed
    assert plan.selected_harness  # a harness was resolved
    assert plan.cost_estimate >= 0.0
    assert plan.time_estimate_minutes >= 0
    assert plan.requires_approval is False


def test_create_plan_infers_the_verification_commands_for_the_current_interpreter():
    """The gated commands are appended only when THIS interpreter can run the
    module: pytest and ruff are both installed in the repo venv, so both command
    steps appear; a module that is not importable contributes nothing."""
    planner = _planner()
    task = _task(
        task_type=TaskType.FEATURE,
        verification_requirements=[VerificationType.UNIT_TESTS, VerificationType.LINT],
    )

    plan = planner.create_plan(task, {"languages": ["python"]})

    commands = [s["command"] for s in plan.steps if s.get("type") == "command"]
    assert [sys.executable, "-m", "pytest", "-q"] in commands
    assert [sys.executable, "-m", "ruff", "check", "."] in commands
    for step in plan.steps:
        if step.get("type") == "command":
            assert step["capability"] == "shell"
            assert step["command"][0] == sys.executable


def test_create_plan_does_not_double_the_same_command(monkeypatch):
    """A verify step already produced by the task's requirements must not be
    re-emitted as a command step with the same command list."""
    planner = _planner()
    task = _task(
        task_type=TaskType.FEATURE,
        verification_requirements=[VerificationType.UNIT_TESTS, VerificationType.LINT],
    )

    plan = planner.create_plan(task, {"languages": ["python"]})

    pytest_steps = [
        s
        for s in plan.steps
        if s.get("type") == "command"
        and s.get("command") == [sys.executable, "-m", "pytest", "-q"]
    ]
    assert len(pytest_steps) == 1


def test_create_plan_copies_the_task_dependencies():
    """The plan carries the task's own dependency list so the dependency graph
    downstream does not have to re-read the task."""
    planner = _planner()
    first = _task()
    second = _task(title="second", dependencies=[first.task_id])

    plan = planner.create_plan(second, None)

    assert first.task_id in plan.dependencies
    assert first.task_id not in [d for d in plan.dependencies if d == second.task_id]


def test_create_scheduled_job_carries_the_estimates():
    planner = _planner()
    task = _task()
    plan = ExecutionPlan.create(
        task_id=task.task_id,
        project_id="p",
        objective="o",
        cost_estimate=1.25,
        time_estimate_minutes=45,
    )

    job = planner.create_scheduled_job(task, plan, 7.5)

    assert job.task_id == task.task_id
    assert job.plan is plan
    assert job.priority == 7.5
    assert job.estimated_cost == 1.25
    assert job.estimated_duration_minutes == 45
    assert job.max_retries == 3


def test_verification_key_normalises_both_spellings():
    """The helper the planner leans on for step names and command lookup: both
    the member and the hyphen spelling normalise to the same canonical key."""
    assert verification_key(VerificationType.UNIT_TESTS) == "unit_tests"
    assert verification_key("unit-tests") == "unit_tests"

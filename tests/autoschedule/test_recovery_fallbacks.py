"""The recovery engine's FALLBACK branches — the config-gated second chances.

Line coverage put recovery_engine.py at 265/351 (75.5%) with the whole test
directory in place. The uncovered blocks are almost entirely one family: the
`if self.config.enable_fallback_*` half of each `_recover_*` method, plus the
tail of the category dispatch and the two "this is not retryable" exits of
`execute_recovery`. Those branches are where a failed job either gets a second
chance on different infrastructure (model / provider / harness / agent) or is
escalated to a human — the decision that keeps the queue from both giving up
too early and retrying forever.

Follows the existing test_recovery_engine.py conventions: real ScheduledJob via
create(), the category derived by analyze_failure so the routing is exercised,
not faked.
"""

from __future__ import annotations

from autoschedule.models import (
    ExecutionPlan,
    FailureCategory,
    JobStatus,
    ScheduledJob,
)
from autoschedule.recovery.recovery_engine import (
    RecoveryConfig,
    RecoveryEngine,
    RecoveryStrategy,
)


def _job(*, skills=(), regen: int = 0) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
        required_skills=list(skills),
    )
    job = ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )
    job.plan.regeneration_count = regen
    return job


def _action(engine: RecoveryEngine, job: ScheduledJob, error: str):
    ctx = engine.analyze_failure(job, error)
    return engine.determine_recovery(ctx), ctx


def _no_fallbacks() -> RecoveryConfig:
    """Every fallback switch off: the recovery engine with its hands tied."""
    return RecoveryConfig(
        enable_fallback_model=False,
        enable_fallback_harness=False,
        enable_fallback_agent=False,
    )


# --- the category tail ------------------------------------------------------------------


def test_a_skill_keyword_categorizes_as_skill_failure():
    engine = RecoveryEngine()

    assert (
        engine._categorize_failure("skill not found") is FailureCategory.SKILL_FAILURE
    )
    assert (
        engine._categorize_failure("procedure missing") is FailureCategory.SKILL_FAILURE
    )


def test_a_cost_keyword_categorizes_as_cost_limit():
    """MEASURED: the COST_LIMIT check is the LAST branch of the chain, so it also
    catches `quota` — but a plain `limit exceeded` string only reaches it because
    nothing earlier matched. The category exists to route to ESCALATE_HUMAN
    (`should_retry=False`), never to a retry."""
    engine = RecoveryEngine()

    assert (
        engine._categorize_failure("cost budget exceeded") is FailureCategory.COST_LIMIT
    )
    assert engine._categorize_failure("limit exceeded") is FailureCategory.COST_LIMIT


def test_agent_keywords_categorize_before_skill():
    """MEASURED, REPORTED: `agent` matches the AGENT branch, but `subagent` and
    `worker` do too — and the SKILL branch also contains `not found`. The FIRST
    match in source order wins, so "agent not found" is an AGENT_FAILURE, not a
    SKILL_FAILURE, even though it satisfies both."""
    engine = RecoveryEngine()

    assert (
        engine._categorize_failure("agent not found") is FailureCategory.AGENT_FAILURE
    )


# --- the dispatch tail --------------------------------------------------------------------


def test_provider_failure_routes_to_the_provider_recovery():
    engine = RecoveryEngine()
    job = _job()

    action, ctx = _action(engine, job, "provider returned HTTP 502")

    assert ctx.category is FailureCategory.PROVIDER_FAILURE
    assert action.strategy is RecoveryStrategy.RETRY_DIFFERENT_MODEL
    assert action.parameters == {"fallback_provider": True}


def test_harness_failure_routes_to_the_harness_recovery():
    engine = RecoveryEngine()
    job = _job()

    action, _ctx = _action(engine, job, "harness crashed on startup")

    assert action.strategy is RecoveryStrategy.RETRY_DIFFERENT_HARNESS
    assert action.parameters == {"fallback_harness": True}


def test_agent_failure_routes_to_reassignment():
    engine = RecoveryEngine()
    job = _job()

    action, _ctx = _action(engine, job, "subagent died")

    assert action.strategy is RecoveryStrategy.REASSIGN_AGENT
    assert action.parameters == {"reassign_agent": True}


def test_skill_failure_routes_to_adding_the_debug_skill():
    engine = RecoveryEngine()
    job = _job()

    action, _ctx = _action(engine, job, "skill not found")

    assert action.strategy is RecoveryStrategy.ADD_DEBUG_SKILL
    assert action.parameters == {"add_skill": "debugging"}


# --- the config-gated second chances --------------------------------------------------------


def test_provider_failure_retries_same_when_fallback_model_is_disabled():
    """MEASURED: `_recover_provider_failure` is gated on enable_fallback_model
    ALONE (no attempt bound), unlike the model/harness recoveries which also
    require attempt < 2. So a provider failure keeps asking for a DIFFERENT
    provider on every attempt, however many retries have already happened."""
    engine = RecoveryEngine(_no_fallbacks())
    job = _job()

    action, _ctx = _action(engine, job, "provider returned HTTP 502")

    assert action.strategy is RecoveryStrategy.RETRY_SAME
    assert action.parameters == {}
    assert action.should_retry is True


def test_harness_failure_retries_same_when_fallback_harness_is_disabled():
    engine = RecoveryEngine(_no_fallbacks())
    job = _job()

    action, _ctx = _action(engine, job, "harness crashed on startup")

    assert action.strategy is RecoveryStrategy.RETRY_SAME
    assert action.parameters == {}


def test_agent_failure_retries_same_when_fallback_agent_is_disabled():
    engine = RecoveryEngine(_no_fallbacks())
    job = _job()

    action, _ctx = _action(engine, job, "subagent died")

    assert action.strategy is RecoveryStrategy.RETRY_SAME
    assert action.parameters == {}


def test_harness_fallback_expires_after_the_first_attempt():
    """MEASURED: the harness fallback carries an `attempt < 2` bound, so from the
    second attempt on it degrades to a plain retry — the fallback is a ONE-shot
    second chance, not a permanent redirect."""
    engine = RecoveryEngine()  # fallback enabled by default
    job = _job()
    job.retry_count = 2  # already on its second attempt

    action, _ctx = _action(engine, job, "harness crashed on startup")

    assert action.strategy is RecoveryStrategy.RETRY_SAME


def test_agent_fallback_has_no_attempt_bound():
    """MEASURED: `_recover_agent_failure` checks ONLY enable_fallback_agent — no
    `attempt <` guard, so at attempt 2 it STILL reassigns where the harness
    recovery (same position in the chain) has already degraded to RETRY_SAME.
    Kept under max_retries on purpose: `determine_recovery` escalates on
    attempt >= max_retries BEFORE reaching any per-category recovery."""
    engine = RecoveryEngine()
    job = _job()
    job.retry_count = 2  # past the harness bound, under max_retries

    action, _ctx = _action(engine, job, "subagent died")

    assert action.strategy is RecoveryStrategy.REASSIGN_AGENT


# --- the skill recovery's two exits ----------------------------------------------------------


def test_skill_failure_regenerates_when_debugging_is_already_required():
    """MEASURED: the skill recovery is driven by whether `debugging` is ALREADY
    in plan.required_skills — not by the attempt counter. Add it once and the
    next skill failure regenerates the plan instead."""
    engine = RecoveryEngine()
    job = _job(skills=("debugging",))

    action, _ctx = _action(engine, job, "skill not found")

    assert action.strategy is RecoveryStrategy.REGENERATE_PLAN
    assert action.parameters == {}


def test_skill_failure_adds_debugging_when_it_is_missing():
    engine = RecoveryEngine()
    job = _job(skills=("coding",))

    action, _ctx = _action(engine, job, "skill not found")

    assert action.strategy is RecoveryStrategy.ADD_DEBUG_SKILL


# --- the two escalation ladders ----------------------------------------------------------------


def test_repeated_test_failures_regenerate_then_escalate():
    """The test-failure ladder, in order: retry with debug info (attempt < 2) ->
    regenerate the plan (while regeneration_count < max) -> escalate to human.
    Each rung is a separate, config-independent branch."""
    engine = RecoveryEngine()
    job = _job(regen=0)

    # rung 1: early attempt
    action, _ = _action(engine, job, "test failed: assertion")
    assert action.strategy is RecoveryStrategy.RETRY_SAME
    assert action.parameters == {"debug_tests": True}

    # rung 2: later attempt, regenerations left
    job.retry_count = 2
    action, _ = _action(engine, job, "test failed: assertion")
    assert action.strategy is RecoveryStrategy.REGENERATE_PLAN

    # rung 3: regenerations exhausted
    job.plan.regeneration_count = engine.config.max_plan_regenerations
    action, _ = _action(engine, job, "test failed: assertion")
    assert action.strategy is RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


def test_repeated_build_failures_regenerate_then_escalate():
    """MEASURED: the build ladder is a copy of the test ladder with a different
    debug parameter — same three rungs, same exhaustion condition."""
    engine = RecoveryEngine()
    job = _job(regen=0)

    action, _ = _action(engine, job, "build failed: compile error")
    assert action.strategy is RecoveryStrategy.RETRY_SAME
    assert action.parameters == {"debug_build": True}

    job.retry_count = 2
    action, _ = _action(engine, job, "build failed: compile error")
    assert action.strategy is RecoveryStrategy.REGENERATE_PLAN

    job.plan.regeneration_count = engine.config.max_plan_regenerations
    action, _ = _action(engine, job, "build failed: compile error")
    assert action.strategy is RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


# --- the three straight escalations -------------------------------------------------------------


def test_dependency_failure_regenerates_the_plan():
    engine = RecoveryEngine()
    action, _ctx = _action(engine, _job(), "dependency missing")

    assert _ctx.category is FailureCategory.DEPENDENCY_FAILURE
    assert action.strategy is RecoveryStrategy.REGENERATE_PLAN
    assert action.should_retry is True


def test_module_not_found_is_routed_to_dependency():
    """The fix, pinned: the DEPENDENCY branch lists "module not found" as its own
    keyword, but it used to sit BELOW the SKILL branch — which lists bare
    "not found" and matched first — so the keyword was unreachable and a missing
    Python module was diagnosed as a missing SKILL (ADD_DEBUG_SKILL instead of a
    regenerated plan). The dependency check now runs first."""
    engine = RecoveryEngine()

    assert (
        engine._categorize_failure("module not found")
        is FailureCategory.DEPENDENCY_FAILURE
    )


def test_the_python_exception_name_is_routed_to_dependency():
    """`ModuleNotFoundError` lowercases to one token with no space, so it matches
    neither "module not found" nor "not found" — and, the subtle part, not
    "model" either: "module" is m-o-d-u-l-e and "model" is m-o-d-e-l, so the
    MODEL branch's substring test fails too. It used to return UNKNOWN and fall
    through to generic retry-with-backoff. Verified by direct call in the same
    process as a full pytest run, before and after, plus the loaded module's
    file. The keyword is the lowercased name, not the display form."""
    engine = RecoveryEngine()

    assert (
        engine._categorize_failure("ModuleNotFoundError")
        is FailureCategory.DEPENDENCY_FAILURE
    )


def test_quota_exceeded_is_rate_limit_not_cost_limit():
    """MEASURED, REPORTED — a deliberate ambiguity, pinned: the RATE_LIMIT branch
    claims "quota exceeded" and sits ABOVE the COST_LIMIT branch, so that string
    is a rate limit and the job is retried with backoff. An API quota genuinely
    is a rate limit, so this is defensible; pinned so any future reordering has
    to decide it consciously rather than by accident."""
    engine = RecoveryEngine()

    assert engine._categorize_failure("quota exceeded") is FailureCategory.RATE_LIMIT
    assert (
        engine._categorize_failure("cost budget exceeded") is FailureCategory.COST_LIMIT
    )


def test_cost_limit_escalates_and_does_not_retry():
    """MEASURED: cost is an operator decision, not a technical one — the engine
    refuses to retry a job that already burned through its budget."""
    engine = RecoveryEngine()
    action, _ = _action(engine, _job(), "cost budget exceeded")

    assert action.strategy is RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


def test_permission_failure_escalates_and_does_not_retry():
    engine = RecoveryEngine()
    action, _ = _action(engine, _job(), "permission denied")

    assert action.strategy is RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


# --- execute_recovery's strategy-specific mutations ------------------------------------------------


def test_executing_a_refusal_marks_the_job_failed_with_the_description():
    """`should_retry=False` is the engine's "stop" and it is executed literally:
    FAILED + the action's description becomes the job's error. No retry counter
    movement, no status of RETRYING."""
    engine = RecoveryEngine()
    job = _job()
    action, _ctx = _action(engine, job, "permission denied")

    assert engine.execute_recovery(_ctx, action) is False
    assert job.status is JobStatus.FAILED
    assert job.error == action.description
    assert job.retry_count == 0


def test_executing_a_retry_sets_retrying_and_bumps_the_counter():
    engine = RecoveryEngine()
    job = _job()
    action, _ctx = _action(engine, job, "timeout")

    assert engine.execute_recovery(_ctx, action) is True
    assert job.status is JobStatus.RETRYING
    assert job.retry_count == 1


def test_executing_reassignment_clears_the_agent():
    """MEASURED: REASSIGN_AGENT sets agent_id to None (the queue picks a new
    one), and it is the ONLY strategy that clears a field rather than writing
    one — RETRY_DIFFERENT_MODEL/HARNESS write "fallback", REGENERATE_PLAN
    increments a counter."""
    engine = RecoveryEngine()
    job = _job()
    job.agent_id = "agent-1"
    action, _ctx = _action(engine, job, "subagent died")

    engine.execute_recovery(_ctx, action)

    assert job.agent_id is None


def test_executing_a_skill_addition_appends_debugging_once():
    engine = RecoveryEngine()
    job = _job(skills=("coding",))
    action, _ctx = _action(engine, job, "skill not found")

    engine.execute_recovery(_ctx, action)

    assert job.plan.required_skills.count("debugging") == 1


def test_executing_a_plan_regeneration_increments_the_counter():
    engine = RecoveryEngine()
    job = _job(regen=0)
    action, _ctx = _action(engine, job, "dependency missing")

    engine.execute_recovery(_ctx, action)

    assert job.plan.regeneration_count == 1

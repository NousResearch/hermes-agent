"""The harness resolver's selection layer — candidate filtering, the scoring
ladder, and the required-capability derivation. The baseline put this module at
58%; it decides WHICH engine runs a task, and the permission gates it consults
are the same fail-closed ExecutionConfig the executor enforces.
"""

from __future__ import annotations

from autoschedule.config.schema import ExecutionConfig
from autoschedule.intelligence.harness_resolver import (
    HarnessProfile,
    HarnessResolver,
    HarnessResolverConfig,
)
from autoschedule.models import Task, TaskSource, TaskType, VerificationType


def _task(**ov) -> Task:
    kw = dict(
        project_id="p",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="m:1",
        task_type=TaskType.FEATURE,  # UNKNOWN is supported by NO profile
    )
    kw.update(ov)
    return Task.create(**kw)


def _profile(harness_id: str = "h1", **ov) -> HarnessProfile:
    kw = dict(
        harness_id=harness_id,
        name=harness_id,
        capabilities=["coding", "terminal", "file_ops", "git"],
        supported_languages=["python", "typescript"],
        supported_frameworks=["django", "react"],
        supported_task_types=[
            TaskType.FEATURE,
            TaskType.BUG,
            TaskType.TECH_DEBT,
            TaskType.TESTING,
            TaskType.REFACTORING,
            TaskType.DOCUMENTATION,
        ],
        has_network_access=False,
        is_isolated=False,
        is_local=True,
        available=True,
        estimated_cost_per_minute=0.01,
        historical_success_rate=1.0,
        max_parallel_jobs=2,
    )
    kw.update(ov)
    return HarnessProfile(**kw)


def _resolver(profiles: list[HarnessProfile], **cfg) -> HarnessResolver:
    """A resolver whose registry is exactly these profiles (no built-ins)."""
    resolver = HarnessResolver(HarnessResolverConfig(**cfg))
    resolver._profiles = {p.harness_id: p for p in profiles}
    return resolver


# --- candidate filtering ----------------------------------------------------------


def test_an_unavailable_harness_is_not_a_candidate():
    resolver = _resolver(
        [_profile("up", available=True), _profile("down", available=False)]
    )

    candidates = resolver._get_candidates(_task())

    assert [p.harness_id for p in candidates] == ["up"]


def test_an_unsupported_task_type_is_not_a_candidate():
    docs_only = _profile("docs", supported_task_types=[TaskType.DOCUMENTATION])
    resolver = _resolver([docs_only])

    candidates = resolver._get_candidates(_task(task_type=TaskType.FEATURE))

    assert candidates == []


def test_an_unsupported_language_is_not_a_candidate():
    resolver = _resolver([_profile("py", supported_languages=["python"])])

    assert resolver._get_candidates(_task(), {"languages": ["python"]}) != []
    assert resolver._get_candidates(_task(), {"languages": ["rust"]}) == []


def test_an_unsupported_framework_is_not_a_candidate():
    resolver = _resolver([_profile("dj", supported_frameworks=["django"])])

    assert resolver._get_candidates(_task(), {"frameworks": ["django"]}) != []
    assert resolver._get_candidates(_task(), {"frameworks": ["rails"]}) == []


def test_network_permission_requires_the_harness_to_have_network():
    online = _profile("online", has_network_access=True)
    offline = _profile("offline", has_network_access=False)
    resolver = _resolver([online, offline])
    config = ExecutionConfig(allow_network=True)

    candidates = resolver._get_candidates(_task(), None, config)

    assert [p.harness_id for p in candidates] == ["online"]


def test_isolated_harnesses_can_run_destructive_tasks():
    """The allow_destructive branch is a no-op 'pass' — so destructive tasks do
    NOT restrict candidates today. Pinned as measured behavior."""
    isolated = _profile("iso", is_isolated=True)
    plain = _profile("plain", is_isolated=False)
    resolver = _resolver([isolated, plain])
    config = ExecutionConfig(allow_destructive=True)

    candidates = resolver._get_candidates(_task(), None, config)

    # Both remain: the branch is unfinished, not restrictive.
    assert {p.harness_id for p in candidates} == {"iso", "plain"}


# --- the no-candidate fallback ------------------------------------------------------


def test_resolve_falls_back_to_hermes_native():
    native = _profile("hermes_native", supported_task_types=[TaskType.DOCUMENTATION])
    other = _profile("other", supported_task_types=[TaskType.DOCUMENTATION])
    resolver = _resolver([native, other])

    # A FEATURE task is supported by NEITHER profile, so there are no
    # candidates — and the fallback is the documented default, not a crash.
    chosen = resolver.resolve_harness(_task(task_type=TaskType.FEATURE))

    assert chosen.harness_id == "hermes_native"


# --- the scoring ladder ----------------------------------------------------------------


def test_isolation_preference_adds_and_penalizes():
    plain = _profile("plain", is_isolated=False)
    iso = _profile("iso", is_isolated=True)

    on = _resolver([plain, iso], prefer_isolated=True)
    off = _resolver([plain, iso], prefer_isolated=False)

    # With the preference ON, the isolated harness outranks the plain one.
    assert on.resolve_harness(_task()).harness_id == "iso"
    # With it OFF, the +20/-10 spread disappears and the other terms decide.
    plain_score = off._score_candidates([plain], _task())[0][1]
    iso_score = off._score_candidates([iso], _task())[0][1]
    assert iso_score == plain_score


def test_local_preference_is_the_documented_fifteen():
    local = _profile("local", is_local=True)
    remote = _profile("remote", is_local=False)
    resolver = _resolver([local, remote], prefer_local=True)

    local_score = resolver._score_candidates([local], _task())[0][1]
    remote_score = resolver._score_candidates([remote], _task())[0][1]

    assert local_score - remote_score == 15.0


def test_cost_optimization_prefers_the_cheaper_harness():
    cheap = _profile("cheap", estimated_cost_per_minute=0.001)
    pricey = _profile("pricey", estimated_cost_per_minute=0.02)
    resolver = _resolver([cheap, pricey], cost_optimization=True)

    cheap_score = resolver._score_candidates([cheap], _task())[0][1]
    pricey_score = resolver._score_candidates([pricey], _task())[0][1]

    # max(0, 15 - cost*1000): 0.001 -> 14, 0.02 -> max(0, -5) = 0. A 14-point
    # spread between the two, and the term never goes negative.
    assert cheap_score - pricey_score == 14.0


def test_cost_optimization_clamps_at_zero():
    ruinous = _profile("ruinous", estimated_cost_per_minute=1.0)
    resolver = _resolver([ruinous])

    score = resolver._score_candidates([ruinous], _task())[0][1]

    # The cost term is floored at 0, never negative — the score itself still
    # has the success-rate and capacity terms.
    assert score >= 0


def test_historical_success_rate_is_twenty_points():
    reliable = _profile("reliable", historical_success_rate=1.0)
    flaky = _profile("flaky", historical_success_rate=0.5)
    resolver = _resolver([reliable, flaky])

    assert (
        resolver._score_candidates([reliable], _task())[0][1]
        - resolver._score_candidates([flaky], _task())[0][1]
        == 10.0
    )


def test_language_match_is_fifteen_scaled_by_coverage():
    partial = _profile("py", supported_languages=["python"])
    full = _profile("multi", supported_languages=["python", "typescript"])
    resolver = _resolver([partial, full])

    partial_score = resolver._score_candidates(
        [partial], _task(), {"languages": ["python", "typescript"]}
    )[0][1]
    full_score = resolver._score_candidates(
        [full], _task(), {"languages": ["python", "typescript"]}
    )[0][1]

    # 1/2 vs 2/2 of the 15-point language term.
    assert full_score - partial_score == 7.5


def test_capability_match_is_twenty_points_scaled():
    capable = _profile(
        "capable", capabilities=["coding", "terminal", "file_ops", "git"]
    )
    partial = _profile("partial", capabilities=["coding"])
    resolver = _resolver([capable, partial])

    capable_score = resolver._score_candidates([capable], _task())[0][1]
    partial_score = resolver._score_candidates([partial], _task())[0][1]

    # FEATURE requires 5 capabilities (the base four PLUS repository_aware):
    # 4/5 vs 1/5 of the 20-point term = 12.
    assert capable_score - partial_score == 12.0


def test_parallel_capacity_is_capped_at_four():
    small = _profile("small", max_parallel_jobs=2)
    huge = _profile("huge", max_parallel_jobs=50)
    resolver = _resolver([small, huge])

    assert (
        resolver._score_candidates([huge], _task())[0][1]
        - resolver._score_candidates([small], _task())[0][1]
        == 4.0  # min(50,4)*2 - min(2,4)*2
    )


def test_the_score_never_goes_negative():
    """The -10 isolation penalty plus zero everywhere else must floor at 0, not
    go negative — with NO capabilities the capability term contributes nothing,
    so the raw sum is exactly the -10 penalty."""
    penalised = _profile(
        "penalised",
        capabilities=[],
        is_isolated=False,
        is_local=False,
        estimated_cost_per_minute=1.0,
        historical_success_rate=0.0,
        max_parallel_jobs=0,
    )
    resolver = _resolver([penalised], prefer_isolated=True)

    score = resolver._score_candidates([penalised], _task())[0][1]

    assert score == 0.0  # max(0, score) holds even with the -10 isolation penalty


def test_resolve_with_an_empty_registry_fails_closed():
    """MEASURED, REPORTED: resolve_harness's fallback evaluates
    next(iter(self._profiles.values())) as the .get() default — EAGERLY — so an
    EMPTY registry raises StopIteration instead of returning None or a clear
    error. A resolver with no harnesses at all cannot answer, and it says so by
    crashing rather than inventing one."""
    resolver = _resolver([])

    import pytest

    with pytest.raises(StopIteration):
        resolver.resolve_harness(_task())


# --- required capabilities ----------------------------------------------------------


def test_the_base_capability_set():
    resolver = _resolver([])

    caps = resolver._get_required_capabilities(_task(task_type=TaskType.DOCUMENTATION))

    assert caps[:4] == ["coding", "terminal", "file_ops", "git"]


def test_repository_aware_is_added_for_code_changing_types():
    resolver = _resolver([])

    for task_type in (TaskType.FEATURE, TaskType.BUG, TaskType.REFACTORING):
        caps = resolver._get_required_capabilities(_task(task_type=task_type))
        assert "repository_aware" in caps


def test_deployment_adds_container_isolation_and_network():
    resolver = _resolver([])

    caps = resolver._get_required_capabilities(_task(task_type=TaskType.DEPLOYMENT))

    for cap in ("container", "isolation", "network"):
        assert cap in caps


def test_security_adds_isolation():
    resolver = _resolver([])

    caps = resolver._get_required_capabilities(_task(task_type=TaskType.SECURITY))

    assert "isolation" in caps


def test_verification_requirements_add_terminal():
    """A type_check/lint/build requirement means the harness must be able to
    RUN a command, not just write files."""
    resolver = _resolver([])

    caps = resolver._get_required_capabilities(
        _task(
            task_type=TaskType.TESTING,
            verification_requirements=[VerificationType.LINT],
        )
    )

    assert "terminal" in caps


# --- registry ----------------------------------------------------------------------


def test_built_in_harnesses_are_registered_by_default():
    resolver = HarnessResolver()

    ids = {p.harness_id for p in resolver.list_harnesses()}

    assert "hermes_native" in ids
    assert "docker_isolated" in ids
    assert resolver.get_harness_profile("hermes_native") is not None
    assert resolver.get_harness_profile("nope") is None


def test_register_harness_adds_a_default_profile():
    resolver = HarnessResolver()
    from autoschedule.intelligence.harness_resolver import HermesNativeHarness

    harness = HermesNativeHarness()
    resolver.register_harness(harness)

    profile = resolver.get_harness_profile(harness.harness_id)

    assert profile is not None
    assert profile.harness_id == harness.harness_id

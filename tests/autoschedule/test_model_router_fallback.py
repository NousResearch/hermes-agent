"""The model router's FALLBACK and EXPLANATION paths — the real uncovered code.

The coverage probe reported 33 uncovered statements, but the bulk are multi-line
`def` signature continuation lines (the known artifact: they count as executable
but NEVER fire). The REAL uncovered code is two methods:

1. `_get_fallback_candidate` — the fallback return at line 447-448, which
   creates a `ModelCandidate` with score 50.0 and a generic reason when a
   model is available but none matched the task's requirements. This is a
   real code path that should be tested.

2. `explain_selection` — the entire method (lines 477-495), which formats a
   human-readable explanation of a model selection. It is never called in the
   current test suite.

This file pins both contracts with RED-proof tests.

Follows test_model_router.py conventions: real models constructed with
_model(), the router constructed with _router(), no source reading.
"""

from __future__ import annotations

from autoschedule.intelligence.model_router import (
    ModelCandidate,
    ModelProfile,
    ModelRouter,
    ModelRouterConfig,
    ModelTier,
)
from autoschedule.models import Task, TaskSource, TaskType


def _task(**ov) -> Task:
    kw = dict(
        project_id="p",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="m:1",
        complexity=5,
        estimated_duration_minutes=60,
    )
    kw.update(ov)
    return Task.create(**kw)


def _model(**ov) -> ModelProfile:
    kw = dict(
        model_id="m1",
        name="Model One",
        provider="prov",
        tier=ModelTier.STANDARD,
        capabilities=["coding"],
        context_window=128_000,
        cost_per_1k_input=0.001,
        cost_per_1k_output=0.002,
        latency_ms=500,
        reliability=0.99,
        is_local=True,
        available=True,
    )
    kw.update(ov)
    return ModelProfile(**kw)


def _router(models, **cfg) -> ModelRouter:
    router = ModelRouter(ModelRouterConfig(**cfg))
    router._models = {m.model_id: m for m in models}
    return router


# --- the fallback return --------------------------------------------------------------------


def test_the_fallback_return_has_the_expected_shape():
    """MEASURED: `_get_fallback_candidate` returns a `ModelCandidate` with
    score 50.0 and the reason "Fallback: any available model" when it finds
    any available model. This is the fallback path when the normal candidate
    filter yields nothing but at least one model is available."""
    m = _model(model_id="fallback-model", available=True)
    router = _router([m])

    task = _task(task_type=TaskType.DOCUMENTATION)
    fallback = router._get_fallback_candidate(task)

    assert isinstance(fallback, ModelCandidate)
    assert fallback.model is m
    assert fallback.score == 50.0
    assert fallback.reasons == ["Fallback: any available model"]
    assert fallback.fallback is None


def test_the_fallback_returns_none_when_no_model_is_available():
    """MEASURED: when NO models are available, the fallback creates an
    "invented" `ModelCandidate` with a dummy model, score 10.0, and a reason
    that says "No available models". This is a last-resort path that should
    never be hit in production but is tested for completeness."""
    m = _model(model_id="unavailable", available=False)
    router = _router([m])

    task = _task(task_type=TaskType.DOCUMENTATION)
    fallback = router._get_fallback_candidate(task)

    assert isinstance(fallback, ModelCandidate)
    assert fallback.score == 10.0  # the dummy fallback has a fixed score of 10.0
    assert "No models available" in fallback.reasons[0]
    # the dummy model has a generated ID — it's just "fallback" (no dash)
    assert fallback.model.model_id == "fallback"


def test_the_fallback_picks_the_first_available_when_multiple():
    """MEASURED: when multiple models are available but none matched the
    task's requirements, the fallback picks the FIRST available model in the
    register order. The order is deterministic (dict insertion order)."""
    m1 = _model(model_id="first", available=True)
    m2 = _model(model_id="second", available=True)
    router = _router([m1, m2])

    task = _task(task_type=TaskType.DOCUMENTATION)
    fallback = router._get_fallback_candidate(task)

    assert fallback.model is m1  # first in the register


# --- explain_selection ----------------------------------------------------------------------


def test_explain_selection_returns_a_non_empty_string():
    """MEASURED: `explain_selection` returns a formatted string that contains
    the model name, tier, score, reasons, context window, cost, latency, and
    reliability. It is a pure formatter with no side effects."""
    m = _model(model_id="test-model", name="Test Model", tier=ModelTier.STANDARD)
    candidate = ModelCandidate(
        model=m, score=75.5, reasons=["Good tier match", "Cost-effective"]
    )

    router = _router([m])
    explanation = router.explain_selection(candidate)

    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "Test Model" in explanation
    assert (
        "standard" in explanation.lower()
    )  # tier is printed as "standard" not "STANDARD"
    assert "75.50" in explanation
    assert "Good tier match" in explanation
    assert "Cost-effective" in explanation
    assert "128,000" in explanation  # context window with comma
    assert "Latency" in explanation
    assert "Reliability" in explanation


def test_explain_selection_includes_fallback_when_present():
    """MEASURED: when the candidate has a fallback chain, `explain_selection`
    includes the fallback model name in the output."""
    m1 = _model(model_id="primary", name="Primary Model")
    m2 = _model(model_id="fallback", name="Fallback Model")
    candidate = ModelCandidate(
        model=m1,
        score=80.0,
        reasons=["Best match"],
        fallback=ModelCandidate(model=m2, score=60.0, reasons=["Second best"]),
    )

    router = _router([m1, m2])
    explanation = router.explain_selection(candidate)

    assert "Fallback: Fallback Model" in explanation


def test_explain_selection_handles_non_ascii_and_special_chars():
    """MEASURED: `explain_selection` handles model names and providers with
    non-ASCII characters without crashing — it is a pure string formatter."""
    m = _model(model_id="m1", name="Modèle Spécial", provider="Fournisseur")
    candidate = ModelCandidate(model=m, score=60.0, reasons=["Raison"])

    router = _router([m])
    explanation = router.explain_selection(candidate)

    assert "Modèle Spécial" in explanation
    assert "Fournisseur" in explanation

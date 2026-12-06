"""F01: the budget bounds the evaluation's real work, not only the parsed tree's shape.

At 328af728 a scalar alias of a ``${...}``-bearing string was re-expanded at every reach and every
unresolved ref became its own ``Diagnostic``: 26 KB inside every budget dimension produced 3.6 M
diagnostics, 480 MiB and 22 s. Now (1) the scalar text a layer reaches, aliases included, is
bounded by ``max_bytes`` (for an alias-free document it never exceeds the raw bytes), (2) the
bytes ``${VAR}`` substitution inserts are bounded by ``max_bytes`` per layer and the expansion is
aborted as soon as they pass it, and (3) diagnostics are a set: a note carries no position, so a
repeated (code, layer, severity) adds nothing.
"""
from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import pytest

from hermes_cli.config_observer.evaluate import Evaluated, evaluate, measure
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import capture_env, capture_policy
from hermes_cli.config_observer.model import (
    Budget, Code, DeploymentDescriptor, Diagnostic, Layer, Ready, Reason, Severity, Unavailable)
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published
from tests.hermes_cli.config_observer.support import TEST_BUDGET, context

SECONDS = 3.0          # generous wall-clock ceiling for one acquisition on a loaded CI box
PEAK_BYTES = 32 << 20  # tracemalloc peak ceiling for one acquisition


def _bounded(fn):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        out = fn()
    finally:
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert elapsed < SECONDS, f"{elapsed:.2f}s"
    assert peak < PEAK_BYTES, f"{peak / 2**20:.1f} MiB"
    return out


def _budget_refusal(outcome) -> Code:
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.BUDGET_EXCEEDED, outcome
    (diag,) = outcome.diagnostics
    return diag.code


def test_the_reviewed_scalar_alias_amplification_is_refused_quickly(tmp_path):
    # The QA reproduction scaled to the TEST_BUDGET ceiling: 4.4 KB of refs aliased 800 times.
    s = "${UNSET_QA}" * 400
    text = f"s: &s '{s}'\nl: [" + ", ".join(["*s"] * 800) + "]\n"
    assert len(text) < TEST_BUDGET.max_bytes
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = _bounded(lambda: acquire_file(context(tmp_path)))
    assert _budget_refusal(outcome) is Code.EXPANDED_BYTES_EXCEEDED


def test_a_ref_free_scalar_alias_cannot_amplify_the_document_either(tmp_path):
    text = "s: &s '" + "x" * 30_000 + "'\nl: [" + ", ".join(["*s"] * 4_000) + "]\n"
    assert len(text) < TEST_BUDGET.max_bytes
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = _bounded(lambda: acquire_file(context(tmp_path)))
    assert _budget_refusal(outcome) is Code.EXPANDED_BYTES_EXCEEDED


def test_scalar_text_reached_is_measured_per_reach_at_the_byte_budget_boundary():
    s = "x" * 10
    doc = {"a": s, "b": [s, s]}  # keys 'a','b' (2) + three reaches of s (30) = 32 characters
    budget = Budget(max_bytes=32, max_nodes=100, max_depth=8, max_aliases=8)
    assert measure(doc, budget, Layer.USER) is None
    tight = Budget(max_bytes=31, max_nodes=100, max_depth=8, max_aliases=8)
    assert [d.code for d in measure(doc, tight, Layer.USER).diagnostics] == [Code.EXPANDED_BYTES_EXCEEDED]


def test_an_alias_free_document_within_the_raw_byte_budget_is_never_refused_for_its_text(tmp_path):
    text = "".join(f"k{i}: \"{'y' * 40}\\t${{UNSET_{i}}}\"\n" for i in range(1_000))  # escapes shrink
    budget = Budget(max_bytes=len(text.encode()), max_nodes=10_000, max_depth=8, max_aliases=1)
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = _bounded(lambda: acquire_file(context(tmp_path, budget=budget)))
    assert isinstance(outcome, Ready)


def test_env_substitution_bytes_are_bounded_and_the_expansion_stops_early(tmp_path):
    big = "v" * 40_000
    (tmp_path / "config.yaml").write_text("a: '" + "${BIG}" * 600 + "'\n", encoding="utf-8")  # 3.6 KB -> 24 MB unbounded
    outcome = _bounded(lambda: acquire_file(context(tmp_path, user_env={"BIG": big})))
    assert _budget_refusal(outcome) is Code.EXPANDED_BYTES_EXCEEDED
    assert outcome.diagnostics[0].layer is Layer.USER


def test_managed_substitution_is_bounded_on_its_own_layer(tmp_path):
    home, managed = tmp_path / "h", tmp_path / "m"
    home.mkdir()
    managed.mkdir()
    (managed / "config.yaml").write_text("a: '" + "${BIG}" * 600 + "'\n", encoding="utf-8")
    ctx = context(home, managed_dir=managed, user_env={}, managed_env={"BIG": "v" * 40_000})
    outcome = _bounded(lambda: acquire_file(ctx))
    assert _budget_refusal(outcome) is Code.EXPANDED_BYTES_EXCEEDED
    assert outcome.diagnostics[0].layer is Layer.MANAGED


def test_substitution_exactly_at_the_budget_is_served(tmp_path):
    budget = Budget(max_bytes=1_000, max_nodes=100, max_depth=8, max_aliases=4)
    (tmp_path / "config.yaml").write_text("a: ${V}\nb: ${V}\n", encoding="utf-8")
    ok = acquire_file(context(tmp_path, user_env={"V": "z" * 500}, budget=budget))
    assert isinstance(ok, Ready) and ok.snapshot.document["b"] == "z" * 500
    over = acquire_file(context(tmp_path, user_env={"V": "z" * 501}, budget=budget))
    assert _budget_refusal(over) is Code.EXPANDED_BYTES_EXCEEDED


def test_diagnostics_are_a_set_of_code_layer_severity(tmp_path):
    home, managed = tmp_path / "h", tmp_path / "m"
    home.mkdir()
    managed.mkdir()
    user = "".join(f"u{i}: '${{UNSET_{i}}} ${{env:UNSET_E{i}}} ${{vault:x{i}}}'\n" for i in range(500))
    user += "model:\n  default: {model: m, junk1: 1, junk2: 2}\n"
    (home / "config.yaml").write_text(user, encoding="utf-8")
    (managed / "config.yaml").write_text("".join(f"m{i}: ${{UNSET_M{i}}}\n" for i in range(500)), encoding="utf-8")
    outcome = _bounded(lambda: acquire_file(context(home, managed_dir=managed)))
    assert isinstance(outcome, Ready)
    diagnostics = outcome.snapshot.diagnostics
    assert len(diagnostics) == len(set(diagnostics))
    assert set(diagnostics) == {
        Diagnostic(Code.ENV_REF_UNSET, Layer.USER, Severity.NOTE),
        Diagnostic(Code.ENV_REF_NON_ENV_SOURCE, Layer.USER, Severity.NOTE),
        Diagnostic(Code.MODEL_KEY_DISCARDED, Layer.USER, Severity.NOTE),
        Diagnostic(Code.ENV_REF_UNSET, Layer.MANAGED, Severity.NOTE),
    }


def test_at_the_test_budget_ceiling_the_worst_alias_free_document_stays_cheap(tmp_path):
    line = "k{0:05d}: '" + "${{U}}" * 20 + "'\n"
    text = "".join(line.format(i) for i in range(TEST_BUDGET.max_bytes // len(line.format(0))))
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = _bounded(lambda: acquire_file(context(tmp_path)))
    assert isinstance(outcome, Ready) and len(outcome.snapshot.diagnostics) == 1


def test_a_published_document_is_bounded_by_the_same_rules():
    registry = PublishedLayers()
    budget = Budget(max_bytes=1_000, max_nodes=10_000, max_depth=8, max_aliases=4)
    publisher = LayerPublisher(kind="remote", ttl_seconds=60.0, budget=budget, clock=lambda: 0.0, registry=registry)
    s = "x" * 100
    ctx = context(Path("/nonexistent-home-r2"), user_env={"BIG": "v" * 2_000}, budget=budget,
                  deployment=DeploymentDescriptor(kind="remote", origin="o", instance="i"))
    publisher.publish(ctx.scope.home_key, profile="default", origin="o", instance="i",
                      document={"l": [s] * 20}, generation=(1,), expected_epoch=0, confirmed_at=0.0)
    assert peek_published(ctx, registry=registry, clock=lambda: 0.0) == Unavailable(Reason.BUDGET_EXCEEDED)
    publisher.publish(ctx.scope.home_key, profile="default", origin="o", instance="i",
                      document={"a": "${BIG}"}, generation=(2,), expected_epoch=0, confirmed_at=0.0)
    refused = peek_published(ctx, registry=registry, clock=lambda: 0.0)
    assert _budget_refusal(refused) is Code.EXPANDED_BYTES_EXCEEDED


def test_a_worker_document_reaching_too_much_text_is_the_owners_input_error():
    s = "w" * 1_000
    budget = Budget(max_bytes=10_000, max_nodes=1_000, max_depth=8, max_aliases=4)
    with pytest.raises(ValueError):
        capture_policy(ignore_user_config=False, worker_document={"l": [s] * 20}, budget=budget)


def test_evaluate_alone_bounds_substitution_too():
    budget = Budget(max_bytes=100, max_nodes=100, max_depth=8, max_aliases=4)
    out = evaluate({"a": "${V}${V}"}, {}, capture_env({"V": "q" * 60}, {}), budget)
    assert _budget_refusal(out) is Code.EXPANDED_BYTES_EXCEEDED
    ok = evaluate({"a": "${V}"}, {}, capture_env({"V": "q" * 60}, {}), budget)
    assert isinstance(ok, Evaluated) and ok.document["a"] == "q" * 60

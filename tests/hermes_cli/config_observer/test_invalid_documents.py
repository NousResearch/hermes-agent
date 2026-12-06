"""F01: a document the YAML loader or the value functions cannot build is a typed ``Unavailable``.

The candidate reviewed at 328af728 let ``ValueError``/``TypeError``/``KeyError`` escape
``acquire_file`` for scalars or keys the safe constructor cannot build (an impossible date, a bad
``!!int``, an unhashable compound key, ...), and the message quoted the document. Every such
failure is now an allowlisted code with no message: at parse time ``yaml_value`` (the layer's
``*_INVALID`` reason), in the value functions ``unsupported_value`` (``UNSUPPORTED_DOCUMENT``).
"""
from __future__ import annotations

import pytest

from hermes_cli.config_observer import evaluate as evaluate_mod
from hermes_cli.config_observer import file as file_mod
from hermes_cli.config_observer.evaluate import Evaluated, Parsed, evaluate, parse_layer
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import capture_env, capture_policy
from hermes_cli.config_observer.model import Budget, Code, Layer, Reason, Severity, Unavailable
from tests.hermes_cli.config_observer.support import TEST_BUDGET, context

SECRET = "sk-r2-not-for-output"

# Documents the safe constructor refuses with a non-YAMLError exception (proved on 328af728).
UNBUILDABLE = {
    "impossible_date": "a: 2026-13-45\n",
    "impossible_tz": "a: 2026-01-01T00:00:00+99:99\n",
    "int_over_the_digit_limit": "a: " + "9" * 5000 + "\n",
    "explicit_int": f"api_key: !!int {SECRET}\n",
    "explicit_float": f"a: !!float {SECRET}\n",
    "explicit_bool": f"a: !!bool {SECRET}\n",
    "explicit_timestamp": "a: !!timestamp 2026-99-99\n",
    "unhashable_compound_key": "? [[a, b], c]\n: v\n",
    "cycle_in_a_compound_key": "x: &a [1, {? *a : v}]\n",
}

# Documents that parse but that the model canon cannot process (str() of a huge hex int).
HUGE_HEX = "0x" + "F" * 9000
UNPROCESSABLE = {
    "nested_model_id": f"model:\n  default:\n    model: {HUGE_HEX}\n",
    "provider_id": f"model:\n  provider: {HUGE_HEX}\n",
}


def _layers(tmp_path, layer: str, text: str):
    home, managed = tmp_path / "home", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    ((home if layer == "user" else managed) / "config.yaml").write_text(text, encoding="utf-8")
    return context(home, managed_dir=managed)


def _assert_contentless(outcome: Unavailable) -> None:
    text = repr(outcome)
    assert SECRET not in text and "invalid literal" not in text and "unhashable" not in text
    for diag in outcome.diagnostics:
        assert isinstance(diag.code, Code) and diag.severity is Severity.ERROR


@pytest.mark.parametrize("name", sorted(UNBUILDABLE))
@pytest.mark.parametrize("layer, reason", [("user", Reason.USER_INVALID), ("managed", Reason.MANAGED_INVALID)])
def test_a_value_the_loader_cannot_build_is_the_layers_invalid_reason(tmp_path, name, layer, reason):
    outcome = acquire_file(_layers(tmp_path, layer, UNBUILDABLE[name]))  # must not raise
    assert isinstance(outcome, Unavailable) and outcome.reason is reason
    assert [d.code for d in outcome.diagnostics] == [Code.YAML_VALUE]
    assert outcome.diagnostics[0].layer is Layer(layer)
    _assert_contentless(outcome)


@pytest.mark.parametrize("name", sorted(UNPROCESSABLE))
@pytest.mark.parametrize("layer", ["user", "managed"])
def test_a_value_the_canon_cannot_process_is_an_unsupported_document(tmp_path, name, layer):
    outcome = acquire_file(_layers(tmp_path, layer, UNPROCESSABLE[name]))  # must not raise
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.UNSUPPORTED_DOCUMENT
    assert [(d.code, d.layer) for d in outcome.diagnostics] == [(Code.UNSUPPORTED_VALUE, Layer(layer))]
    _assert_contentless(outcome)


def test_any_loader_exception_is_contained_without_its_message(monkeypatch):
    def explode(_text):
        raise RuntimeError(f"loader bug quoting {SECRET}")

    monkeypatch.setattr(evaluate_mod.hermes_yaml, "safe_load_observer", explode)
    refused = parse_layer(b"a: 1\n", Layer.MANAGED, TEST_BUDGET)
    assert isinstance(refused, Unavailable) and refused.reason is Reason.MANAGED_INVALID
    assert [d.code for d in refused.diagnostics] == [Code.YAML_VALUE]
    _assert_contentless(refused)


@pytest.mark.parametrize("stage", ["expand_env_refs", "normalize_model_section", "overlay_managed_layer", "freeze"])
def test_any_value_function_exception_is_contained_without_its_message(monkeypatch, stage):
    def explode(*_a, **_k):
        raise RuntimeError(f"value function bug quoting {SECRET}")

    monkeypatch.setattr(evaluate_mod, stage, explode)
    outcome = evaluate({"model": {"default": "m"}}, {"display": {"m": 1}}, capture_env({}, {}), TEST_BUDGET)
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.UNSUPPORTED_DOCUMENT
    assert [d.code for d in outcome.diagnostics] == [Code.UNSUPPORTED_VALUE]
    _assert_contentless(outcome)


def _deep(depth: int) -> dict:
    doc = leaf = {}
    for _ in range(depth):
        leaf["a"] = {}
        leaf = leaf["a"]
    return doc


def test_a_worker_document_deeper_than_the_interpreter_is_the_owners_value_error():
    generous = Budget(max_bytes=10**6, max_nodes=10**6, max_depth=10**6, max_aliases=1)
    with pytest.raises(ValueError):  # never a RecursionError out of the freeze
        capture_policy(ignore_user_config=False, worker_document=_deep(5_000), budget=generous)


def test_a_worker_document_that_cannot_be_thawed_is_typed(tmp_path, monkeypatch):
    def too_deep(_doc):
        raise RecursionError

    ctx = context(tmp_path, worker_document={"a": 1})
    monkeypatch.setattr(file_mod, "thaw", too_deep)
    outcome = acquire_file(ctx)
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.BUDGET_EXCEEDED
    assert [d.code for d in outcome.diagnostics] == [Code.DEPTH_EXCEEDED]


def test_valid_documents_still_parse_and_evaluate():
    parsed = parse_layer(b"a: 2026-01-02\nb: !!int 7\nc: 0x10\n", Layer.USER, TEST_BUDGET)
    assert isinstance(parsed, Parsed)
    out = evaluate(parsed.root, {}, capture_env({}, {}), TEST_BUDGET)
    assert isinstance(out, Evaluated) and (out.document["b"], out.document["c"]) == (7, 16)

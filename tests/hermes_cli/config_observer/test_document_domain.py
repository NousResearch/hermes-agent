"""F01: the observer's YAML domain, deep immutability, cycle refusal and explicit budgets.

The spike this replaces left a nested ``!!set`` mutable after freezing, let a cyclic alias escape
as ``RecursionError`` and had no node/depth/alias budget. Every refusal here is a typed
``Unavailable`` whose diagnostics are allowlisted codes (never exception text or document content).
"""
from __future__ import annotations

import datetime

import pytest

import hermes_yaml
from hermes_cli.config_observer.evaluate import Evaluated, Parsed, evaluate, measure, parse_layer
from hermes_cli.config_observer.inputs import capture_env
from hermes_cli.config_observer.errors import ObserverConfigUnavailable, require
from hermes_cli.config_observer.model import Budget, Code, FrozenList, Layer, Reason, Unavailable, freeze, thaw
from tests.hermes_cli.config_observer.support import TEST_BUDGET

NO_ENV = capture_env({}, {})


def _evaluated(text: str, budget: Budget = TEST_BUDGET):
    parsed = parse_layer(text.encode(), Layer.USER, budget)
    assert isinstance(parsed, Parsed), parsed
    return evaluate(parsed.root, {}, NO_ENV, budget)


def _codes(outcome) -> list:
    return [d.code for d in outcome.diagnostics]


# --- domain and immutability ----------------------------------------------------------------

def test_nested_yaml_set_is_frozen():
    result = _evaluated("a:\n  b: !!set {x, z}\n")
    assert isinstance(result, Evaluated)
    inner = result.document["a"]["b"]
    assert isinstance(inner, frozenset) and inner == frozenset({"x", "z"})
    with pytest.raises(AttributeError):
        inner.add("w")


def test_every_container_level_refuses_mutation():
    result = _evaluated("a:\n  b: [1, {c: [2, 3]}]\n  d: {e: f}\n")
    doc = result.document
    with pytest.raises(TypeError):
        doc["new"] = 1
    with pytest.raises(TypeError):
        doc["a"]["d"]["e"] = "g"
    with pytest.raises(AttributeError):
        doc["a"]["b"].append(4)
    with pytest.raises(TypeError):
        doc["a"]["b"][1]["c"][0] = 9
    assert isinstance(doc["a"]["b"], FrozenList)


def test_every_type_the_safe_loader_builds_is_admitted_and_frozen():
    text = ("omap: !!omap [ {x: 1}, {y2: 2} ]\npairs: !!pairs [ {k: 1}, {k: 2} ]\nbin: !!binary aGVsbG8=\n"
            "day: 2026-01-02\nstamp: 2026-01-02T03:04:05Z\nflt: .inf\n? [p, q]\n: compound\n")
    result = _evaluated(text)
    doc = result.document
    assert dict(doc["omap"]) == {"x": 1, "y2": 2}
    assert doc["pairs"] == (("k", 1), ("k", 2))
    assert doc["bin"] == b"hello"
    assert doc["day"] == datetime.date(2026, 1, 2)
    assert doc["stamp"].year == 2026
    assert doc[("p", "q")] == "compound"


def test_yaml_11_policy_and_duplicate_key_refusal_match_the_shared_loader():
    result = _evaluated("on: yes\nflag: off\n")
    assert dict(result.document) == hermes_yaml.safe_load("on: yes\nflag: off\n") == {True: True, "flag": False}
    refused = parse_layer(b"a: 1\na: 2\n", Layer.USER, TEST_BUDGET)
    assert isinstance(refused, Unavailable) and refused.reason is Reason.USER_INVALID
    assert refused.diagnostics[0].code is Code.YAML_DUPLICATE_KEY
    assert refused.diagnostics[0].line == 2


def test_type_outside_the_domain_is_a_typed_refusal():
    refused = measure({"a": [object()]}, TEST_BUDGET, Layer.USER)
    assert isinstance(refused, Unavailable) and refused.reason is Reason.UNSUPPORTED_DOCUMENT
    assert _codes(refused) == [Code.UNSUPPORTED_TYPE]


def test_thaw_returns_a_private_mutable_copy_with_the_original_shapes():
    original = {"a": [1, {"b": {2, 3}}], "t": ("x", "y")}
    frozen = freeze(original)
    thawed = thaw(frozen)
    assert thawed == original and isinstance(thawed["t"], tuple) and isinstance(thawed["a"], list)
    thawed["a"].append(9)
    assert frozen["a"] == (1, {"b": frozenset({2, 3})})


# --- cycles ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["x: &a [*a]\n", "x: &a {k: *a}\n", "x: &a [1, {y: *a}]\n"])
def test_cyclic_alias_is_refused_before_any_recursion(text):
    parsed = parse_layer(text.encode(), Layer.USER, TEST_BUDGET)
    refused = evaluate(parsed.root, {}, NO_ENV, TEST_BUDGET)
    assert isinstance(refused, Unavailable) and refused.reason is Reason.UNSUPPORTED_DOCUMENT
    assert _codes(refused) == [Code.CYCLE]


def test_cycle_in_the_managed_layer_is_refused_with_its_layer():
    parsed = parse_layer(b"x: &a [*a]\n", Layer.MANAGED, TEST_BUDGET)
    refused = evaluate({}, parsed.root, NO_ENV, TEST_BUDGET)
    assert refused.diagnostics[0].layer is Layer.MANAGED


# --- budgets: exact boundaries --------------------------------------------------------------

def _budget(**changes) -> Budget:
    values = dict(max_bytes=TEST_BUDGET.max_bytes, max_nodes=TEST_BUDGET.max_nodes,
                  max_depth=TEST_BUDGET.max_depth, max_aliases=TEST_BUDGET.max_aliases)
    values.update(changes)
    return Budget(**values)


def test_budget_has_no_defaults_and_rejects_non_positive_values():
    with pytest.raises(TypeError):
        Budget()  # type: ignore[call-arg]
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            _budget(max_nodes=bad)


def test_byte_budget_boundary():
    data = b"a: 1\n"
    assert isinstance(parse_layer(data, Layer.USER, _budget(max_bytes=len(data))), Parsed)
    refused = parse_layer(data, Layer.USER, _budget(max_bytes=len(data) - 1))
    assert refused.reason is Reason.BUDGET_EXCEEDED and _codes(refused) == [Code.BYTES_EXCEEDED]


def test_node_budget_boundary():
    doc = {"a": [1, 2], "b": "c"}  # root + keys a,b + list + 1,2 + "c" = 7 nodes
    assert measure(doc, _budget(max_nodes=7), Layer.USER) is None
    refused = measure(doc, _budget(max_nodes=6), Layer.USER)
    assert refused.reason is Reason.BUDGET_EXCEEDED and _codes(refused) == [Code.NODES_EXCEEDED]


def test_depth_budget_boundary():
    doc = {"a": {"b": {"c": 1}}}  # root depth 1 ... leaf 1 at depth 4
    assert measure(doc, _budget(max_depth=4), Layer.USER) is None
    assert _codes(measure(doc, _budget(max_depth=3), Layer.USER)) == [Code.DEPTH_EXCEEDED]


def test_alias_budget_boundary():
    parsed = parse_layer(b"base: &b {k: v}\none: *b\ntwo: *b\n", Layer.USER, TEST_BUDGET)
    assert measure(parsed.root, _budget(max_aliases=2), Layer.USER) is None
    assert _codes(measure(parsed.root, _budget(max_aliases=1), Layer.USER)) == [Code.ALIASES_EXCEEDED]


def test_alias_amplification_is_refused_by_the_node_budget():
    lines = ["l0: &l0 [x, x, x, x, x, x, x, x, x, x]"]
    for i in range(1, 9):
        lines.append(f"l{i}: &l{i} [" + ", ".join([f"*l{i - 1}"] * 10) + "]")
    data = ("\n".join(lines) + "\n").encode()
    parsed = parse_layer(data, Layer.USER, TEST_BUDGET)
    refused = measure(parsed.root, _budget(max_aliases=10**9), Layer.USER)
    assert refused.reason is Reason.BUDGET_EXCEEDED and _codes(refused) == [Code.NODES_EXCEEDED]


def test_nesting_deeper_than_the_interpreter_allows_is_typed_not_recursion_error():
    depth = 5_000
    data = ("a: " + "[" * depth + "]" * depth + "\n").encode()
    generous = _budget(max_bytes=len(data), max_nodes=10**6, max_depth=10**6)
    parsed = parse_layer(data, Layer.USER, generous)
    outcome = parsed if isinstance(parsed, Unavailable) else evaluate(parsed.root, {}, NO_ENV, generous)
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.BUDGET_EXCEEDED
    assert _codes(outcome) == [Code.DEPTH_EXCEEDED]


# --- diagnostics are values without content -------------------------------------------------

def test_syntax_error_diagnostic_has_position_but_no_document_content():
    secret = "sk-synthetic-observer-0123456789"
    refused = parse_layer(f"api_key: {secret}\nbad: [unclosed\n".encode(), Layer.USER, TEST_BUDGET)
    assert refused.reason is Reason.USER_INVALID
    diag = refused.diagnostics[0]
    assert diag.code is Code.YAML_SYNTAX and diag.line is not None and diag.column is not None
    assert secret not in repr(refused) and "unclosed" not in repr(refused)


def test_undecodable_bytes_are_an_encoding_diagnostic():
    refused = parse_layer(b"a: \xff\xfe\xfa\n", Layer.MANAGED, TEST_BUDGET)
    assert refused.reason is Reason.MANAGED_INVALID and _codes(refused) == [Code.ENCODING]


def test_require_raises_a_catchable_typed_error_never_system_exit():
    with pytest.raises(ObserverConfigUnavailable) as caught:
        require(Unavailable(Reason.USER_INVALID))
    assert caught.value.reason is Reason.USER_INVALID
    assert not isinstance(caught.value, SystemExit)

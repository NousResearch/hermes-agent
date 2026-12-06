"""The observer reads every document exactly as the writer's ``hermes_yaml.safe_load`` does.

Same parser order (C first, pure only after a ``YAMLError``) and the same YAML version policy, so a
``%YAML`` directive, a YAML 1.1 boolean/octal or a C-rejected document never reads differently.
Where the writer accepts, the observer value is equal (type-strict); where it raises, the observer
is a typed ``Unavailable``. The observer never emits while doing so.
"""
from __future__ import annotations

import warnings

import hermes_yaml
import pytest

from hermes_cli.config_observer.evaluate import Parsed, parse_layer
from hermes_cli.config_observer.model import Code, Layer, Reason, Unavailable
from tests.hermes_cli.config_observer.support import TEST_BUDGET

_INVALID = {Layer.USER: Reason.USER_INVALID, Layer.MANAGED: Reason.MANAGED_INVALID}
DIRECTIVE = "%YAML 1.2\n---\nb: on\no: 010\n"
NO_MANTISSA = ["v: !!float e5\n", "v: !!float -e5\n", "v: !!float _e5\n"]


def _writer(text):
    """The writer's value, or the exception type it raises (its own warnings are not under test)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return True, hermes_yaml.safe_load(text)
        except Exception as exc:  # health: allow BLE001 -- the writer's failure is the expectation
            return False, type(exc)


def _canon(value):
    """Type-strict structural form: True != 1, 8 != 8.0, -0.0 != 0.0, nan == nan, order kept."""
    if isinstance(value, dict):
        return (type(value).__name__, tuple((_canon(k), _canon(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_canon(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (type(value).__name__, tuple(sorted(repr(_canon(item)) for item in value)))
    return (type(value).__name__, repr(value))


# QA r3 regressions (RED on f9a4ca76: the observer was pure-only and honoured %YAML 1.2, and a
# mantissa without digits was rewritten into a valid float).
@pytest.mark.parametrize("layer", [Layer.USER, Layer.MANAGED])
def test_yaml_directive_does_not_change_observer_value_vs_writer(layer):
    accepted, writer = _writer(DIRECTIVE)
    assert accepted and writer == {"b": True, "o": 8}
    parsed = parse_layer(DIRECTIVE.encode(), layer, TEST_BUDGET)
    assert isinstance(parsed, Parsed)
    assert _canon(parsed.root) == _canon(writer), "observer reads a %YAML 1.2 document differently"


@pytest.mark.parametrize("layer", [Layer.USER, Layer.MANAGED])
@pytest.mark.parametrize("text", NO_MANTISSA)
def test_float_without_mantissa_digits_is_unavailable_like_the_writer(layer, text):
    accepted, writer = _writer(text)
    assert not accepted and writer is ValueError
    result = parse_layer(text.encode(), layer, TEST_BUDGET)
    assert isinstance(result, Unavailable)
    assert result.reason is _INVALID[layer]
    assert [d.code for d in result.diagnostics] == [Code.YAML_VALUE]


_DIRECTIVES = {
    "none": "",
    "y11": "%YAML 1.1\n---\n",
    "y12": "%YAML 1.2\n---\n",
}
# libyaml rejects this flow mapping the pure parser accepts: the writer re-reads it pure, where a
# %YAML directive is honoured. The observer must take the same fallback with the same result.
_C_REJECTED = "u: [{url: http://h}]\n"
_SCALARS = [
    "y", "n", "Y", "N", "yes", "no", "on", "off", "On", "OFF", "true", "False", "~", "null", "",
    "010", "0o10", "-010", "0x1f", "0b101", "1_000", "08", "1:20", "1:20.5", "190:20:30",
    "1.5", ".5", "1.", "1e5", "1e06", "-1e-3", "+1E+2", "1.0e5", "1_0e2", ".inf", "-.Inf", ".NaN",
    "2001-12-14", "2001-12-14t21:59:43.10-05:00", "2001-12-14 21:59:43.10", "2002-1-1",
    "'on'", '"010"', "!!str on", "!!bool off", "!!int 010", "!!int 0o10", "!!float 1", "!!float 1e5",
    "!!float -1e06", "!!float e5", "!!float -e5", "!!float _e5", "!!float 1e", "!!float .e5",
    "!!float xe5", "!!timestamp 2001-12-14", "!!int x", "!!bool maybe",
]
_DOCUMENTS = [
    "base: &b {x: 1, y: off}\nderived:\n  <<: *b\n  y: on\n",
    "base: &b {x: 010}\nmore: &m {z: no}\nmix:\n  <<: [*b, *m]\n  w: 1e3\n",
    "a: &a [1, 010, yes]\nb: *a\n",
    "x: &a 1\ny: &a 2\nz: *a\n",
    "s: !!set {a, b}\no: !!omap [{a: 1}, {b: off}]\np: !!pairs [{a: 1}, {a: 2}]\n",
    "? [1, 2]\n: on\n",
    "x: 1\nx: 2\n",
    "k: [unclosed\n",
]


def _corpus():
    bodies = [f"v: {scalar}\n" for scalar in _SCALARS] + _DOCUMENTS
    for name, directive in _DIRECTIVES.items():
        for index, body in enumerate(bodies):
            yield pytest.param(directive + body, id=f"{name}-{index}")
            yield pytest.param(directive + body + _C_REJECTED, id=f"{name}-{index}-pure")


@pytest.mark.parametrize("text", list(_corpus()))
def test_observer_matches_the_writer_on_the_differential_corpus(capsys, text):
    accepted, writer = _writer(text)
    for layer in (Layer.USER, Layer.MANAGED):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = parse_layer(text.encode(), layer, TEST_BUDGET)
        assert not caught, "observer emitted a warning"
        if accepted:
            assert isinstance(result, Parsed), f"writer accepts, observer refused: {result!r}"
            assert _canon(result.root) == _canon(writer)
        else:
            assert isinstance(result, Unavailable), "writer raises, observer must refuse"
            assert result.reason is _INVALID[layer]
    streams = capsys.readouterr()
    assert not streams.out and not streams.err, "observer wrote to a stream"


def test_corpus_exercises_both_parsers_and_both_outcomes():
    # Guards the corpus itself: the directive changes the writer's value only after a C rejection,
    # and the corpus holds both writer acceptances and writer failures.
    assert _writer("%YAML 1.2\n---\nv: on\n" + _C_REJECTED) == (True, {"v": "on", "u": [{"url": "http://h"}]})
    assert _writer("%YAML 1.2\n---\nv: on\n") == (True, {"v": True})
    outcomes = {_writer(param.values[0])[0] for param in _corpus()}
    assert outcomes == {True, False}

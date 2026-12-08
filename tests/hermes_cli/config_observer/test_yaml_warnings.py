"""Parser warnings belong to the caller, never the observer or an unrelated writer."""
from __future__ import annotations

import copy
import sys
import threading
import warnings

import hermes_yaml
import pytest
import ruamel.yaml.main
from ruamel.yaml import YAML
from ruamel.yaml.error import MantissaNoDotYAML1_1Warning, ReusedAnchorWarning

from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.model import Ready, Reason, Unavailable
from tests.hermes_cli.config_observer.effects import EffectTrap
from tests.hermes_cli.config_observer.support import context

CASES = [
    ("password: &a SYNTHETIC_PRIVATE_9c74\nother: &a 2\nvalue: *a\n", 2, ReusedAnchorWarning),
    ("value: 1e06\n", 1000000.0, MantissaNoDotYAML1_1Warning),
]


def _context(tmp_path, layer, text):
    home, managed = tmp_path / "h", tmp_path / "m"
    home.mkdir()
    managed.mkdir()
    ((home if layer == "user" else managed) / "config.yaml").write_text(text, encoding="utf-8")
    return context(home, managed_dir=managed)


def _registries():
    return {name: copy.copy(getattr(mod, "__warningregistry__", {}))
            for name, mod in tuple(sys.modules.items()) if name.startswith("ruamel.yaml")}


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text,value,category", CASES, ids=["anchor", "exponent"])
@pytest.mark.parametrize("policy", ["default", "capture", "error"])
def test_observer_preserves_values_without_any_emission(tmp_path, capsys, layer, text, value, category, policy):
    ctx = _context(tmp_path, layer, text)
    with warnings.catch_warnings(record=policy == "capture") as caught:
        warnings.simplefilter("always" if policy == "capture" else policy)
        filters, showwarning = list(warnings.filters), warnings.showwarning
        registries = _registries()
        with EffectTrap() as trap:
            result = acquire_file(ctx)
        assert isinstance(result, Ready), "warning policy must not change the observer value"
        assert result.snapshot.document["value"] == value
        assert trap.events == [], "observer emitted an effect"
        assert not caught, "observer emitted warnings"
        assert warnings.filters == filters and warnings.showwarning is showwarning
        assert _registries() == registries, "observer changed parser warning registries"
    streams = capsys.readouterr()
    assert not streams.out and not streams.err, "observer wrote directly to a stream"


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text", ["kept: 42\n", "api_key: !!bool SYNTHETIC_PRIVATE_9c74\n"])
def test_warning_containment_is_not_empty_success(tmp_path, layer, text):
    result = acquire_file(_context(tmp_path, layer, text))
    if text.startswith("kept"):
        assert isinstance(result, Ready) and result.snapshot.document["kept"] == 42
    else:
        assert isinstance(result, Unavailable)
        assert result.reason == (Reason.USER_INVALID if layer == "user" else Reason.MANAGED_INVALID)
        assert "SYNTHETIC_PRIVATE" not in repr(result)


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text,value,category", CASES, ids=["anchor", "exponent"])
def test_concurrent_writer_keeps_its_own_warning_and_value(tmp_path, monkeypatch, layer, text, value, category):
    ctx = _context(tmp_path, layer, text)
    entered, completed = threading.Barrier(2), threading.Barrier(2)
    original = YAML.load
    emissions, results, failures = [], {}, []
    paused = False

    def paused_load(parser, stream):
        nonlocal paused
        if threading.current_thread().name == "observer" and not paused:
            paused = True
            entered.wait(timeout=10)
            completed.wait(timeout=10)
        return original(parser, stream)

    def showwarning(message, kind, *args, **kwargs):
        emissions.append((threading.current_thread().name, kind, str(message)))

    def observer():
        try:
            results["observer"] = acquire_file(ctx)
        except Exception as exc:
            failures.append(type(exc).__name__)

    def writer():
        try:
            entered.wait(timeout=10)
            results["writer"] = hermes_yaml.safe_load(text)
        except Exception as exc:
            failures.append(type(exc).__name__)
        finally:
            completed.wait(timeout=10)

    # Instrumentation is test-only and established before either thread starts. Product parsing
    # must not install a process-global filter/handler/context around its YAML.load call.
    monkeypatch.setattr(YAML, "load", paused_load)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", showwarning)
        filters, handler = list(warnings.filters), warnings.showwarning
        threads = [threading.Thread(target=observer, name="observer"), threading.Thread(target=writer, name="writer")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        assert not any(thread.is_alive() for thread in threads)
        assert not failures
        assert warnings.filters == filters and warnings.showwarning is handler
    assert isinstance(results["observer"], Ready)
    assert results["observer"].snapshot.document["value"] == value
    assert results["writer"]["value"] == value
    assert [(owner, kind) for owner, kind, _ in emissions] == [("writer", category)]
    if category is ReusedAnchorWarning:
        assert "SYNTHETIC_PRIVATE_9c74" in emissions[0][2], "writer warning was modified"


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text,value,category", CASES, ids=["anchor", "exponent"])
def test_without_the_c_extension_the_first_read_is_contained_too(tmp_path, monkeypatch, layer, text, value, category):
    # Windows ARM64 has no C extension: the first (pure=False) read is then the pure parser, so
    # both instance-local switches must be on it, not only on the fallback read.
    monkeypatch.setattr(ruamel.yaml.main, "CParser", None)
    ctx = _context(tmp_path, layer, text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with EffectTrap() as trap:
            result = acquire_file(ctx)
        assert not caught and not trap.events
    assert isinstance(result, Ready)
    assert result.snapshot.document["value"] == value


@pytest.mark.parametrize("scalar,expected", [
    ("-1e06", -1000000.0), ("+1E-6", 0.000001), ("1_0e+2", 1000.0),
    ("-0e0", -0.0), ("1.5e2", 150.0), ("1:20.5", 80.5),
])
def test_other_float_forms_keep_yaml11_values(tmp_path, scalar, expected):
    result = acquire_file(_context(tmp_path, "user", f"value: !!float {scalar}\nflag: off\n"))
    assert isinstance(result, Ready)
    assert result.snapshot.document["value"] == expected
    assert result.snapshot.document["flag"] is False


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("policy", ["default", "always", "error"])
@pytest.mark.parametrize("text", [
    "password: &a SYNTHETIC_PRIVATE_9c74\nother: &a 2\nbad: !!bool SYNTHETIC_PRIVATE_9c74\n",
    "value: 1e06\nbad: !!float SYNTHETIC_PRIVATE_9c74\n",
])
def test_warningful_then_invalid_input_has_no_emission_or_error_echo(tmp_path, capsys, layer, policy, text):
    ctx = _context(tmp_path, layer, text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(policy)
        with EffectTrap() as trap:
            result = acquire_file(ctx)
        assert not caught and not trap.events
    assert isinstance(result, Unavailable)
    assert result.reason == (Reason.USER_INVALID if layer == "user" else Reason.MANAGED_INVALID)
    assert "SYNTHETIC_PRIVATE" not in repr(result)
    streams = capsys.readouterr()
    assert not streams.out and not streams.err


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("policy", ["default", "always", "error"])
@pytest.mark.parametrize("scalar", ["e5", "-e5", "_e5"])
def test_exponent_without_mantissa_digits_is_refused_without_attempting_a_warning(tmp_path, capsys, layer, policy,
                                                                               scalar):
    # The writer raises ValueError for these; the observer must not read them as 0.0.
    ctx = _context(tmp_path, layer, f"value: !!float {scalar}\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(policy)
        with EffectTrap() as trap:
            result = acquire_file(ctx)
        assert not caught and not trap.events
    assert isinstance(result, Unavailable)
    assert result.reason == (Reason.USER_INVALID if layer == "user" else Reason.MANAGED_INVALID)
    streams = capsys.readouterr()
    assert not streams.out and not streams.err


@pytest.mark.parametrize("text", ["x: 1\nx: 2\n", "x: !!set {a: null, a: null}\n"])
def test_duplicate_mapping_and_set_keys_still_refused_without_warnings(tmp_path, text):
    ctx = _context(tmp_path, "user", text)
    with EffectTrap() as trap:
        result = acquire_file(ctx)
    assert isinstance(result, Unavailable)
    assert not trap.events

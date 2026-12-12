"""``check_bridged_env`` raises exactly where the YAML env bridge's ``os.environ`` writes would, writing nothing."""
import os

import pytest

from gateway.bridged_env import check_bridged_env
from gateway.platforms._shared import bridged_env_digest, bridged_env_marker, yaml_env_setter

NAME = "HERMES_TEST_BRIDGED_CHECK"


def _real_writes_raise(name, value) -> bool:
    """The setter's own two writes (value, then marker digest); the environment is restored afterwards."""
    bridged = ",".join(str(v) for v in value) if isinstance(value, list) else str(value)
    before = dict(os.environ)
    try:
        os.environ[name] = bridged
        os.environ[bridged_env_marker(name)] = bridged_env_digest(bridged) or ""
    except Exception:  # whatever this host's os.environ / putenv raises
        return True
    finally:
        for key in set(os.environ) - set(before):
            del os.environ[key]
        os.environ.update((key, text) for key, text in before.items() if os.environ.get(key) != text)
    return False


def test_the_write_probe_restores_values_it_overwrites(monkeypatch):
    monkeypatch.setenv(NAME, "operator")
    monkeypatch.setenv(bridged_env_marker(NAME), "marker")

    assert _real_writes_raise(NAME, "true") is False

    assert os.environ[NAME] == "operator"
    assert os.environ[bridged_env_marker(NAME)] == "marker"


@pytest.mark.parametrize(
    ("name", "value"),
    [(NAME, "true"), (NAME, ["a", "b"]), (NAME, "é"), (NAME, "a\0b"), (NAME, "\ud800"), (NAME, "\udcff"),
     ("HERMES_TEST=KEY", "v"), ("HERMES_TEST\0KEY", "v"), ("", "v"), ("HERMES_TEST_\ud800", "v")],
    ids=["plain", "list", "non-ascii", "nul-value", "lone-surrogate", "surrogateescape-byte",
         "equals-in-name", "nul-in-name", "empty-name", "lone-surrogate-in-name"],
)
def test_check_raises_exactly_where_the_environment_write_does(name, value):
    before = dict(os.environ)
    try:
        check_bridged_env(name, value)
        checked = False
    except (ValueError, UnicodeError):
        checked = True
    assert dict(os.environ) == before  # the check exports nothing

    assert checked == _real_writes_raise(name, value)


def test_setter_rejects_an_unwritable_value_even_when_it_would_keep_the_operators(monkeypatch):
    """The rejection must not depend on this process's environment: an operator value already present
    (which the setter keeps) does not make an unwritable YAML value pass."""
    from gateway.platforms import _shared

    monkeypatch.setenv(NAME, "operator")
    monkeypatch.setattr(_shared, "_supplied_by_operator", lambda name: name == NAME)

    with pytest.raises(ValueError):
        yaml_env_setter()(NAME, "a\0b")
    assert os.environ[NAME] == "operator"


def test_setter_rejects_an_unwritable_value_even_where_it_exports_nothing(monkeypatch):
    """A load that skips the export (a multiplexed secondary's scope, another home's load) still fails on a
    value its own gateway's load fails on."""
    from gateway.platforms import _shared

    monkeypatch.delenv(NAME, raising=False)
    monkeypatch.setattr(_shared, "bridge_env_skipped", lambda: True)

    with pytest.raises(ValueError):
        yaml_env_setter()(NAME, "a\0b")
    assert NAME not in os.environ

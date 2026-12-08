"""The production reader binding: provider and allowlisted SQLite reader options from ONE snapshot.

``bind_reader`` (``hermes_cli.config_observer.reader``) is what the observed persistence reader
assembles from. It refuses rather than defaults: no snapshot is ``ObserverConfigUnavailable``, a
provider this build does not serve is ``PROVIDER_UNSUPPORTED`` (never its value), and an optional
tuning value outside the allowlist is ignored with one deduplicated note, never a log.
"""
from __future__ import annotations

import logging
from types import MappingProxyType

import pytest

from hermes_cli.config_observer import errors, model
from hermes_cli.config_observer.errors import ObserverConfigUnavailable, require
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.model import (
    Code, ConfigSnapshot, Diagnostic, Layer, Ready, Reason, Severity, Unavailable)
from hermes_cli.config_observer.reader import ReaderBinding, bind_reader
from persistence.core.errors import PersistenceError
from persistence.core.reader_options import ReaderDatabaseOptions
from tests.hermes_cli.config_observer.effects import EffectTrap
from tests.hermes_cli.config_observer.support import context

_NOTE = Diagnostic(Code.READER_OPTION_IGNORED, Layer.USER, Severity.NOTE)


def _bind(tmp_path, text):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = acquire_file(context(tmp_path))
    assert isinstance(outcome, Ready), outcome
    return outcome, bind_reader(outcome)


def test_unavailable_is_the_canonical_error_owned_by_errors_module():
    assert ObserverConfigUnavailable.__module__ == "hermes_cli.config_observer.errors"
    assert not hasattr(model, "ObserverConfigUnavailable") and not hasattr(model, "require")
    assert errors.require is require
    assert not issubclass(ObserverConfigUnavailable, (PersistenceError, SystemExit))
    exc = ObserverConfigUnavailable(Reason.USER_INVALID)
    assert str(exc) == "user_invalid" and exc.reason is Reason.USER_INVALID
    with pytest.raises(ObserverConfigUnavailable) as caught:
        bind_reader(Unavailable(Reason.MANAGED_INVALID))
    assert caught.value.reason is Reason.MANAGED_INVALID


def test_provider_and_options_come_from_one_snapshot_token(tmp_path):
    outcome, binding = _bind(tmp_path, "persistence:\n  provider: sqlite\ndatabase:\n  cache_size: -2000\n"
                                       "  mmap_size: 4096\n  temp_store: 2\n")
    assert isinstance(binding, ReaderBinding)
    assert binding.provider == "sqlite"
    assert binding.options == ReaderDatabaseOptions(cache_size=-2000, mmap_size=4096, temp_store=2)
    assert binding.token == outcome.snapshot.token
    assert binding.diagnostics == outcome.snapshot.diagnostics


@pytest.mark.parametrize("text", ["", "persistence: null\n", "persistence: [a]\n", "persistence:\n  provider: ''\n",
                                  "persistence:\n  provider: null\n", "persistence:\n  other: 1\n"])
def test_absent_or_empty_provider_is_sqlite(tmp_path, text):
    _, binding = _bind(tmp_path, text)
    assert binding.provider == "sqlite"
    assert binding.options == ReaderDatabaseOptions(None, None, None)


@pytest.mark.parametrize("value", ["postgres", "SQLITE", "'sqlite '", "sk-secret-provider-name", "1", "[1]", "{a: 1}",
                                   "true"])
def test_unsupported_provider_is_refused_without_its_value(tmp_path, value):
    (tmp_path / "config.yaml").write_text(f"persistence:\n  provider: {value}\n", encoding="utf-8")
    with pytest.raises(ObserverConfigUnavailable) as caught:
        bind_reader(acquire_file(context(tmp_path)))
    assert caught.value.reason is Reason.PROVIDER_UNSUPPORTED
    assert str(caught.value) == "provider_unsupported"
    assert "secret" not in repr(caught.value) and "postgres" not in str(caught.value)


def test_provider_object_is_never_stringified(tmp_path):
    class Loud:
        def __bool__(self):
            return True

        def __str__(self):
            raise AssertionError("bind_reader must not call str() on a document value")

        def __format__(self, spec):
            raise AssertionError("bind_reader must not format a document value")

        __repr__ = __str__

    outcome = acquire_file(context(tmp_path))
    snapshot = outcome.snapshot
    forged = Ready(ConfigSnapshot(scope=snapshot.scope, deployment=snapshot.deployment, token=snapshot.token,
                                  document=MappingProxyType({"persistence": MappingProxyType({"provider": Loud()})}),
                                  diagnostics=(), env_generation=snapshot.env_generation, deadline=None))
    with pytest.raises(ObserverConfigUnavailable) as caught:
        bind_reader(forged)
    assert caught.value.reason is Reason.PROVIDER_UNSUPPORTED


def test_require_is_called_once(tmp_path, monkeypatch):
    from hermes_cli.config_observer import reader

    calls = []
    real = reader.require
    monkeypatch.setattr(reader, "require", lambda outcome: calls.append(outcome) or real(outcome))
    outcome = acquire_file(context(tmp_path))
    bind_reader(outcome)
    assert calls == [outcome]


@pytest.mark.parametrize("name,raw,expected", [
    ("cache_size", "-16384", -16384), ("cache_size", "256", 256), ("cache_size", "0", 0), ("cache_size", "'+12'", 12),
    ("cache_size", "'-1_000'", -1000), ("cache_size", "' 7 '", 7),
    ("mmap_size", "0", 0), ("mmap_size", "16777216", 16777216),
    ("temp_store", "0", 0), ("temp_store", "1", 1), ("temp_store", "2", 2),
])
def test_allowlisted_values_in_range_are_kept(tmp_path, name, raw, expected):
    _, binding = _bind(tmp_path, f"database:\n  {name}: {raw}\n")
    assert getattr(binding.options, name) == expected
    assert _NOTE not in binding.diagnostics


@pytest.mark.parametrize("name,raw", [
    ("cache_size", "-16385"), ("cache_size", "257"), ("mmap_size", "-1"), ("mmap_size", "16777217"),
    ("temp_store", "3"), ("temp_store", "-1"), ("cache_size", "true"), ("cache_size", "1.0"), ("cache_size", "lots"),
    ("cache_size", "[1]"), ("cache_size", "{a: 1}"), ("cache_size", "!!binary aGk="), ("mmap_size", "1e3"),
])
def test_invalid_or_out_of_range_option_is_ignored_with_one_note(tmp_path, name, raw, caplog):
    caplog.set_level(logging.DEBUG)
    with EffectTrap() as trap:
        _, binding = _bind(tmp_path, f"database:\n  {name}: {raw}\n  journal_mode: OFF\n")
    assert getattr(binding.options, name) is None
    assert binding.diagnostics.count(_NOTE) == 1
    assert not caplog.records and "logger" not in trap.kinds() and "warning" not in trap.kinds()


def test_several_ignored_options_share_one_note(tmp_path):
    _, binding = _bind(tmp_path, "database:\n  cache_size: huge\n  mmap_size: -5\n  temp_store: 9\n")
    assert binding.options == ReaderDatabaseOptions(None, None, None)
    assert binding.diagnostics.count(_NOTE) == 1
    assert all(set(d.__dict__) == {"code", "layer", "severity", "line", "column"} for d in binding.diagnostics)


@pytest.mark.parametrize("text", ["database: 5\n", "database: [1, 2]\n", "database: null\n",
                                  "database:\n  journal_mode: OFF\n  synchronous: 0\n  busy_timeout: 1\n"
                                  "  query_only: 1\n  wal_autocheckpoint: 1\n  journal_size_limit: 1\n"])
def test_non_mapping_or_unlisted_database_settings_are_absent(tmp_path, text):
    _, binding = _bind(tmp_path, text)
    assert binding.options == ReaderDatabaseOptions(None, None, None)
    assert _NOTE not in binding.diagnostics


def test_reader_options_type_is_the_neutral_persistence_value():
    import dataclasses
    import subprocess
    import sys

    assert ReaderDatabaseOptions.__module__ == "persistence.core.reader_options"
    assert [f.name for f in dataclasses.fields(ReaderDatabaseOptions)] == ["cache_size", "mmap_size", "temp_store"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ReaderDatabaseOptions(1, 2, 0).cache_size = 3
    probe = ("import sys, persistence.core.reader_options\n"
             "loaded = [m for m in ('hermes_cli.config_observer.host', 'hermes_cli.config_backend', 'hermes_cli.config')"
             " if m in sys.modules]\n"
             "assert not loaded, loaded\n")
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=60)

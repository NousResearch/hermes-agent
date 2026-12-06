"""Behavior contracts for pooled-worker cross-file state isolation."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests._fixtures.pooled_state_reset import (
    install_importorskip_stub_guard,
    reset_test_state_after_teardown,
)


def test_importorskip_skips_when_sys_modules_only_holds_test_stub(monkeypatch):
    install_importorskip_stub_guard()
    monkeypatch.setitem(sys.modules, "_hermes_fake_sdk_for_test", MagicMock())
    monkeypatch.setitem(sys.modules, "_hermes_fake_ns_for_test", types.SimpleNamespace())

    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("_hermes_fake_sdk_for_test")
    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("_hermes_fake_ns_for_test")


def test_gateway_mock_installer_preserves_installed_but_unimported_sdk(monkeypatch):
    import importlib.util
    from tests.gateway import conftest as gw_conftest

    monkeypatch.delitem(sys.modules, "telegram", raising=False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *_a, **_kw: object() if name == "telegram" else None,
    )
    gw_conftest._ensure_telegram_mock()
    assert "telegram" not in sys.modules


def test_cross_file_teardown_resets_leaked_singletons_and_contextvars(tmp_path, monkeypatch):
    import hermes_scope
    from hermes_cli import backend_retirement, config_backend, update_receipt

    fake_item = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    same_file = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py"))
    leaked_home = str(tmp_path / "leaked-home")

    hermes_scope.push_state(home=leaked_home)
    config_backend._BOOTSTRAPPED = True
    update_receipt._FINALIZED["leaked-id"] = {"outcome": "success"}
    backend_retirement.retirement._committed = True

    # Within the same file, cross-file-only singletons stay untouched.
    reset_test_state_after_teardown(fake_item, same_file)
    assert hermes_scope.current_state().home == leaked_home
    assert backend_retirement.retirement._committed is True

    # Crossing to another file clears all leaked process singletons and contextvars.
    reset_test_state_after_teardown(fake_item, next_file)
    assert hermes_scope.current_state().home is None
    assert config_backend._BOOTSTRAPPED is False
    assert "leaked-id" not in update_receipt._FINALIZED
    assert backend_retirement.retirement._committed is False


def test_teardown_ends_an_update_attempt_left_past_its_commit_point():
    """An in-process ``cmd_update`` that armed its commit point must not make the next test's
    fleet restart read as past it (the stale system-unit check is skipped there)."""
    from hermes_cli import update_cmd_commit

    this_test = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    update_cmd_commit._armed_snapshot = {}  # what arm_commit_obligations leaves behind
    assert update_cmd_commit.past_commit_point()

    reset_test_state_after_teardown(this_test, this_test)
    assert not update_cmd_commit.past_commit_point()


def test_cross_file_teardown_undoes_a_mid_run_truststore_injection(monkeypatch):
    """A file that injects truststore must not leave botocore's import-bound stdlib
    ``SSLContext`` recursing for the next file (every boto3 client: RecursionError)."""
    import ssl

    httpsession = pytest.importorskip("botocore.httpsession")  # binds the stdlib class now
    pytest.importorskip("truststore")
    from agent import ssl_verify

    if ssl.SSLContext.__module__ != "ssl":
        pytest.skip("session started injected: nothing to undo")
    monkeypatch.setattr(ssl_verify, "_installed", None)
    assert ssl_verify.install_truststore() is True  # what any provider-client test reaches

    item = types.SimpleNamespace(path=Path("tests/agent/test_a.py"))
    reset_test_state_after_teardown(item, types.SimpleNamespace(path=Path("tests/agent/test_b.py")))

    assert ssl.SSLContext.__module__ == "ssl"
    assert httpsession.create_urllib3_context() is not None
    assert ssl_verify._installed is None  # the next file's first client injects afresh
    assert ssl_verify._CA_CONTEXTS == {}  # no truststore-backed context survives either


def test_cross_file_teardown_leaves_a_session_that_started_injected_alone(monkeypatch):
    """A worker whose process began with truststore injected (pm/launch.py, pm/worker.py,
    hermes_cli.main) must keep that baseline: the cross-file reset undoes only what a *test*
    injected, never the session's own class.

    The state pinned here is the one ``_SESSION_SSL_CONTEXT is not api._original_SSLContext``
    exists to catch: the session began on a class that is not the stdlib one, and the current
    class is not that baseline either (something already put it back). The sibling test above
    cannot cover it — it skips with "session started injected" in exactly that process shape.
    """
    import ssl

    api = pytest.importorskip("truststore._api")
    from agent import ssl_verify
    from tests._fixtures import pooled_state_reset as reset

    monkeypatch.setattr(ssl, "SSLContext", api._original_SSLContext)  # already restored to stdlib
    monkeypatch.setattr(reset, "_SESSION_SSL_CONTEXT", api.SSLContext)  # ...but the session began here
    monkeypatch.setattr(ssl_verify, "_installed", True)
    cached = {("pinned", False): object()}
    monkeypatch.setattr(ssl_verify, "_CA_CONTEXTS", dict(cached))

    reset.reset_test_state_after_teardown(
        types.SimpleNamespace(path=Path("tests/agent/test_a.py")),
        types.SimpleNamespace(path=Path("tests/agent/test_b.py")),
    )

    assert ssl.SSLContext is api._original_SSLContext, "reset replaced a class the session owns"
    assert ssl_verify._installed is True, "reset de-injected a session that started injected"
    assert ssl_verify._CA_CONTEXTS == cached, "reset dropped the session's cached contexts"


def test_cross_file_teardown_drops_check_fn_verdicts_incl_the_last_good_grace():
    """A tool probe that said True in one file (real plugin discovery found a provider) must not
    keep that tool live in the next file, whose own probe says False."""
    from tools import registry

    available = [True]

    def probe():
        return available[0]

    this_test = types.SimpleNamespace(path=Path("tests/agent/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/agent/test_b.py"))
    assert registry._check_fn_cached(probe) is True
    available[0] = False

    reset_test_state_after_teardown(this_test, next_file)
    assert registry._check_fn_cached(probe) is False

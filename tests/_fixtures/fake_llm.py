"""Opt-in ``fake_llm`` fixture backed by a module-scoped loopback ``FakeLLMServer``.

Sharing one loopback socket per test module avoids thread/port churn in pooled workers while
resetting queues, recorded requests, and ``agent.auxiliary_client`` caches around every test.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:  # the root conftest imports this module in every test process; the server loads on use
    from tests._fixtures.hermes_home import HermesHome
    from tests.fakes.fake_llm_provider import FakeLLMServer


@pytest.fixture(scope="module")
def _module_fake_llm() -> Iterator[FakeLLMServer]:
    from tests.fakes.fake_llm_provider import FakeLLMServer

    with FakeLLMServer() as srv:
        yield srv


def _reset_auxiliary_caches() -> None:
    aux = sys.modules.get("agent.auxiliary_client")
    if aux is None:
        return
    reset_unhealthy = getattr(aux, "_reset_aux_unhealthy_cache", None)
    if callable(reset_unhealthy):
        reset_unhealthy()
    shutdown_clients = getattr(aux, "shutdown_cached_clients", None)
    if callable(shutdown_clients):
        shutdown_clients()


@pytest.fixture
def fake_llm(
    _module_fake_llm: FakeLLMServer,
    hermes_home: HermesHome,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[FakeLLMServer]:
    """Reset the module loopback server, wire ``hermes_home`` to it, and scrub aux caches."""
    _module_fake_llm.reset()
    _reset_auxiliary_caches()
    hermes_home.point_to_llm(_module_fake_llm)
    monkeypatch.setattr("agent.auxiliary_client._TRANSIENT_RETRY_BACKOFF_BASE", 0.0)
    try:
        yield _module_fake_llm
    finally:
        _reset_auxiliary_caches()

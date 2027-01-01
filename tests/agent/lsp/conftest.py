"""Shared fixtures for the LSP service tests."""
from __future__ import annotations

import pytest

from agent.lsp import install, servers

# The native checkers that now claim ``.py`` / ``.ts`` ahead of pyright and typescript-language-server.
_NATIVE_DEFAULTS = frozenset({"ty", "tsrs"})
_FULL_REGISTRY = list(servers.SERVERS)


@pytest.fixture(autouse=True)
def _fresh_install_cache():
    """Cached install results are per process; a test must not see another test's staged binaries."""
    install.reset_install_cache()
    yield
    install.reset_install_cache()


@pytest.fixture(autouse=True)
def _mock_targets_receive_their_files():
    """The service-mechanics tests here (delta filter, broken set, release, multi-root...) mock a language
    server by swapping the registry entry of ``pyright`` or ``typescript`` in place.  Those extensions
    route to ``ty`` / ``tsrs`` first, so those entries leave the registry for the test; tests of the
    preference order use ``full_registry``."""
    registry = servers.SERVERS  # the list object itself: a test may rebind the attribute meanwhile
    saved = list(registry)
    registry[:] = [s for s in saved if s.server_id not in _NATIVE_DEFAULTS]
    yield
    registry[:] = saved


@pytest.fixture
def full_registry(_mock_targets_receive_their_files):
    """The shipped registry, native defaults included."""
    servers.SERVERS[:] = _FULL_REGISTRY

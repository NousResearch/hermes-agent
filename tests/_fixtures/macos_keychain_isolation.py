"""Claude Code login lookups never reach the developer's real macOS Keychain, for the whole session.

``agent.anthropic_credentials`` runs ``security find-generic-password`` / ``security -i`` through three
helpers. A function-scoped stub only covers a test while its own fixtures are set up, and background
threads outlive that window: the ``hermes-account-usage-refresh`` thread a test starts can resolve the
Anthropic token after its test was torn down (or before the next one is set up) and so read, or mirror
into, the real login Keychain. The stubs are therefore installed once for the session; a test marked
``allow_macos_keychain`` gets the real helpers back for its own duration and brings its own
``subprocess``/``platform`` mocks.

Imported into ``tests/conftest.py`` so pytest registers the fixtures there.
"""

from __future__ import annotations

import importlib

import pytest

ALLOW_MACOS_KEYCHAIN_MARK = "allow_macos_keychain"

# Each helper answers "no Keychain item": no login read, no mirror written, no metadata found.
_KEYCHAIN_HELPERS = (
    "_read_claude_code_credentials_from_keychain",
    "_mirror_claude_code_credentials_to_keychain",
    "_find_claude_code_keychain_item",
)
_real_helpers: dict = {}


def _no_keychain_item(*_args, **_kwargs):
    return None


def _stub_keychain_helpers(monkeypatch) -> None:
    try:
        module = importlib.import_module("agent.anthropic_credentials")
    except Exception:
        return
    for name in _KEYCHAIN_HELPERS:
        if hasattr(module, name):
            _real_helpers.setdefault((module, name), getattr(module, name))
            monkeypatch.setattr(module, name, _no_keychain_item)


@pytest.fixture(autouse=True, scope="session")
def _macos_keychain_off_for_session():
    with pytest.MonkeyPatch.context() as monkeypatch:
        _stub_keychain_helpers(monkeypatch)
        yield


@pytest.fixture(autouse=True)
def _neutralize_macos_keychain_creds(request, monkeypatch):
    """Re-stub per test (a test may have re-imported the module); hand marked tests the real helpers."""
    if not request.node.get_closest_marker(ALLOW_MACOS_KEYCHAIN_MARK):
        _stub_keychain_helpers(monkeypatch)
        return
    try:
        module = importlib.import_module("agent.anthropic_credentials")
    except Exception:
        return
    for name in _KEYCHAIN_HELPERS:
        real = _real_helpers.get((module, name))
        if real is not None:
            monkeypatch.setattr(module, name, real)

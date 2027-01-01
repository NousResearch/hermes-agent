"""Terminal/exec children inherit the package-manager cache redirects (#169376).

Relocating HERMES_HOME moves Hermes' own state to the new drive, but the child
environment ``_build_child_env`` hands every terminal and execute_code child left the
package managers' default caches on the system drive the user moved off. PM's own
children already carry the same redirects (pm.environment / npm_env / pnpm_env); a
relocated home must not leave that rule to ambient defaults. (The scrub drops cache
variable names by design, so a pre-existing value can never ride this seam: the
existing-values-win rule is proven at the helper level in tests/pm.)
"""

import sys

import pytest

from hermes_constants import (
    reset_hermes_home_override,
    set_hermes_home_override,
)
from pm.cache_redirect import TOOL_CACHE_DIRS
from tools.code_execution_env import _build_child_env


@pytest.fixture
def platform_home(tmp_path, monkeypatch):
    """Pin the platform default home and clear inherited tool caches for determinism."""
    home = tmp_path / "harness-home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    for name, _ in TOOL_CACHE_DIRS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    return home


@pytest.fixture
def home_override():
    tokens = []

    def _set(path):
        tokens.append(set_hermes_home_override(path))
        return str(path)

    yield _set
    for token in reversed(tokens):
        reset_hermes_home_override(token)


def _child_env():
    return _build_child_env(
        rpc_endpoint="sock",
        rpc_token="tok",
        tmpdir="/tmp/hermes-test",
        child_python=sys.executable,
    )


class TestRelocatedTerminalChildren:
    def test_relocated_home_redirects_tool_caches(self, platform_home, monkeypatch, tmp_path):
        root = tmp_path / "relocated-root"
        monkeypatch.setenv("HERMES_HOME", str(root))

        env = _child_env()

        for name, tool in TOOL_CACHE_DIRS:
            assert env[name] == str(root / "cache" / tool)

    def test_unset_home_keeps_default_behavior(self, platform_home):
        env = _child_env()

        for name, _ in TOOL_CACHE_DIRS:
            assert name not in env

    def test_multiplex_profile_home_redirects_to_its_root(self, platform_home, home_override, tmp_path):
        """Per-turn routed profiles (#110303) under a genuinely moved root get that
        root's caches, the way PM anchors them."""
        moved = tmp_path / "moved-root"
        home_override(moved / "profiles" / "alpha")

        env = _child_env()

        for name, tool in TOOL_CACHE_DIRS:
            assert env[name] == str(moved / "cache" / tool)

"""relocated_cache_env: redirect generic tool caches on a relocated Hermes home (#169376).

PM's own layers already point the tools they drive at the Hermes cache root; generic
child-process environments (terminal/exec children) must follow the same rule, but only
when the home was relocated off the platform default.
"""

import pytest

from hermes_constants import get_default_hermes_root
from pm.cache_redirect import TOOL_CACHE_DIRS, relocated_cache_env
from pm.packages import uv_cache_path


@pytest.fixture
def platform_home(tmp_path, monkeypatch):
    """Pin the platform default home (and nothing ambient) for determinism."""
    home = tmp_path / "harness-home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.delenv("HERMES_HOME", raising=False)
    return home


@pytest.fixture
def relocated_home(platform_home):
    """The relocated Hermes root, and the child env dict a caller would hand over."""
    root = platform_home.parent / "relocated-root"
    return root, {"HERMES_HOME": str(root)}


class TestRelocatedCacheEnv:
    def test_relocated_home_redirects_tool_caches(self, relocated_home):
        root, child_env = relocated_home

        redirected = relocated_cache_env(dict(child_env))

        assert {name: redirected.get(name) for name, _ in TOOL_CACHE_DIRS} == {
            name: str(root / "cache" / tool) for name, tool in TOOL_CACHE_DIRS}

    def test_uv_cache_is_pm_machine_cache(self, relocated_home, monkeypatch):
        """cache/uv must be the SAME directory pm.packages.uv_cache_path() names: one
        content-keyed store serves pm-driven and terminal-driven uv, not a second cache."""
        root, child_env = relocated_home
        monkeypatch.setenv("HERMES_HOME", str(root))

        assert relocated_cache_env(dict(child_env))["UV_CACHE_DIR"] == str(uv_cache_path())

    def test_missing_home_key_leaves_defaults(self):
        assert relocated_cache_env({}) == {}

    def test_default_home_set_explicitly_is_untouched(self, platform_home):
        """A value named by the child env that IS the platform default is not a relocation:
        a server carrying the machine-default HERMES_HOME must not move its children's
        caches under profiles."""
        default_home = get_default_hermes_root()

        redirected = relocated_cache_env({"HERMES_HOME": str(default_home)})
        assert not any(name in redirected for name, _ in TOOL_CACHE_DIRS)

    def test_existing_values_win(self, relocated_home, tmp_path):
        root, child_env = relocated_home
        child_env["PIP_CACHE_DIR"] = str(tmp_path / "user-pip")
        child_env["UV_CACHE_DIR"] = str(tmp_path / "user-uv")

        redirected = relocated_cache_env(dict(child_env))

        assert redirected["PIP_CACHE_DIR"] == str(tmp_path / "user-pip")
        assert redirected["UV_CACHE_DIR"] == str(tmp_path / "user-uv")
        assert redirected["npm_config_cache"] == str(root / "cache" / "npm")
        assert redirected["ELECTRON_CACHE"] == str(root / "cache" / "electron")

    def test_profile_home_under_relocated_root_redirects_to_the_root(self, platform_home):
        """A named profile sits at <root>/profiles/<name>; the cache root is still <root>."""
        root = platform_home.parent / "relocated-root"

        redirected = relocated_cache_env({"HERMES_HOME": str(root / "profiles" / "alpha")})

        assert redirected["UV_CACHE_DIR"] == str(root / "cache" / "uv")
        assert redirected["PIP_CACHE_DIR"] == str(root / "cache" / "pip")

    def test_profile_home_under_default_root_is_untouched(self, platform_home):
        """A profile under the platform default home is not a relocation."""
        default_home = get_default_hermes_root()

        redirected = relocated_cache_env({"HERMES_HOME": str(default_home / "profiles" / "alpha")})
        assert not any(name in redirected for name, _ in TOOL_CACHE_DIRS)

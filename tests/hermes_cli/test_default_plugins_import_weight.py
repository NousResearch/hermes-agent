"""The settled default-plugins check runs on every Desktop launch: it must not import the config stack."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAVY = ("gateway.config", "hermes_cli.config", "asyncio", "pm.install")

# A home whose settled record matches this checkout and its catalog copy, so ``ensure`` takes the
# zero-parse fast path; ``google`` is the one default it names, already recorded.
# The suite puts the lazy-install kill switch back into every child; the probe drops it to reach the
# config read (``timeout=0`` returns before an installer child could start).
_PROBE = """
import json, os, sys
os.environ.pop("HERMES_DISABLE_LAZY_INSTALLS", None)
from hermes_cli import default_plugins as d
from hermes_cli import plugin_catalog
from pm.environments import dependency_home_root
d._write_settled(d._state(d.Path(dependency_home_root()), "settled"), d._identity(), "h", default_names=["google"],
                 live_cache_sig=plugin_catalog.live_cache_signature())
code, payload = d.ensure_defaults(timeout=0)
print(json.dumps([code, payload["state"], sorted(sys.modules)]))
"""


def _ensure(home, managed):
    result = subprocess.run([sys.executable, "-c", _PROBE], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
                            env={**os.environ, "HERMES_HOME": str(home), "HERMES_MANAGED_DIR": str(managed)}, check=False)
    assert result.returncode == 0, result.stderr
    code, state, modules = json.loads(result.stdout.splitlines()[-1])
    return code, state, [name for name in HEAVY if name in modules]


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "home"
    (home / "cache").mkdir(parents=True)
    (home / "cache" / "plugin-catalog.json").write_text("{}", encoding="utf-8")
    return home


def _config(home, extra=""):
    (home / "config.yaml").write_text(f"_default_plugins_installed: [google]\n{extra}", encoding="utf-8")


def test_a_settled_check_imports_no_config_stack(home, tmp_path):
    _config(home, "mcp_servers:\n  x:\n    env:\n      KEY: ${SOME_KEY}\n")  # a ref is expanded without it too
    assert _ensure(home, tmp_path / "none") == (0, "nothing-pending", [])


def test_the_user_policy_still_denies(home, tmp_path):
    _config(home, "security:\n  allow_lazy_installs: false\n")
    assert _ensure(home, tmp_path / "none")[:2] == (4, "skipped")


def test_a_managed_policy_still_overrides_the_user(home, tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    _config(home, "security:\n  allow_lazy_installs: true\n")
    assert _ensure(home, managed)[:2] == (4, "skipped")


def test_a_malformed_config_is_still_unreadable_not_allowed(home, monkeypatch):
    from hermes_cli.default_plugins import fetch_policy

    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    (home / "config.yaml").write_text("a: [\n", encoding="utf-8")
    assert fetch_policy(home) == "unreadable"


def test_the_gateway_loader_and_the_policy_read_share_one_reader():
    from gateway import config_loader
    from hermes_cli import config, config_env_refs, config_layers

    assert config_loader.read_yaml_layers is config_layers.read_yaml_layers
    assert config._expand_env_vars is config_env_refs._expand_env_vars

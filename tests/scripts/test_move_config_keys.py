"""scripts/move/renames.py config_keys(): the guard reads the config_defaults package, not the dead flat file."""

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "move" / "renames.py"

AUXILIARY = '''
    """Pure-data factory for auxiliary model configuration defaults."""


    def _aux(timeout, *, reasoning_effort=True, **extra):
        d = {"provider": "auto", "model": "", "base_url": "", "api_key": "", "timeout": timeout,
             "extra_body": {}}
        if reasoning_effort:
            d["reasoning_effort"] = ""
        d.update(extra)
        return d
'''

INIT = '''
    from hermes_cli.config_defaults._dashboard import DASHBOARD_DEFAULTS
    from hermes_cli.config_defaults._updates import UPDATES_DEFAULTS
    from hermes_cli.config_defaults_auxiliary import _aux
    from hermes_cli.config_defaults_voice import VOICE_DEFAULTS

    DEFAULT_CONFIG = {
        "agent": {"max_turns": 90, "model": ""},
        "auxiliary": {
            "mcp": _aux(30),
            "vision": _aux(120, download_timeout=30),
            "moa_reference": _aux(900, reasoning_effort=False),
            "voice_chat": {**_aux(120), "reasoning_effort": "none"},
            "background_review": {"enabled": True, **_aux(120)},
        },
        "dashboard": DASHBOARD_DEFAULTS,
        "voice": VOICE_DEFAULTS,
        "updates": UPDATES_DEFAULTS,
    }
'''


def _load():
    spec = importlib.util.spec_from_file_location("renames", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _repo(root: Path, package_dir: str = "") -> Path:
    """A tracked tree with the live layout: the package, its flat siblings, and git."""
    base = root / package_dir
    for rel, body in {
        "hermes_cli/config_defaults/__init__.py": INIT,
        "hermes_cli/config_defaults/_dashboard.py":
            'DASHBOARD_DEFAULTS = {"theme": "default", "panels": {"compact": False}}\n',
        "hermes_cli/config_defaults/_updates.py": 'UPDATES_DEFAULTS = {"check": True}\n',
        "hermes_cli/config_defaults_voice.py":
            'VOICE_DEFAULTS = {"record_key": "ctrl+b", "gpt_live": {"model": "gpt-live-1"}}\n',
        "hermes_cli/config_defaults_auxiliary.py": AUXILIARY,
    }.items():
        file = base / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(textwrap.dedent(body), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return root


def test_config_keys_follows_the_package_and_its_from_imports(tmp_path):
    renames = _load()
    keys = renames.config_keys(_repo(tmp_path))

    assert "agent.max_turns" in keys
    # Bare Name values resolve into their defining module, nested keys included.
    assert {"dashboard.theme", "dashboard.panels.compact", "updates.check",
            "voice.record_key", "voice.gpt_live.model"} <= keys


def test_config_keys_spreads_and_factory_leaves(tmp_path):
    renames = _load()
    keys = renames.config_keys(_repo(tmp_path))

    # **_aux spreads and _aux() values: the factory's keys, the extra= keywords, and the
    # conditional reasoning_effort (present by default, dropped when the call passes False).
    assert {"auxiliary.mcp.provider", "auxiliary.mcp.timeout", "auxiliary.mcp.reasoning_effort",
            "auxiliary.vision.download_timeout", "auxiliary.voice_chat.provider",
            "auxiliary.voice_chat.reasoning_effort", "auxiliary.background_review.enabled",
            "auxiliary.background_review.timeout"} <= keys
    assert "auxiliary.moa_reference.reasoning_effort" not in keys


def test_config_keys_works_when_the_checkout_nests_the_tree(tmp_path):
    renames = _load()
    keys = renames.config_keys(_repo(tmp_path, package_dir="hermes-agent"))

    assert {"agent.max_turns", "dashboard.theme", "updates.check", "voice.record_key"} <= keys


def test_config_keys_raises_on_a_tree_it_cannot_read(tmp_path):
    renames = _load()
    empty = tmp_path / "empty"
    empty.mkdir()
    subprocess.run(["git", "init", "-q", str(empty)], check=True)
    (empty / "README.md").write_text("nothing here\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(empty), "add", "-A"], check=True)

    with pytest.raises(SystemExit):
        renames.config_keys(empty)

    silent = _repo(tmp_path / "silent")
    (silent / "hermes_cli" / "config_defaults" / "__init__.py").write_text(
        "DEFAULT_CONFIG_NOT_HERE = {}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        renames.config_keys(silent)

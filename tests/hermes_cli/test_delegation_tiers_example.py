"""The delegation guide's ``Tiers`` plugin is the opt-in way to pick a child's model, provider and effort per task:
installed as written, it names operator-declared routes; without it the stock ``delegate_task`` offers none."""

import re
from pathlib import Path

import hermes_yaml as yaml

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginManager

GUIDE = Path(__file__).resolve().parents[2] / "apps/docs/content/en/developer-guide/delegation-provider-plugin.md"
TIERS = [
    {"name": "quick", "description": "Lookups.", "provider": "custom", "base_url": "http://127.0.0.1:9/v1",
     "api_key": "k", "model": "small-model", "reasoning_effort": "low"},
    {"name": "deep", "description": "Reviews.", "provider": "custom", "base_url": "http://127.0.0.1:10/v1",
     "api_key": "k", "model": "large-model", "reasoning_effort": "high"},
]


def _guide_plugin() -> str:
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)
    return next(block for block in blocks if "class Tiers(DelegationProvider)" in block)


def _task_properties(config):
    from agent.subagents.routes import schema_extension
    return schema_extension(config)[0]


def test_guide_plugin_routes_each_task_to_its_named_model_and_effort(tmp_path, monkeypatch):
    from agent.subagents.routes import resolve_task_routes

    home = tmp_path / ".hermes"
    plugin_dir = home / "plugins" / "delegation-tiers"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "delegation-tiers", "version": "1.0"}),
                                            encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_guide_plugin(), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["delegation-tiers"]}}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    manager = PluginManager()
    manager.discover_and_load()
    assert manager._plugins["delegation-tiers"].error is None

    config = {"backend": "tiers", "backends": {"tiers": {"tiers": TIERS}}}
    assert _task_properties(config)["tier"]["enum"] == ["quick", "deep"]
    routes, error = resolve_task_routes(
        [{"goal": "look it up", "tier": "quick"}, {"goal": "review it", "tier": "deep"},
         {"goal": "no such tier", "tier": "huge"}], config, None)
    assert error is None
    assert [(r.creds["model"], r.creds["base_url"], r.reasoning_effort) for r in routes[:2]] == [
        ("small-model", "http://127.0.0.1:9/v1", "low"), ("large-model", "http://127.0.0.1:10/v1", "high")]
    assert "'tier' must be one of quick, deep" in routes[2].error
    # Not selected: the plugin being installed adds nothing to delegate_task.
    assert _task_properties({"backends": config["backends"]}) == {}

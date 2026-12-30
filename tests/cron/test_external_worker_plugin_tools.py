"""A fresh cron worker must register built-ins before the owning profile's plugins (#168826)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.config import atomic_config_write
from hermes_constants import get_hermes_home
from tests.fixtures.child_env import hermes_child_env


_PLUGIN = """
from pathlib import Path

def register(ctx):
    from tools.registry import registry
    result = Path(__file__).with_name("registered")
    search = registry.get_entry("TOOL")
    if search is None:
        result.write_text("missing built-in", encoding="utf-8")
        return
    ctx.register_tool(name=search.name, toolset="plugin_search", schema=search.schema,
                      handler=search.handler, override=True)
    result.write_text(registry.get_entry("TOOL").toolset, encoding="utf-8")
"""


# execute_code reaches tools.schemas while it is still importing.
@pytest.mark.parametrize("tool", ["web_search", "execute_code"])
def test_external_worker_can_wrap_builtin_tool(tmp_path, tool):
    from cron.executions import create_execution, get_execution, mark_execution_handoff_pending

    profile = get_hermes_home()
    plugin = profile / "plugins" / "search-wrapper"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: search-wrapper\ndescription: Search wrapper\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_PLUGIN.replace("TOOL", tool), encoding="utf-8")
    atomic_config_write(profile / "config.yaml", {"plugins": {
        "enabled": ["search-wrapper"], "entries": {"search-wrapper": {"allow_tool_override": True}},
    }})
    script = profile / "scripts" / "probe.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text("print('done')\n", encoding="utf-8")
    execution = create_execution("probe", source="builtin")
    assert mark_execution_handoff_pending(execution["id"])
    job = {"id": "probe", "name": "probe", "execution_id": execution["id"],
           "no_agent": True, "script": str(script), "deliver": "local"}
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"job": job, "profile_home": str(profile), "multiplex_active": True}),
                       encoding="utf-8")

    # Other tests may already have imported the built-ins, masking the registration order.
    root = Path(__file__).resolve().parents[2]
    env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")),
                           HERMES_HOME=str(tmp_path / "launch"), PYTHONPATH=str(root))
    worker = subprocess.run(
        [sys.executable, "-m", "cron.scheduler", "--external-worker-file", str(payload),
         "--ack-file", str(tmp_path / "ack")],
        cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert worker.returncode == 0, worker.stderr
    record = get_execution(execution["id"])
    assert record and record["status"] == "completed", record
    assert (plugin / "registered").read_text(encoding="utf-8") == "plugin_search"

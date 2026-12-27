"""The classic CLI imports the agent runtime on a background thread while the first prompt is drawn.

That thread is also the first to load plugins. Loaded from inside ``import run_agent``, a plugin that
imports the runtime waited on the import the thread was still holding, until its load deadline.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_PREWARM = """
import threading
from types import SimpleNamespace
from hermes_cli import model_switch_providers
from hermes_cli.cli_tui_runtime_mixin import CLITuiRuntimeMixin
from hermes_cli.plugins import get_plugin_manager
model_switch_providers.prewarm_picker_cache_async = lambda: None  # only the runtime prewarm may load plugins
CLITuiRuntimeMixin._tui_startup_prewarm_and_warnings(
    SimpleNamespace(config={}, _console_print=lambda *a, **k: None), None)
for thread in threading.enumerate():
    if thread.name == "agent-runtime-prewarm":
        thread.join()
print([(p["name"], p["error"]) for p in get_plugin_manager().list_plugins() if p["name"] == "uses-runtime"])
"""


def test_a_plugin_importing_the_agent_runtime_loads_during_the_prewarm(tmp_path):
    home = tmp_path / ".hermes"
    plugin = home / "plugins" / "uses-runtime"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: uses-runtime\nversion: 1.0.0\ndescription: test\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from run_agent import AIAgent\n\n\ndef register(ctx):\n    from tools.schemas import get_tool_definitions\n",
        encoding="utf-8")
    # Far above any import time, so only a load that waits on its own loader ever reaches it.
    (home / "config.yaml").write_text("plugins:\n  enabled: [uses-runtime]\n  load_timeout_seconds: 30\n", encoding="utf-8")
    # A new process: the runtime must not be imported yet.
    done = subprocess.run(
        [sys.executable, "-c", _PREWARM], cwd=REPO, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", timeout=240, check=False,
        env={**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home), "PYTHONPATH": str(REPO)})
    assert done.stdout.strip().splitlines()[-1:] == ["[('uses-runtime', None)]"], done.stderr[-2000:]

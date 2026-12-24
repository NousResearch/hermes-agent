"""Every CLI start reads installed state through ``pm.install`` and PM's package registry (the boot's
git lookup), reads config through ``gateway.config`` (the default-plugin recheck) and asks whether a
previous update still owes a fleet restart. None of them needs an event loop, an HTTP stack or PM's
downloader to load, and a home no update ever ran in owes nothing: those imports and the git HEAD
read cost a start ~40 ms and stay with the code that needs them."""

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _run(code: str, **env: str) -> str:
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=_ROOT, env={**os.environ, **env})
    return result.stdout.strip()


def test_startup_modules_load_no_event_loop_http_stack_or_downloader():
    code = (
        "import sys, hermes_cli.main, hermes_cli.update_cmd, pm.install, pm.packages, gateway.config\n"
        "print(sorted(m for m in ('asyncio', 'http.client', 'urllib.request', 'pm.downloader') if m in sys.modules))\n"
    )
    assert _run(code) == "[]"


def test_pending_update_warning_in_a_home_without_receipts_loads_no_updater(tmp_path):
    code = (
        "import sys\n"
        "from hermes_cli.update_cmd_fleet import _warn_pending_fleet_restart_on_startup\n"
        "_warn_pending_fleet_restart_on_startup()\n"
        "print(sorted(m for m in ('hermes_cli.update_cmd', 'hermes_cli.version_info') if m in sys.modules))\n"
    )
    assert _run(code, HERMES_HOME=str(tmp_path)) == "[]"


def test_listing_skills_loads_no_http_stack(tmp_path):
    """Installed skills are read from disk; the hub's guarded HTTP client loads only for a fetch."""
    code = (
        "import io, sys\n"
        "from rich.console import Console\n"
        "from hermes_cli.skills_hub import do_list\n"
        "do_list(console=Console(file=io.StringIO()))\n"
        "print(sorted(m for m in ('httpx', 'tools.skills_hub_http', 'session_rules.turns') if m in sys.modules))\n"
    )
    assert _run(code, HERMES_HOME=str(tmp_path)) == "[]"



def test_plugin_discovery_loads_no_platform_adapter_base(tmp_path):
    """A deferred platform's client tools import light ``gateway.platforms`` siblings; the adapter base
    (the session and compression stack) loads only when an adapter is built."""
    code = (
        "import sys\n"
        "from hermes_cli.plugins import discover_plugins\n"
        "discover_plugins()\n"
        "print('gateway.platforms.base' in sys.modules)\n"
    )
    assert _run(code, HERMES_HOME=str(tmp_path)) == "False"


def test_a_platform_adapter_loads_no_turn_machinery():
    """``hermes status`` and ``hermes profile list`` import adapters to read their credentials; the prompt and
    compression stack belongs to a turn."""
    code = (
        "import sys, gateway.platforms.base\n"
        "print(sorted(m for m in ('agent.turn_context', 'agent.conversation_compression', 'agent.system_prompt') "
        "if m in sys.modules))\n"
    )
    assert _run(code) == "[]"


def test_connectors_tool_registration_loads_no_mcp_sdk_or_fastapi():
    """Registering the built-in connectors tool must not pull in the MCP SDK, uvicorn, or FastAPI."""
    code = (
        "import sys, tools.connectors.tool\n"
        "print(sorted(m for m in ('mcp', 'mcp_types', 'uvicorn', 'fastapi') if m in sys.modules))\n"
    )
    assert _run(code) == "[]"


def test_plugin_discovery_loads_no_http_clients(tmp_path):
    """Discovering bundled plugins registers providers without importing httpx or requests."""
    code = (
        "import sys\n"
        "from hermes_cli.plugins import discover_plugins\n"
        "discover_plugins()\n"
        "print(sorted(m for m in ('httpx', 'requests') if m in sys.modules))\n"
    )
    assert _run(code, HERMES_HOME=str(tmp_path)) == "[]"


def test_run_agent_and_gateway_import_no_http_web_or_mcp_stacks(tmp_path):
    """Importing run_agent or gateway.run must not eagerly load httpx, requests, FastAPI, MCP, or uvicorn."""
    code = (
        "import sys, run_agent, gateway.run\n"
        "blocked = ('httpx', 'requests', 'fastapi', 'mcp', 'mcp_types', 'uvicorn')\n"
        "print(sorted(m for m in blocked if m in sys.modules))\n"
    )
    assert _run(code, HERMES_HOME=str(tmp_path)) == "[]"


def test_sync_persistence_and_completion_keep_heavy_startup_lazy():
    """Sync persistence facade skips asyncio; commands_completion keeps localized command tables lazy."""
    assert _run("import sys, persistence; print('asyncio' in sys.modules)") == "False"
    assert _run(
        "import agent.i18n as i18n, hermes_cli.commands_completion\n"
        "print(len(i18n._catalog_cache))\n"
    ) == "0"
    assert _run(
        "import approval.detection.patterns as p, terminal_backends.local_env_policy as e\n"
        "print(p._dangerous_patterns_compiled.cache_info().currsize, "
        "e._hermes_provider_env_blocklist.cache_info().currsize)\n"
    ) == "0 0"


def test_models_catalog_and_model_metadata_skip_redundant_startup_chains():
    """Importing hermes_cli.models must not pull agent.model_metadata for the Codex -900k rule,
    and importing agent.model_metadata must not trigger provider registry discovery."""
    assert _run("import sys, hermes_cli.models; print('agent.model_metadata' in sys.modules)") == "False"
    assert _run("import sys, agent.model_metadata; print('providers' in sys.modules)") == "False"


def test_vertex_adapter_and_status_defer_google_auth_and_vercel_sandbox():
    """Checking Vertex credentials or importing status must not eagerly import google.auth or httpx."""
    assert _run(
        "import sys, agent.vertex_adapter as va\n"
        "va.has_vertex_credentials()\n"
        "print(sorted(m for m in ('google.auth', 'google.oauth2') if m in sys.modules))\n"
    ) == "[]"
    assert _run(
        "import sys, hermes_cli.status\n"
        "print(sorted(m for m in ('hermes_cli.vercel_auth', 'terminal_backends.vercel_sandbox', 'httpx') if m in sys.modules))\n"
    ) == "[]"

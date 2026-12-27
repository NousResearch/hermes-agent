"""Every internal ``python -m`` child starts on a bare store interpreter.

scripts/check_bootstrap_entries.py lists the children and checks their import order; here each one
runs with only the repository importable, as a PM install starts it. That also covers what the
static check cannot see, such as a dependency imported by a package ``__init__``.
"""

import json

import pytest

from scripts.check_bootstrap_entries import STDLIB_ONLY_ENTRIES, bootstrap_first_entries
from tests._fixtures import bare_entry
from tests._fixtures.bare_entry import run_module, sandbox_env

committed_home = bare_entry.committed_home

# module -> (arguments, exit code, text it prints): a run that ends by itself and starts no work.
# Without arguments the child gets a closed stdin, which ends the ones that read requests from it.
RECIPES = {
    "agent.managed_worker": ([], 1, '"type":"hello"'),  # no assignment on stdin: it reports the failure
    "agent.transports.hermes_tools_mcp_server": ([], 0, ""),
    "hermes_cli.kanban_worker_client": ([], 1, "[kanban-worker-exit] rc=1"),  # no claim in the environment
    "hermes_cli.main": (["--help"], 0, "hermes <command> --help"),
    "hermes_cli.plugin_host_child": ([], 0, ""),
    "tui_gateway.compute_host": (["--help"], 0, "compute-host"),
    "tui_gateway.slash_worker": ([], 2, "--session-key"),  # a required argument is missing
}
STDLIB_ONLY_RECIPES = {
    # Nothing to restart: it reads the request, restarts no profile or unit, and reports that.
    "hermes_cli.update_restart_recovery": (
        ["--stdin"], json.dumps({"profiles": [], "serve_units": {"recover": False}}), '"verified": []'),
}


def test_every_entry_has_a_recipe():
    """A new child needs a decision here on how to start it without side effects."""
    assert set(RECIPES) == set(bootstrap_first_entries())
    assert set(STDLIB_ONLY_RECIPES) == STDLIB_ONLY_ENTRIES


@pytest.mark.platforms("any")  # a real child interpreter: import paths and activation are per-OS
@pytest.mark.parametrize("module", sorted(RECIPES))
def test_child_activates_its_dependencies(tmp_path, committed_home, module):
    args, code, printed = RECIPES[module]
    env = {k: v for k, v in committed_home[1].items() if not k.startswith("HERMES_KANBAN_")}

    done = run_module(module, *args, env=sandbox_env(env, tmp_path), cwd=tmp_path)

    assert "No module named" not in done.stdout + done.stderr, done
    assert done.returncode == code and printed in done.stdout + done.stderr, done


@pytest.mark.platforms("any")
@pytest.mark.parametrize("module", sorted(STDLIB_ONLY_RECIPES))
def test_stdlib_only_child_needs_no_dependencies(tmp_path, committed_home, module):
    args, request, printed = STDLIB_ONLY_RECIPES[module]
    env = {**sandbox_env(committed_home[1], tmp_path), "HERMES_HOME": str(tmp_path / "empty")}  # nothing committed

    done = run_module(module, *args, env=env, cwd=tmp_path, stdin=request)

    assert done.returncode == 0 and printed in done.stdout, done

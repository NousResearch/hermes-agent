"""Regression tests proving CLI parser construction defers heavy subcommand imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFERRED_MODULES = (
    "hermes_cli.kanban",
    "hermes_cli.bundles",
    "hermes_cli.moa_cmd",
    "hermes_cli.connectors_cmd",
    "hermes_cli.fallback_cmd",
    "hermes_cli.migrate",
    "agent.lsp.manager",
)


def test_build_cli_parser_defers_heavy_subcommand_modules():
    """Building the top-level CLI parser must not eagerly import heavy handler modules
    or run bundle directory scans on every CLI invocation."""
    probe = "\n".join([
        "import sys",
        "from hermes_cli.main import _build_cli_parser",
        "parser, _ = _build_cli_parser()",
        f"loaded = [m for m in {DEFERRED_MODULES!r} if m in sys.modules]",
        "assert not loaded, f'eagerly imported: {loaded}'",
        "for argv in (['bundles', 'list'], ['moa', 'list'], ['fallback', 'list'], "
        "['connectors', 'list'], ['migrate', 'xai'], ['kanban', 'list'], ['lsp', 'status']):",
        "    ns = parser.parse_args(argv)",
        "    assert callable(getattr(ns, 'func', None)), argv",
    ])
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_agent_lsp_lazy_lsp_service_export():
    """``from agent.lsp import LSPService`` keeps working via module __getattr__."""
    from agent.lsp import LSPService
    from agent.lsp.manager import LSPService as DirectLSPService

    assert LSPService is DirectLSPService

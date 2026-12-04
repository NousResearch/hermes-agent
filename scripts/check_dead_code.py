#!/usr/bin/env python3
"""Report unused code in the shipped tree with vulture (opt-in, not part of CI or scripts/check).

    just dead-code                       # every finding at vulture's default 60% confidence
    just dead-code --min-confidence 100  # only unused arguments and unreachable code

The shipped tree is what a wheel carries: the ``[tool.setuptools.packages.find]`` packages and the
root ``*.py`` modules. Tests, scripts and evals are scanned too, so a name they use is not reported,
but findings in them are dropped. Arguments after the recipe name go to vulture unchanged.

vulture matches names, not objects, so it cannot see code reached through a decorator that
registers it, a ``getattr`` built from a string, or a library base class calling an override. The
tables below name those patterns in this tree; a finding is a lead to verify (``git grep``, the
owning dispatcher), never proof that the code can go.

Exit status is vulture's: 0 clean, 3 when it reports unused code.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Trees scanned only so their uses of shipped names count.
_USAGE_ONLY = ("tests", "scripts", "evals")

# Decorators that register what they decorate with a framework (vulture's fnmatch patterns).
_IGNORED_DECORATORS = {
    "@router.*": "FastAPI routes of the dashboard, web server and plugin dashboards",
    "@*_router.*": "FastAPI routes on named routers (hub_router, manage_router, ...)",
    "@app.*": "FastAPI/Starlette app routes and middleware",
    "@application.*": "aiohttp/FastAPI application routes",
    "@*.event": "discord.py and Teams event handlers",
    "@*.on_card_action": "Teams card-action handlers",
    "@*.command": "discord app-command tree entries",
    "@*.add": "prompt_toolkit key bindings (kb.add, bindings.add)",
    "@discord.ui.button": "discord UI button callbacks",
    "@register": "pm package classes registered by name",
    "@method": "tui_gateway JSON-RPC methods",
    "@field_validator": "Pydantic validators",
    "@model_validator": "Pydantic validators",
}

# Names reached without a literal reference.
_IGNORED_NAMES = {
    "_cmd_*": "acp_adapter/commands.py dispatches getattr(self, f'_cmd_{cmd}')",
    "_hm_cmd_*": "gateway/run_inbound.py dispatches getattr(self, f'_hm_cmd_{canonical}')",
    "_busy_*_command": "gateway/run_busy.py builds f'_busy_{k}_command'",
    "_handle_*_command": "cli.py and gateway/run_busy.py build f'_handle_{name}_command'",
    "*_search_keyless": "plugins/web/keyless_mcp.py looks up globals()[f'{vendor}_search_keyless']",
    "*_extract_keyless": "plugins/web/keyless_mcp.py looks up globals()[f'{vendor}_extract_keyless']",
    "__dir__": "PEP 562 module hook",
    "connection_made": "asyncio.Protocol override",
    "data_received": "asyncio.Protocol override",
    "handle_entityref": "html.parser.HTMLParser override",
    "handle_charref": "html.parser.HTMLParser override",
    "log_request": "http.server.BaseHTTPRequestHandler override",
    "auth_flow": "httpx.Auth override",
    "apply_transformation": "prompt_toolkit Processor override",
    "_adjust_thread_count": "concurrent.futures.ThreadPoolExecutor override",
    "do_process_update": "python-telegram-bot BaseUpdateProcessor override",
    "_handle_simple": "Starlette FileResponse override",
    "_handle_single_range": "Starlette FileResponse override",
    "_handle_multiple_ranges": "Starlette FileResponse override",
}

# Wire models whose fields the TypeScript clients read: vulture sees every field as unused.
_WIRE_SCHEMA_DIRS = ("tui_gateway/contracts/",)


def shipped_roots(root: Path = ROOT) -> list[str]:
    """Top-level packages and root modules a wheel ships, as paths relative to ``root``."""
    with (root / "pyproject.toml").open("rb") as fh:
        include = tomllib.load(fh)["tool"]["setuptools"]["packages"]["find"]["include"]
    packages = sorted({name for name in include if "." not in name and (root / name).is_dir()})
    modules = sorted(p.name for p in root.glob("*.py") if p.name != "setup.py")
    return packages + modules


def is_reported(line: str, shipped: list[str]) -> bool:
    """Whether a vulture output line is about shipped code outside the wire schemas."""
    path = line.split(":", 1)[0].replace("\\", "/")
    if path.startswith(_WIRE_SCHEMA_DIRS):
        return False
    return any(path == entry or path.startswith(entry + "/") for entry in shipped)


def vulture_argv(shipped: list[str], extra: list[str]) -> list[str]:
    return [
        sys.executable, "-m", "vulture", *shipped, *_USAGE_ONLY,
        "--exclude", "node_modules,.venv,venv,__pycache__",
        "--ignore-decorators", ",".join(_IGNORED_DECORATORS),
        "--ignore-names", ",".join(_IGNORED_NAMES),
        *extra,
    ]


def main(argv: list[str]) -> int:
    shipped = shipped_roots()
    proc = subprocess.run(
        vulture_argv(shipped, argv), cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", stdin=subprocess.DEVNULL, timeout=900, check=False,
    )
    if proc.returncode not in (0, 3):
        sys.stderr.write(proc.stdout + proc.stderr)
        return proc.returncode
    findings = [line for line in proc.stdout.splitlines() if is_reported(line, shipped)]
    for line in findings:
        print(line)
    print(f"{len(findings)} possibly unused names in the shipped tree", file=sys.stderr)
    return 3 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""systemd **user** unit rendering + installation for the shared LSP broker.

The broker must not be a child of a gateway (its language servers would count against the
gateway unit's ``MemoryMax``), so it runs as its own socket-activated user service:

    hermes lsp broker install     # writes the units, daemon-reloads, enables + starts the socket

``systemd`` owns the socket (``SocketMode=0600``); the broker adopts ``LISTEN_FDS`` at start.
Installing is idempotent: a unit whose content already matches is not rewritten.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

DEFAULT_UNIT_NAME = "hermes-lsp-broker"
TEMPLATE_FILES = {"service": "hermes-lsp-broker.service.in", "socket": "hermes-lsp-broker.socket.in"}


def repo_root() -> Path:
    """The checkout holding ``agent/`` (``parents[2]`` of this module)."""
    return Path(__file__).resolve().parents[2]


def template_dir(explicit: Optional[os.PathLike | str] = None) -> Path:
    """Directory with the ``*.service.in`` / ``*.socket.in`` templates."""
    if explicit is not None:
        return Path(explicit)
    return Path(os.environ.get("HERMES_LSP_UNIT_TEMPLATE_DIR") or repo_root() / "deploy" / "systemd")


def unit_dir(explicit: Optional[os.PathLike | str] = None) -> Path:
    """``systemctl --user`` unit directory (``HERMES_LSP_UNIT_DIR`` overrides, for tests)."""
    if explicit is not None:
        return Path(explicit)
    return Path(os.environ.get("HERMES_LSP_UNIT_DIR") or Path.home() / ".config" / "systemd" / "user")


def hermes_python() -> str:
    """Interpreter that carries the Hermes dependencies: the checkout's venv when present."""
    override = os.environ.get("HERMES_LSP_BROKER_PYTHON")
    if override:
        return override
    candidate = repo_root() / "venv" / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable


def render_units(
    *,
    unit_name: str = DEFAULT_UNIT_NAME,
    socket_path: Optional[os.PathLike | str] = None,
    python: Optional[str] = None,
    repo: Optional[os.PathLike | str] = None,
    idle_timeout: Optional[float] = None,
    templates: Optional[os.PathLike | str] = None,
) -> dict[str, str]:
    """Return ``{"service": text, "socket": text}`` with every placeholder substituted."""
    from agent.lsp.broker import DEFAULT_IDLE_TIMEOUT, broker_socket_path

    sock = Path(socket_path) if socket_path is not None else broker_socket_path()
    substitutions = {
        "@UNIT@": unit_name,
        "@SOCKET@": str(sock),
        "@PYTHON@": python or hermes_python(),
        "@REPO@": str(repo or repo_root()),
        "@IDLE@": str(int(DEFAULT_IDLE_TIMEOUT if idle_timeout is None else idle_timeout)),
    }
    base = template_dir(templates)
    rendered: dict[str, str] = {}
    for key, filename in TEMPLATE_FILES.items():
        text = (base / filename).read_text(encoding="utf-8")
        for placeholder, value in substitutions.items():
            text = text.replace(placeholder, value)
        rendered[key] = text
    return rendered


def install_units(
    *,
    unit_name: str = DEFAULT_UNIT_NAME,
    dest_dir: Optional[os.PathLike | str] = None,
    socket_path: Optional[os.PathLike | str] = None,
    python: Optional[str] = None,
    repo: Optional[os.PathLike | str] = None,
    idle_timeout: Optional[float] = None,
    templates: Optional[os.PathLike | str] = None,
    enable: bool = False,
    reload: bool = True,
) -> dict[str, Path]:
    """Write ``<unit_name>.service`` + ``.socket``; daemon-reload and (optionally) enable --now."""
    rendered = render_units(unit_name=unit_name, socket_path=socket_path, python=python, repo=repo,
                            idle_timeout=idle_timeout, templates=templates)
    dest = unit_dir(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for key, text in rendered.items():
        path = dest / f"{unit_name}.{key}"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")  # idempotent: untouched when already current
        written[key] = path
    if reload and shutil.which("systemctl"):
        _systemctl("daemon-reload")
    if enable and shutil.which("systemctl"):
        _systemctl("enable", "--now", f"{unit_name}.socket")
    return written


def _systemctl(*args: str) -> bool:
    try:
        proc = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60,
                              check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.strip() + "\n")
    return proc.returncode == 0


def unit_installed(unit_name: str = DEFAULT_UNIT_NAME) -> bool:
    return (unit_dir() / f"{unit_name}.socket").exists()


def broker_status(unit_name: str = DEFAULT_UNIT_NAME, *, socket_path: Optional[os.PathLike | str] = None) -> dict[str, Any]:
    """Merge the live state file (if any), socket presence and installed-unit information."""
    from agent.lsp.broker import read_state

    sock = Path(socket_path) if socket_path is not None else _default_socket()
    state = read_state(sock.parent / "broker-state.json")
    return {
        "unit_name": unit_name,
        "unit_installed": unit_installed(unit_name),
        "socket": str(sock),
        "socket_present": sock.exists(),
        "state": state,
        "running": bool(state) and state.get("broker_pid") is not None,
    }


def _default_socket() -> Path:
    from agent.lsp.broker import broker_socket_path

    return broker_socket_path()


def format_status(info: dict[str, Any]) -> str:
    """Human rendering of :func:`broker_status`."""
    out = ["LSP broker", "==========", f"  unit:      {info['unit_name']} "
           f"({'installed' if info['unit_installed'] else 'NOT installed'})",
           f"  socket:    {info['socket']} ({'present' if info['socket_present'] else 'absent'})"]
    state = info.get("state")
    if not state:
        out.append("  broker:    not running" + ("" if info["socket_present"] else
                                                 " (install: hermes lsp broker install)"))
        return "\n".join(out)
    out += [
        f"  broker:    pid {state.get('broker_pid')}  uptime {state.get('uptime_seconds')}s  "
        f"idle_timeout {state.get('idle_timeout')}s",
    ]
    clients = state.get("clients") or []
    out.append(f"  clients:   {len(clients)}")
    for c in clients:
        out.append(f"    - {c.get('label') or c.get('id')}  server={c.get('server_id') or '-'}  "
                   f"roots={len(c.get('roots') or [])}  docs={len(c.get('documents') or [])}")
    servers = state.get("servers") or []
    out.append(f"  servers:   {len(servers)}")
    for s in servers:
        rss_mb = (s.get("rss_kb") or 0) / 1024
        out.append(f"    - {s.get('server_id')}  pid={s.get('pid')}  rss={rss_mb:.0f}MB  "
                   f"initialized={'yes' if s.get('initialized') else 'no'}  folders={len(s.get('folders') or [])}")
    documents = state.get("documents") or {}
    shared = sum(1 for owners in documents.values() if len(owners) > 1)
    out.append(f"  documents: {len(documents)} open ({shared} shared by >1 client)")
    out.append(f"  last error: {state.get('last_error') or 'none'}")
    return "\n".join(out)


__all__ = [
    "DEFAULT_UNIT_NAME",
    "broker_status",
    "format_status",
    "hermes_python",
    "install_units",
    "render_units",
    "repo_root",
    "template_dir",
    "unit_dir",
    "unit_installed",
]

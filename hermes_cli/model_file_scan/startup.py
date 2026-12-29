"""The warning an agent shows before it uses a local model whose files look wrong.

It warns and never blocks: a pattern match is not proof, and a model that worked yesterday has to
work today. It reads headers and small files only, so nothing is hashed and nothing is loaded.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agent.proxy_bypass import is_loopback_host, split_host_port
from hermes_cli.config import cfg_get, load_config_readonly
from hermes_cli.model_file_scan.findings import FileScan, Severity, printable
from hermes_cli.model_file_scan.folder import scan_path
from hermes_cli.model_file_scan.locate import files_for_model

logger = logging.getLogger(__name__)

_MAX_SHOWN = 3
_MAX_PATH = 1000
_Stamp = tuple[tuple[str, int, int], ...]
_scans: dict[Path, tuple[_Stamp, list[FileScan]]] = {}   # rescanned when any file under the path changes


def _stamp(target: Path) -> _Stamp:
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    stats = [(str(p), p.stat()) for p in files]
    return tuple((name, st.st_size, st.st_mtime_ns) for name, st in stats)


def _scan_cached(target: Path) -> list[FileScan]:
    stamp = _stamp(target)
    hit = _scans.get(target)
    if hit is None or hit[0] != stamp:
        hit = _scans[target] = (stamp, scan_path(target, with_hash=False))
    return hit[1]


def startup_warning(model: str, provider: str, base_url: str) -> str | None:
    """The warning for ``model``, or None. Only a server on this computer can be using these files."""
    if not model or not is_loopback_host(split_host_port(base_url)[0]):
        return None
    if not cfg_get(load_config_readonly(), "security", "local_model_check", default=True):
        return None
    targets = files_for_model(model, provider)
    if not targets:
        logger.debug("Local model check: no file on this computer matches %s; nothing was checked", model)
        return None
    flagged = [(scan, finding) for target in targets for scan in _scan_cached(target)
               for finding in scan.findings if finding.severity >= Severity.WARNING]
    if not flagged:
        return None
    flagged.sort(key=lambda item: -item[1].severity)
    lines = [f"⚠ Check the files of local model {model} before you use it:"]
    lines += [f"  {printable(scan.path.name)}: {finding.message}" for scan, finding in flagged[:_MAX_SHOWN]]
    if len(flagged) > _MAX_SHOWN:
        lines.append(f"  and {len(flagged) - _MAX_SHOWN} more")
    folder = targets[0] if targets[0].is_dir() else targets[0].parent
    lines.append(f'  Details: hermes security scan-model "{printable(str(folder), _MAX_PATH)}"')
    return "\n".join(lines)


def warn_before_use(agent: Any) -> None:
    """Show the warning on ``agent`` before its model is loaded. A subagent has no screen of its own,
    and may use another model than its parent, so its warning goes to the log."""
    try:
        message = startup_warning(agent.model or "", (agent.provider or "").strip().lower(), agent.base_url or "")
    except Exception:
        logger.warning("Local model check failed; %s was not checked", agent.model, exc_info=True)
        return
    if not message:
        return
    if getattr(agent, "_delegate_depth", 0):
        logger.warning("%s", message)
    else:
        agent._emit_startup_warning(message)

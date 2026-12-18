"""browser_exec's harness INSIDE the terminal backend's sandbox (``browser.harness_placement: sandbox``).

By default the Python ``code`` a browser_exec call carries runs in ``python -m browser_harness.run`` on the
Hermes host, even when Bot Desktop places the browser itself in the terminal sandbox (#166881): Chromium is
confined, the agent's Python is not. With ``harness_placement: sandbox`` the harness runs next to that
Chromium instead, through the sandbox's exec stream, against the browser's sandbox-loopback DevTools port
(no host forward involved), so the code sees the sandbox's filesystem, network and credentials, never the
host's.

Fail-closed by construction: this mode never falls back to a host harness. It needs the browser in the
sandbox (Bot Desktop ``placement`` resolving to the terminal backend) and refuses routes that would put the
browser anywhere else (a CDP override, a cloud provider, the user's real profile). The sandbox image must
carry ``browser-harness`` (``nousresearch/hermes-sandbox:desktop`` does).

What stays on the host: screenshot files the code prints are copied out so ``screenshot_path`` and native
vision keep working. What this mode does not do: attach the ``browser_vault`` supervisor (a secret-filling
CDP client on the host) or own the harness daemon from the host; the sandbox's lifetime bounds the daemon.
"""

from __future__ import annotations

import base64
import logging
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

HOST = "host"
SANDBOX = "sandbox"
_PLACEMENTS = (HOST, SANDBOX)

# Exit codes of the in-sandbox wrapper (distinct from the harness's own and from timeout(1)'s 124/137).
_HARNESS_MISSING_RC = 86
_WORKSPACE_RC = 87
_TIMEOUT_RCS = (124, 137)
# Marker the wrapper prints on stderr before the tabs this call created (read back for session teardown).
_TARGETS_MARKER = "\x1ehermes-created-targets\x1e"
_SHOT_MAX_BYTES = 20 * 1024 * 1024
_TASK_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

# $1 workspace leaf, $2 timeout seconds, $3 launcher source; env carries BU_* for the harness. The harness
# runs as a child (not exec) so the created-tabs log can be reported after it exits, whatever its status.
_WRAPPER = (
    'ws="${HOME:-/tmp}/.hermes/browser-use/workspace/$1"; mkdir -p "$ws" || exit ' + str(_WORKSPACE_RC) + '; '
    'export BH_AGENT_WORKSPACE="$ws"; '
    'command -v python3 >/dev/null 2>&1 && python3 -c "import browser_harness.run" >/dev/null 2>&1 '
    '|| exit ' + str(_HARNESS_MISSING_RC) + '; '
    't="$ws/.created-targets-$$"; : > "$t"; export HERMES_BROWSER_CREATED_TARGETS_FILE="$t"; '
    'timeout -k 10 "$2" python3 -c "$3"; rc=$?; '
    'printf "%s\\n" "' + _TARGETS_MARKER + '" >&2; cat "$t" >&2 2>/dev/null; rm -f "$t"; exit $rc'
)

# $1 path, $2 max age seconds, $3 max bytes: base64 of the file when it is a fresh, bounded regular file.
_SHOT_SCRIPT = (
    '[ -f "$1" ] || exit 3; now=$(date +%s); m=$(stat -c %Y "$1") || exit 3; [ $((now - m)) -le "$2" ] || exit 3; '
    's=$(stat -c %s "$1") || exit 3; [ "$s" -le "$3" ] || exit 3; base64 "$1" | tr -d "\\n"'
)


class SandboxHarnessError(RuntimeError):
    """The sandboxed harness cannot run; the message is shown to the model as the tool error."""


def placement(browser_cfg: dict) -> str:
    """``browser.harness_placement`` normalised; an unknown value raises (never guessed as ``host``)."""
    raw = str((browser_cfg or {}).get("harness_placement") or HOST).strip().lower()
    if raw not in _PLACEMENTS:
        raise SandboxHarnessError(
            f"browser.harness_placement is {raw!r}; use one of: {', '.join(_PLACEMENTS)}.")
    return raw


def route_refusal(local: bool, *, cdp_env_set: bool) -> Optional[str]:
    """Why this call cannot run sandboxed, or None. Checked before any browser is created. ``cdp_env_set``:
    the harness environment already carries a BU_CDP_* endpoint (an operator override)."""
    if local:
        return ("browser_exec's `local` (the user's real browser profile) is not available with "
                "browser.harness_placement: sandbox: the harness runs inside the terminal sandbox and drives "
                "only the sandbox's browser.")
    if cdp_env_set:
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but a BU_CDP_* "
                "endpoint is set for this process. Unset it, or set harness_placement: host.")
    from browser.session_cdp import get_cdp_override
    from browser.session_cloud import get_cloud_provider
    if _quiet(get_cdp_override, ""):
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but browser.cdp_url "
                "(/browser connect) points elsewhere. Disconnect it, or set harness_placement: host.")
    if _quiet(get_cloud_provider, None) is not None:
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but a cloud browser "
                "provider is configured. Remove it, or set harness_placement: host.")
    from bots.desktop import placement as bd_placement
    where = bd_placement.resolve()
    if where.where != bd_placement.TERMINAL:
        reason = f" ({where.reason})" if getattr(where, "reason", "") else ""
        return ("browser.harness_placement: sandbox needs the browser inside the terminal sandbox (Bot Desktop "
                f"placed on the terminal backend), but it resolves to {where.where!r}{reason}.")
    return None


def _quiet(fn, default):
    try:
        return fn()
    except Exception as exc:  # a lookup failure must not open a route; callers treat default as "none"
        logger.debug("harness_sandbox: %s failed: %s", getattr(fn, "__name__", fn), exc, exc_info=True)
        return default


def _session(cache_key: str) -> dict[str, Any]:
    from browser.session import get_session_info
    info = get_session_info(cache_key) or {}
    if not (info.get("features") or {}).get("sandbox") or not info.get("sandbox_cdp_url"):
        # Never a host browser: the placement was checked, but a session from another route may be cached.
        raise SandboxHarnessError("browser_exec could not get the sandbox's browser for this session "
                                  "(the session is not a sandbox session); try again.")
    return info


def run(code: str, *, cache_key: str, session: str, task_id: Optional[str], timeout: int,
        launcher_source: str) -> dict[str, Any]:
    """Run ``code`` in the sandbox harness. Returns ``stdout``/``stderr``/``returncode``/``workspace``/
    ``created_targets``/``cdp_url`` (the session's host-side endpoint, for teardown bookkeeping)."""
    from browser.session_sandbox import exec_target
    from terminal_backends import streams
    info = _session(cache_key)
    env, user = exec_target()
    leaf = _TASK_SAFE_RE.sub("_", str(task_id or "default"))[:80] or "default"
    # BH_UPDATE_CHECK=0: the image pins the harness; its "run --update" hint would have the agent unpin it.
    child_env = {"BU_CDP_WS": info["sandbox_cdp_url"], "ANONYMIZED_TELEMETRY": "false", "BH_UPDATE_CHECK": "0"}
    if session:
        child_env["BU_NAME"] = session
    argv = ["bash", "-c", _WRAPPER, "hermes-browser-exec", leaf, str(int(timeout)), launcher_source]
    try:
        proc = streams.run_in(env, argv, child_env=child_env, user=user, timeout=timeout + 30,
                              stdin=code.encode("utf-8"))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise SandboxHarnessError(f"browser_exec could not run in the terminal sandbox: {exc}") from exc
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr, _, targets = proc.stderr.decode("utf-8", "replace").partition(_TARGETS_MARKER)
    if proc.returncode == _HARNESS_MISSING_RC:
        raise SandboxHarnessError(
            "browser-harness is not installed in the terminal sandbox, so browser_exec cannot run there. Use "
            "a sandbox image that ships it (nousresearch/hermes-sandbox:desktop), or install "
            "`browser-harness` in yours.")
    if proc.returncode == _WORKSPACE_RC:
        raise SandboxHarnessError("browser_exec could not create its workspace in the terminal sandbox.")
    if proc.returncode in _TIMEOUT_RCS:
        raise TimeoutError(f"timed out after {timeout}s")
    return {
        "stdout": stdout, "stderr": stderr.rstrip("\n"), "returncode": proc.returncode,
        "workspace": f"~/.hermes/browser-use/workspace/{leaf}",
        "created_targets": list(dict.fromkeys(t.strip() for t in targets.splitlines() if t.strip())),
        "cdp_url": info.get("cdp_url") or "",
    }


def copy_screenshot(path: str, max_age_s: float, dest_dir: Path) -> Optional[str]:
    """Copy a screenshot the sandbox harness wrote (fresh, bounded) to ``dest_dir`` on the host; its host path
    or None. Only the bytes cross: the host never opens a sandbox path."""
    from browser.session_sandbox import exec_target
    from terminal_backends import streams
    suffix = Path(path).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
        return None
    try:
        env, user = exec_target()
        proc = streams.run_in(env, ["bash", "-c", _SHOT_SCRIPT, "hermes-shot", path,
                                    str(int(max_age_s) + 2), str(_SHOT_MAX_BYTES)], user=user, timeout=30)
        if proc.returncode != 0:
            return None
        data = base64.b64decode(proc.stdout, validate=True)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"sandbox-{int(time.time())}-{uuid.uuid4().hex[:8]}{suffix}"
        out.write_bytes(data)
        return str(out)
    except Exception as exc:  # a lost screenshot must not fail the call
        logger.debug("harness_sandbox: screenshot copy of %s failed: %s", shlex.quote(path), exc, exc_info=True)
        return None

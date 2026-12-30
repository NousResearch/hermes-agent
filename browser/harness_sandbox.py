"""browser_exec's harness INSIDE the terminal backend's sandbox (``browser.harness_placement: sandbox``).

By default the Python ``code`` a browser_exec call carries runs in ``python -m browser_harness.run`` on the
Hermes host, even when Bot Desktop places the browser itself in the terminal sandbox (#166881): Chromium is
confined, the agent's Python is not. With ``harness_placement: sandbox`` the harness runs next to that
Chromium instead, through the sandbox's exec stream, against the browser's sandbox-loopback DevTools port
(no host forward involved), so the code sees the sandbox's filesystem and network, host paths
only where they are mounted into it (the operator's volumes and the backend's own mounts: on docker the
persistent /root and /workspace, and read-only skills, declared credential files, attachments and caches),
and nothing else of the host.

Fail-closed by construction: this mode never falls back to a host harness. It needs the browser in the
sandbox (Bot Desktop ``placement`` resolving to the terminal backend) and refuses routes that would put the
browser anywhere else (a CDP override, a cloud provider, the user's real profile). The sandbox image must
carry ``browser-harness`` (``nousresearch/hermes-sandbox:desktop`` images built after this feature do).

What stays on the host: screenshot files the code prints are copied out so ``screenshot_path`` and native
vision keep working. What this mode does not do: attach the ``browser_vault`` supervisor (a secret-filling
CDP client on the host) or own the harness daemon from the host; the sandbox's lifetime bounds the daemon.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)

HOST = "host"
SANDBOX = "sandbox"
_PLACEMENTS = (HOST, SANDBOX)

# The wrapper reports its own outcomes out of band, as one block on stderr, never as an exit code: the harness
# forwards the code's own exit status, so any code we picked (or timeout(1)'s 124/137) could be the script's
# sys.exit() and would be misread. The block sits between two markers that carry a random value of this call, so
# text the script or a process it left behind prints to the same stderr is not taken for it. (Not a secret from
# the script, which could read the wrapper's argv: all it could forge is its own call's result.) In the block: a
# status line (empty when there is nothing to report), the workspace path, then the call's new tabs, one per line.
_REPORT_MARKER = "\x1ehermes-wrapper-report\x1e"
_STATUS_HARNESS_MISSING = "harness-missing"
_STATUS_WORKSPACE = "workspace-failed"
_STATUS_TIMEOUT = "timeout"
_SHOT_MAX_BYTES = 20 * 1024 * 1024
_DAEMON_IDLE_EXIT_S = "1800"
_TASK_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TARGET_ID_RE = re.compile(r"[A-Za-z0-9-]{1,64}")  # a DevTools target id; teardown closes what is recorded

# Found, never imported: importing the harness runs the workspace's agent_helpers.py, whose own error would read
# as "not installed", outside the timeout below.
_HARNESS_INSTALLED = "import importlib.util, sys; sys.exit(importlib.util.find_spec('browser_harness') is None)"

# $1 workspace leaf, $2 timeout seconds, $3 launcher source, $4 this call's report value, $5 profile tag; env
# carries BU_* for the harness. The harness runs as a child (not exec) so the created-tabs log is reported after
# it exits, whatever its status, a timeout included. A 124/137 counts as the timeout only when the deadline
# actually passed: the same codes from an early exit are the script's own (or an OOM kill) and are passed through
# as its status.
# Profiles can share a sandbox (an ssh account, docker_shared_container_key), and the harness names a daemon by
# BU_NAME alone, so each profile gets its own workspace, tmp dir (screenshots, logs) and runtime dir (sockets),
# as on the host. The runtime dir is a short one in /tmp: a 64-character session name leaves an AF_UNIX path 34
# bytes for it. /tmp may be shared, so a name there that is not our own real directory is a failure.
_WRAPPER = (
    'n=$4; base="${HOME:-/tmp}/.hermes/browser-use/$5"; ws="$base/workspace/$1"; run="/tmp/hbh-$(id -u)-$5"; '  # no-tmp: ok — sandbox path, AF_UNIX sun_path budget; claimed 0700 and ownership-checked
    'report() { printf "\\n%s%s\\n%s\\n%s\\n%s\\n%s%s\\n" "' + _REPORT_MARKER + '" "$n" "$1" "$ws" "$2" "'
    + _REPORT_MARKER + '" "$n" >&2; }; '
    '{ mkdir -p "$ws" && { mkdir -m 700 "$run" 2>/dev/null || { [ -d "$run" ] && [ ! -L "$run" ] && [ -O "$run" ]; }; } '
    '&& chmod 700 "$run"; } || { report ' + _STATUS_WORKSPACE + '; exit 1; }; '
    'export BH_AGENT_WORKSPACE="$ws" BH_RUNTIME_DIR="$run" BH_RUNTIME_DIR_SHARED=1 BH_TMP_DIR="$base/tmp" BH_TMP_DIR_SHARED=1; '
    'command -v python3 >/dev/null 2>&1 && python3 -c "' + _HARNESS_INSTALLED + '" >/dev/null 2>&1 '
    '|| { report ' + _STATUS_HARNESS_MISSING + '; exit 1; }; '
    't="$ws/.created-targets-$$"; : > "$t"; export HERMES_BROWSER_CREATED_TARGETS_FILE="$t"; '
    's=$(date +%s); timeout -k 10 "$2" python3 -c "$3"; rc=$?; status=; '
    'if { [ $rc -eq 124 ] || [ $rc -eq 137 ]; } && [ $(( $(date +%s) - s )) -ge "$2" ]; then status=' + _STATUS_TIMEOUT + '; fi; '
    'report "$status" "$(cat "$t" 2>/dev/null)"; rm -f "$t"; exit $rc'
)

# $1 max age seconds, $2 max bytes, then candidate paths: the position of the first one that is a fresh, bounded
# regular file, a newline, and its base64; exit 3 when none is. One exec for all of them: printed page text can
# name hundreds of image paths. A symlink is skipped outright (its own mtime/size are not the target's), and at
# most max+1 bytes are read, so a file grown or swapped after the checks is still bounded; the host rejects
# anything over the limit.
_SHOT_SCRIPT = (
    'age=$1; max=$2; shift 2; now=$(date +%s); i=0; for p in "$@"; do i=$((i + 1)); '
    '[ -L "$p" ] && continue; [ -f "$p" ] || continue; m=$(stat -L -c %Y "$p") || continue; '
    '[ $((now - m)) -le "$age" ] || continue; s=$(stat -L -c %s "$p") || continue; [ "$s" -le "$max" ] || continue; '
    'echo "$i"; head -c $((max + 1)) "$p" | base64 | tr -d "\\n"; exit 0; done; exit 3'
)
# Paths of one call's output that are looked at (the last ones printed), and host copies kept per profile.
_SHOT_CANDIDATES = 40
_SHOT_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
_SHOT_COPIES_KEPT = 20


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
    the harness environment already carries a BU_CDP_* endpoint (an operator override). A lookup that raises is
    the caller's refusal too: an unknown route is never read as "none configured"."""
    if local:
        return ("browser_exec's `local` (the user's real browser profile) is not available with "
                "browser.harness_placement: sandbox: the harness runs inside the terminal sandbox and drives "
                "only the sandbox's browser.")
    if cdp_env_set:
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but a BU_CDP_* "
                "endpoint is set for this process. Unset it, or set harness_placement: host.")
    from browser.lightpanda import using_lightpanda_engine
    from browser.session_cdp import get_cdp_override_raw
    from browser.session_cloud import get_cloud_provider
    from browser.session_real_profile import real_profile_consented
    # Both start on this host whatever the placement, so they are refused before a session is asked for: the
    # session layer would launch them first and only then be told the browser is not the sandbox's.
    if real_profile_consented():
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but browser.use_real_profile "
                "is on, and the user's browser profile runs on this host. Turn it off, or set harness_placement: host.")
    if using_lightpanda_engine():
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but browser.engine is "
                "lightpanda, which runs on this host. Set browser.engine: auto, or harness_placement: host.")
    if get_cdp_override_raw():  # is it configured, no discovery request to an endpoint this call will not use
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but browser.cdp_url "
                "(/browser connect) points elsewhere. Disconnect it, or set harness_placement: host.")
    if get_cloud_provider() is not None:
        return ("browser.harness_placement: sandbox drives the sandbox's own browser, but a cloud browser "
                "provider is configured. Remove it, or set harness_placement: host.")
    from bots.desktop import placement as bd_placement
    where = bd_placement.resolve()
    if where.where != bd_placement.TERMINAL:
        reason = f" ({where.reason})" if getattr(where, "reason", "") else ""
        return ("browser.harness_placement: sandbox needs the browser inside the terminal sandbox (Bot Desktop "
                f"placed on the terminal backend), but it resolves to {where.where!r}{reason}.")
    return None


def _is_sandbox_session(info: dict[str, Any]) -> bool:
    return bool((info.get("features") or {}).get("sandbox") and info.get("sandbox_cdp_url"))


def browser_session(cache_key: str) -> dict[str, Any]:
    """The sandbox browser session for ``cache_key``, starting the sandbox's screen and browser when needed. A
    session cached under the key by another route (made before harness_placement changed, say) is closed once
    and replaced, so a retry can recover. Never a host browser: the settings may have changed since
    :func:`route_refusal` (someone may have been asked for approval in between), so neither lookup may start one."""
    from browser.session import get_session_info
    from browser.session_lifecycle import cleanup_single_session
    info = get_session_info(cache_key, sandbox_only=True) or {}
    if not _is_sandbox_session(info):
        logger.info("harness_sandbox: replacing non-sandbox session cached under %s", cache_key)
        cleanup_single_session(cache_key)
        info = get_session_info(cache_key, sandbox_only=True) or {}
    if not _is_sandbox_session(info):
        raise SandboxHarnessError("browser_exec could not get the sandbox's browser for this session "
                                  "(the browser did not start in the terminal sandbox).")
    return info


def run(code: str, info: dict[str, Any], *, session: str, task_id: Optional[str], timeout: int,
        launcher_source: str, owner: str = "") -> dict[str, Any]:
    """Run ``code`` in the sandbox harness, against the browser of ``info`` (:func:`browser_session`). Returns
    ``created_targets``/``cdp_url`` (the session's host-side endpoint, for teardown bookkeeping) and
    ``timed_out``: a timed-out call still reports the tabs it created, so the caller can record them. ``owner``
    (BH_OWNER) keeps a call without ``session`` on its conversation's own tab of the shared daemon."""
    from browser.session_sandbox import exec_target
    from terminal_backends import streams
    env, user = exec_target()
    leaf = _TASK_SAFE_RE.sub("_", str(task_id or "default"))[:80]
    if leaf in ("", ".", ".."):  # not a directory of its own
        leaf = "default"
    profile = f"p-{hashlib.sha256(hermes_home_key().encode()).hexdigest()[:12]}"
    marker = _REPORT_MARKER + (nonce := uuid.uuid4().hex)
    # BH_UPDATE_CHECK=0: the image pins the harness; its "run --update" hint would have the agent unpin it.
    # BH_IDLE_EXIT: nothing on the host stops a daemon in there, and every session name starts its own; an
    # unused one exits by itself, as the host's idle-daemon expiry does for host daemons.
    child_env = {"BU_CDP_WS": info["sandbox_cdp_url"], "ANONYMIZED_TELEMETRY": "false", "BH_UPDATE_CHECK": "0",
                 "BH_IDLE_EXIT": _DAEMON_IDLE_EXIT_S}
    if session:
        child_env["BU_NAME"] = session
    elif owner:
        child_env["BH_OWNER"] = owner
    argv = ["bash", "-c", _WRAPPER, "hermes-browser-exec", leaf, str(int(timeout)), launcher_source, nonce, profile]
    exec_timed_out = False
    try:
        proc = streams.run_in(env, argv, child_env=child_env, user=user, timeout=timeout + 30,
                              stdin=code.encode("utf-8"))
        raw_out, raw_err, returncode = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        # The exec outlived the wrapper's own limit (a child of the script kept its pipes open, say). What
        # the wrapper had printed by then still names the tabs to record.
        raw_out, raw_err, returncode, exec_timed_out = exc.stdout or b"", exc.stderr or b"", 124, True
    except (OSError, RuntimeError) as exc:
        raise SandboxHarnessError(f"browser_exec could not run in the terminal sandbox: {exc}") from exc
    stdout = raw_out.decode("utf-8", "replace")
    stderr, status, workspace, targets = _split_report(raw_err.decode("utf-8", "replace"), marker)
    if status == _STATUS_HARNESS_MISSING:
        raise SandboxHarnessError(
            "browser-harness is not installed in the terminal sandbox, so browser_exec cannot run there. Use "
            "a sandbox image that ships it (a `nousresearch/hermes-sandbox:desktop` built from this release "
            "or later; older published tags do not), or install `browser-harness` in yours.")
    if status == _STATUS_WORKSPACE:
        raise SandboxHarnessError("browser_exec could not create its workspace and runtime directories in "
                                  "the terminal sandbox.")
    return {
        "timed_out": exec_timed_out or status == _STATUS_TIMEOUT,
        "stdout": stdout, "stderr": stderr, "returncode": returncode, "workspace": workspace,
        "created_targets": targets,
        "cdp_url": info.get("cdp_url") or "",
    }


def _split_report(stderr: str, marker: str) -> tuple[str, str, str, list[str]]:
    """``(script stderr, status, workspace path, created tabs)``: the wrapper's block between the two ``marker``
    lines, and everything around it (a process the script left behind can still write after the block). All
    empty but the first when the exec ended before the wrapper reported."""
    before, found, rest = stderr.partition(f"{marker}\n")
    if not found:
        return stderr.rstrip("\n"), "", "", []
    block, _, after = rest.partition(f"{marker}\n")
    status, workspace, *targets = [*block.split("\n"), "", ""]
    own = "\n".join(part for part in (before.rstrip("\n"), after.rstrip("\n")) if part)
    return own, status, workspace, list(dict.fromkeys(t for t in targets if _TARGET_ID_RE.fullmatch(t)))


def copy_screenshot(paths: list[str], max_age_s: float, dest_dir: Path) -> Optional[str]:
    """Copy the first of ``paths`` that is a screenshot the sandbox harness just wrote (fresh, bounded) to
    ``dest_dir`` on the host; its host path or None. Only the bytes cross: the host never opens a sandbox path."""
    from browser.session_sandbox import exec_target
    from terminal_backends import streams
    paths = [p for p in dict.fromkeys(paths) if Path(p).suffix.lower() in _SHOT_SUFFIXES][:_SHOT_CANDIDATES]
    if not paths:
        return None
    try:
        env, user = exec_target()
        proc = streams.run_in(env, ["bash", "-c", _SHOT_SCRIPT, "hermes-shot", str(int(max_age_s) + 2),
                                    str(_SHOT_MAX_BYTES), *paths], user=user, timeout=30)
        if proc.returncode != 0:
            return None
        position, _, encoded = proc.stdout.partition(b"\n")
        suffix = Path(paths[int(position) - 1]).suffix.lower()
        data = base64.b64decode(encoded, validate=True)
        if len(data) > _SHOT_MAX_BYTES:  # grew or was swapped after the in-sandbox size check
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"sandbox-{int(time.time())}-{uuid.uuid4().hex[:8]}{suffix}"
        out.write_bytes(data)
        _prune_copies(dest_dir)
        return str(out)
    except Exception as exc:  # a lost screenshot must not fail the call
        logger.debug("harness_sandbox: screenshot copy failed: %s", exc, exc_info=True)
        return None


def _prune_copies(dest_dir: Path) -> None:
    """Keep the newest copies only: on the host the harness overwrites one file, here every call adds one.
    The names start with the copy time, so they sort by age."""
    for old in sorted(dest_dir.glob("sandbox-*"), reverse=True)[_SHOT_COPIES_KEPT:]:
        old.unlink(missing_ok=True)

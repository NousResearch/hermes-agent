"""Machine-readable ensure/attach boundary. Only ``attach`` prints a credential: its one ticket."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
from contextlib import redirect_stdout

from hermes_cli import _startup_fast

INVALID_INVOCATION = {"state": "inaccessible", "reason_code": "invalid_invocation", "endpoint": None}


def ensure_exit_code(result) -> int:
    if result.reason_code == "deadline":
        return 5
    if result.reason_code in {"authorization", "profile_mismatch", "gateway_elevated", "gateway_other_session"}:
        return 4
    return {"ready": 0, "incompatible": 3, "draining": 6,
            "inaccessible": 7, "conflict": 7, "starting": 5, "absent": 5}[result.state]


def _verdict_payload(result) -> dict:
    payload = asdict(result)
    del payload["early"]
    if result.endpoint:
        from hermes_cli.gateway_runtime import endpoint_payload
        payload["endpoint"] = endpoint_payload(result.endpoint)
    # The code THIS client (and any gateway it starts) runs, resolved exactly like the owner's
    # ``endpoint.code_sha``: a client that sees them differ is attached to a gateway that
    # outlived ``hermes update`` and must restart it rather than re-attach.
    from hermes_cli.version_info import code_sha
    payload["client_code_sha"] = code_sha()
    return payload


def _emit(payload, code) -> None:
    print(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    raise SystemExit(code)


def cmd_gateway_ensure(args) -> None:
    from hermes_constants import get_hermes_home
    from hermes_cli.gateway_runtime import ensure_gateway_runtime

    try:
        # Legacy imported utilities can print; protocol stdout belongs only to us.
        with redirect_stdout(sys.stderr):
            replace = not getattr(args, "no_replace", False)
            # Desktop asks by variable: an older Hermes would refuse an unknown flag. Not for a gateway we start.
            early = os.environ.pop("HERMES_GATEWAY_EARLY_ATTACH", "") == "1" and replace
            result = ensure_gateway_runtime(get_hermes_home(), timeout=float(args.timeout),
                                            replace_existing=replace, **({"early": True} if early else {}))
        payload, code = _verdict_payload(result), ensure_exit_code(result)
    except (ValueError, TypeError):
        payload, code = INVALID_INVOCATION, 2
    _emit(payload, code)


def cmd_gateway_attach(args) -> None:
    """``ensure``'s verdict plus, once attachable, the owner's WebSocket ``url``, its ``protocol``,
    the dial ``protocols`` and one single-use ``ticket`` for this profile. A refusal adds the
    ``message`` Ink's bootstrap shows (``gateway <state>: <reason>`` lines) and exits like ensure.
    Every reply carries ``start_context.windows_service_session``."""
    from hermes_constants import get_hermes_home
    from hermes_cli.gateway_runtime import GatewayDiscovery
    from hermes_cli.gateway_runtime_attach import (SERVICE_SESSION_START_WARNING, GatewayAttach, TicketUnavailable,
                                                   attach_gateway, failure_message, scrub_client_launch_env,
                                                   stopped_on_purpose, windows_service_session)

    # Where a gateway THIS call starts would run, so a remote client can decide not to ask for one.
    service_session = windows_service_session()
    start_context = {"start_context": {"windows_service_session": service_session}}
    try:
        timeout = float(args.timeout)
    except ValueError:
        timeout = math.nan
    if not math.isfinite(timeout) or timeout <= 0:
        _emit({**INVALID_INVOCATION, **start_context}, 2)
    if args.start and service_session:
        print(SERVICE_SESSION_START_WARNING, file=sys.stderr)
    scrub_client_launch_env()
    with redirect_stdout(sys.stderr):
        try:
            attached = attach_gateway(get_hermes_home(), start=args.start, recover=args.recover, timeout=timeout)
        except TicketUnavailable as exc:
            # Attachable at discovery, then no ticket (the owner went away or refused the grant).
            attached = GatewayAttach(GatewayDiscovery("inaccessible", reason_code="ticket_unavailable",
                                                      detail=exc.detail or exc.reason))
        if (not (args.start or args.recover) and attached.receipt.state == "absent"
                and stopped_on_purpose(get_hermes_home())):
            # A client that reconnects by itself asks without --start, and must not undo this.
            attached = GatewayAttach(GatewayDiscovery(
                "absent", reason_code="stopped", detail="it was stopped on this machine; run: hermes gateway start"))
        payload = {**_verdict_payload(attached.receipt), **start_context}
    if attached.ticket is None:
        message = failure_message(attached.receipt)
        print(message, file=sys.stderr)
        _emit({**payload, "message": message}, ensure_exit_code(attached.receipt))
    _emit(_attached_payload(attached, payload), 0)


def _attached_payload(attached, payload: dict) -> dict:
    from hermes_cli.gateway_client import GATEWAY_WS_PROTOCOL, gateway_ws_target
    url, protocols = gateway_ws_target(attached.receipt.endpoint, attached.ticket)
    return {**payload, "url": url, "protocol": GATEWAY_WS_PROTOCOL, "protocols": protocols, "ticket": attached.ticket}


def cmd_gateway_service_status(args) -> None:
    """``gateway service-status --json``: one read-only JSON line; never starts or installs."""
    from hermes_cli.gateway_setup_service import service_status

    try:
        with redirect_stdout(sys.stderr):
            payload, code = service_status(), 0
    except Exception as exc:  # health: allow BLE001 -- machine boundary: any probe failure is one JSON line
        print(f"gateway service-status: {exc}", file=sys.stderr)
        payload = {"available": False, "backend": None, "installed": False, "enabled": False, "choice": None,
                   "managed": False, "reason": "error"}
        code = 1
    _emit(payload, code)


def answer_service_status_early(argv: list[str]) -> None:
    """``hermes gateway service-status [--json]`` answers from ``hermes_cli.main`` right after profile
    resolution, before startup logging and boot maintenance create anything under HERMES_HOME."""
    if argv[:2] == ["gateway", "service-status"] and set(argv[2:]) <= {"--json"}:
        cmd_gateway_service_status(None)


# The flags each verb's parser takes beside ``--timeout SECONDS`` (``subcommands.gateway``).
_EARLY_FLAGS = {"ensure": {"--json", "--no-replace"}, "attach": {"--json", "--start", "--recover"}}
# A live owner answers within milliseconds; one that does not is left to the full command's own deadline.
_EARLY_TIMEOUT = 1.0


def _early_timeout(argv: list[str]) -> float | None:
    """The probe's budget for a valid ``gateway ensure|attach`` spelled as clients spell it, else None
    (any other spelling, and every invalid one, is the real parser's)."""
    flags, timeout = argv[2:], "60"
    if "--timeout" in flags:
        at = flags.index("--timeout")
        timeout, flags = "".join(flags[at + 1:at + 2]), flags[:at] + flags[at + 2:]
    if (len(set(flags)) != len(flags) or not set(flags) <= _EARLY_FLAGS[argv[1]]
            or {"--start", "--recover"} <= set(flags)):
        return None
    budget = float(timeout)
    return min(_EARLY_TIMEOUT, budget / 4) if math.isfinite(budget) and budget > 0 else None


def _startup_may_decide(home: Path, project_root: Path) -> bool:
    """Whether the startup this answer would skip could route or refuse the command: Windows (launcher
    repair), container routing, a run that ignores the user config (``main_ignored_config`` refuses these verbs),
    or a config backend other than the file one, named by any ``.env``."""
    from hermes_cli.config_backend import user_config_ignored

    if user_config_ignored():
        return True
    if sys.platform == "win32" or any(map(os.path.lexists, (_startup_fast.ROOT_CONTAINER_MODE, home / ".container-mode"))):
        return True
    managed = Path(os.environ.get("HERMES_MANAGED_DIR", "").strip() or "/etc/hermes")
    return "HERMES_CONFIG_BACKEND" in os.environ or any(
        env.exists() and b"HERMES_CONFIG_BACKEND" in env.read_bytes()
        for env in (home / ".env", project_root / ".env", managed / ".env"))


def _ready_owner_payload(argv: list[str]) -> dict | None:
    from hermes_constants import get_hermes_home
    from hermes_cli.boot_bootstrap import maintenance_settled
    from hermes_cli.gateway_runtime import ready_owner
    from hermes_cli.gateway_runtime_attach import attach_gateway, windows_service_session

    home, project_root = get_hermes_home(), Path(_startup_fast.project_root_str())
    timeout = _early_timeout(argv)
    if timeout is None or _startup_may_decide(home, project_root):
        return None
    owner = ready_owner(home, timeout=timeout)
    if owner is None or owner.endpoint is None:
        return None
    payload = _verdict_payload(owner)
    sha = payload["client_code_sha"]
    # Only an owner running this very commit, on a home whose maintenance for it is done.
    if not sha or owner.endpoint.code_sha != sha or not maintenance_settled(project_root, home, sha):
        return None
    if argv[1] == "ensure":
        return payload
    attached = attach_gateway(home, start=False, timeout=timeout)
    if attached.ticket is None or attached.receipt != owner:  # it went away or changed since the look above
        return None
    return _attached_payload(attached, {**payload, "start_context": {"windows_service_session": windows_service_session()}})


def answer_ready_owner_early(argv: list[str]) -> None:
    """``gateway ensure`` and ``gateway attach`` with a current, ready owner answer from ``hermes_cli.main``
    before the rest of its startup: Desktop runs one on every launch. Anything else, any error included,
    returns, and the full command decides."""
    try:
        with redirect_stdout(sys.stderr):
            payload = _ready_owner_payload(argv)
    except (Exception, SystemExit):  # health: allow BLE001 -- the full command runs next and reports it
        return
    if payload is not None:
        _emit(payload, 0)

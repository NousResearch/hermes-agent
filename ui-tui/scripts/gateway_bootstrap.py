"""Ink's gateway bootstrap: a thin wrapper over ``hermes_cli.gateway_runtime_attach.attach_gateway``,
the attach ``hermes gateway attach`` runs. The child is a client, never an agent owner.

``--start`` ensures the owner (first launch). A reconnect discovers only, except ``--recover``
(a bounded slot, ``@hermes/shared/gateway-client`` ``OWNER_RECOVERY_LIMIT`` per window) re-ensures whenever the
owner is not ready: it crashed, ended by its idle exit, was stopped with ``hermes gateway stop``
while this TUI was open, or an older Hermes's gateway answers (ensure replaces that one). Main's TUI
ran its own sidecar and never depended on an external daemon, so an open TUI comes back on its own.
"""
import contextlib
import json
import os
from pathlib import Path
import sys

# The Python root, not this file's location: the TUI product ships this helper in its own
# dist/scripts/ (a separate Nix store path), so parents[2] is only right in a source tree.
# localGatewayBootstrap.ts passes the root it put on PYTHONPATH.
def python_root() -> Path:
    return Path(os.environ.get("HERMES_PYTHON_SRC_ROOT") or Path(__file__).resolve().parents[2])


sys.path.insert(0, str(python_root()))

# The terminal verdict's next step: the client stops retrying on it, so the user needs one. A
# verdict line like the rest, so the TUI echoes it inline (userMessages.ts STDERR_PROBLEM_RE).
BOOTSTRAP_REMEDY = "gateway unavailable: run `hermes pm repair`, then restart the TUI"


def bootstrap(start: bool, recover: bool = False) -> dict:
    from pm.environments import NoCommittedEnvironment, activate_dependencies

    # Ink runs this on HERMES_PYTHON with PYTHONPATH=<root> only. On a source install that is PM's
    # store Python, which owns no packages, and the no-owner discovery fallback already imports one
    # (gateway.status -> utils -> hermes_yaml -> ruamel): boot the committed generation first, as
    # hermes_bootstrap does for every other entry point.
    try:
        activate_dependencies(python_root())
    except NoCommittedEnvironment as exc:
        # Only a missing or unloadable generation is terminal. An I/O error reading the install state (OSError)
        # or a damaged record (RuntimeError) reaches the ordinary failure path below, which the
        # client retries: a one-off read error must not end the TUI's gateway for its lifetime.
        raise ImportError(f"dependency environment unavailable: {exc}") from exc
    from hermes_constants import get_hermes_home
    from hermes_cli.gateway_client import gateway_ws_target
    from hermes_cli.gateway_runtime import DEFAULT_ENSURE_TIMEOUT, GatewayDiscovery
    from hermes_cli.gateway_runtime_attach import (GatewayAttach, TicketUnavailable, attach_gateway,
                                                   failure_message, scrub_client_launch_env)

    scrub_client_launch_env()
    # The same attach `hermes gateway attach` runs, with the cold-boot budget every client gets. Explicit,
    # so it stays hard: Ink kills this helper at a fixed time (localGatewayBootstrap.ts) and needs the
    # verdict before then. The home goes in as the environment names it: attach asks whether a plugin
    # runs the profile elsewhere before it resolves the path, and resolving a link can lead out of the
    # Hermes root, past its marker.
    try:
        attached = attach_gateway(get_hermes_home(), start=start, recover=recover, timeout=DEFAULT_ENSURE_TIMEOUT,
                                  early=True)
    except TicketUnavailable as exc:
        # Attachable, then no ticket: the verdict `hermes gateway attach` reports. Ink echoes only its
        # `gateway inaccessible:` lines inline, the refusal's repair command among them.
        attached = GatewayAttach(GatewayDiscovery("inaccessible", reason_code="ticket_unavailable",
                                                  detail=exc.detail or exc.reason))
    if attached.ticket is None:
        raise RuntimeError(failure_message(attached.receipt))
    endpoint = attached.receipt.endpoint
    url, protocols = gateway_ws_target(endpoint, attached.ticket)
    return {"url": url, "protocols": protocols,
            "profile_id": endpoint.profile_id, "instance_id": endpoint.instance_id}


def save_prompts() -> None:
    """``--save-prompts``: add the prompts on stdin (a JSON list) to this profile's history, for a TUI whose
    gateway did not. The same check as the gateway's own ``prompt.history.add`` leaves out credentials.

    stdin is read before the slow imports, so the TUI can exit as soon as the text is in the pipe."""
    prompts = json.loads(sys.stdin.buffer.read())
    from pm.environments import activate_dependencies

    activate_dependencies(python_root())
    from gateway.session_prompt_history import _append
    from hermes_constants import get_hermes_home

    path = get_hermes_home() / ".hermes_history"
    path.parent.mkdir(parents=True, exist_ok=True)
    for prompt in prompts:
        _append(path, prompt)


if __name__ == "__main__":
    if "--save-prompts" in sys.argv:
        save_prompts()
        sys.exit(0)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = bootstrap("--start" in sys.argv, recover="--recover" in sys.argv)
        print(json.dumps(result))
    # No owner to attach (RuntimeError, the verdict), missing modules, socket/pipe I/O (incl.
    # timeouts), DiscoveryError, bad JSON and rejected grants (ValueError), malformed reply shapes.
    # Anything else still exits 1, with a traceback.
    except ImportError as exc:
        # This interpreter cannot load Hermes at all: no reconnect fixes that, so name it
        # (Ink stops retrying on this verdict: isTerminalBootstrapFailure).
        print(f"gateway unavailable: bootstrap_dependencies\n{exc}\n{BOOTSTRAP_REMEDY}", file=sys.stderr)
        raise SystemExit(1)
    except (OSError, RuntimeError, ValueError, LookupError, AttributeError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)

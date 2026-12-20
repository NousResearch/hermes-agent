"""The Webapp's Test button for a saved gateway: the reachability probe Desktop's
``hermes:connections:test`` runs, from the serving gateway's side.

The HTTP leg is the one Desktop runs first: ``GET <url>/api/status`` with the credential the entry
saves (``X-Hermes-Session-Token`` for a token-mode remote, ``Authorization: Bearer`` for an
oauth-mode sign-in in ``gateway-connection-tokens.json``) plus its extra headers. ``local`` is the
serving gateway itself. SSH entries use the shared reach module's managed tunnel and its
session token, then run the same authenticated HTTP probe; so does a Hermes Cloud machine row (any
row with the machine link): the relay's machine pass, refused while the machine sleeps.
"""

from __future__ import annotations

from typing import Any

from starlette.concurrency import run_in_threadpool

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_reach as reach
from hermes_cli.cloud_agents import sync

_TIMEOUT_S = 8.0


def _credential_headers(connection_id: str) -> tuple[str, dict[str, str]]:
    """``(url, headers)`` from one store read, so the credential always belongs to the URL probed."""
    snap = store.dial_snapshot(connection_id)
    headers = dict(snap["headers"])
    if snap["entry"].get("authMode") == "oauth":
        if not snap["tokens"]:
            raise store.ConnectionStoreError("This connection is not signed in. Sign in to it first.")
        headers["Authorization"] = f"Bearer {snap['tokens']['accessToken']}"
    elif snap["token"]:
        headers["X-Hermes-Session-Token"] = snap["token"]
    else:
        raise store.ConnectionStoreError(
            "This connection has no saved session token. Edit the connection and paste one.")
    if not snap["url"]:
        raise store.ConnectionStoreError("This connection has no gateway address.")
    return snap["url"], headers


async def _probe(base_url: str, headers: dict[str, str]) -> dict[str, Any]:
    import httpx

    from hermes_cli.web_routers.config_env import _endpoint_probe_client

    async with _endpoint_probe_client(base_url, _TIMEOUT_S) as client:
        try:
            resp = await client.get(f"{base_url}/api/status", headers=headers)
        except httpx.HTTPError as exc:
            raise store.ConnectionStoreError(f"Could not reach the gateway: {exc}") from exc
    if resp.status_code in (401, 403):
        raise store.ConnectionStoreError(f"The gateway refused the saved credential (HTTP {resp.status_code}).")
    if resp.status_code >= 400:
        raise store.ConnectionStoreError(f"The gateway answered HTTP {resp.status_code}.")
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return {"ok": True, "baseUrl": base_url, "version": (body or {}).get("version") or None}


async def probe_connection(connection_id: str, actor_token: str = "") -> dict[str, Any]:
    """Raises the store's and the reach path's own errors; the route maps them to HTTP.
    *actor_token*: the viewer a Hermes Cloud machine's pass is minted for (``passes.actor_of``)."""
    entry = store.find_connection(connection_id)
    if entry is None:
        raise store.NoSuchConnection(f'No connection with id "{connection_id}".')
    if entry["kind"] == "local":
        from hermes_cli import __version__

        return {"ok": True, "baseUrl": None, "version": __version__}
    if entry["kind"] == "ssh":
        from hermes_cli import gateway_connections_ssh as ssh
        from hermes_cli.machines_cmd import probe_ssh_machine

        current = store.find_connection(connection_id) or entry
        discovery = await run_in_threadpool(probe_ssh_machine, current)

        if discovery.get("ok"):
            status = discovery.get("hermes_status")
            matched = False
            if (
                not current.get("remoteHermesPath")
                and discovery.get("os") in ("Linux", "Darwin")
                and status in ("found", "absent")
            ):
                updated, matched = await run_in_threadpool(
                    store.set_agent_tools_only, connection_id, status == "absent", expected=current
                )
                if matched:
                    current = updated or store.find_connection(connection_id) or current

            if matched and current.get("agentToolsOnly") is True and status == "absent":
                return {
                    "ok": True,
                    "baseUrl": None,
                    "version": None,
                    "reachable": True,
                    "ssh": {key: discovery.get(key)
                            for key in ("os", "arch", "hostname", "hermes_installed", "hermes_path")},
                }
        else:
            kind = str(discovery.get("error_kind") or "unreachable")
            if kind in ("auth-failed", "unreachable", "timeout", "host-key-changed", "interactive-auth", "credential"):
                raise ssh.SshReachError(kind, str(discovery.get("error") or "Could not reach the SSH machine."))
            # Non-POSIX/indeterminate direct discovery: let the gateway tunnel decide below.

    # A Cloud machine row (the machine link, whatever its kind) is reached the way the relay
    # reaches it: with its pass, and never while its machine sleeps.
    if entry["kind"] == "ssh" or sync.machine_link(entry) is not None:
        target = await run_in_threadpool(reach.resolve_target, connection_id, actor_token=actor_token)
        return await _probe(*target)
    return await _probe(*_credential_headers(entry["id"]))

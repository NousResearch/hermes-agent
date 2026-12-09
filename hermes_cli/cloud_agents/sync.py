"""Fold one account's SUCCESSFUL listing into the shared gateway-connections store.

The gateway is the only writer of auto-saved cloud rows (Electron reads the same file). Rules:

- a machine with a dashboard that is not STARTING gets a ``cloud`` / ``oauth`` row carrying
  ``cloudAccountId``, ``cloudMachineId``, ``autoDiscovered: true``, labelled with its name (the team
  name is appended on a label collision);
- a row saved by hand at the same URL is ADOPTED: it gains the ids, keeps its label and stays
  ``autoDiscovered`` unset;
- a machine whose dashboard URL changed moves its row (same id);
- an ``autoDiscovered`` row absent from a complete successful listing is pruned (and its cached
  pass/sockets cleaned up); a hand-saved/adopted row absent from a listing is never deleted here
  (the snapshot reports it ``missing``); a failed listing never reaches this module;
- the machine this gateway IS (``self``) is never saved, and an auto row for it is removed;
- primary / last-used are never touched, except that they follow a machine whose auto row was
  replaced by the hand-saved row it moved onto (the store resets any other removed row's to local);
- a listing whose account was signed out while it was in flight changes nothing (``held`` is read
  under the registry lock, after which sign-out's own detach runs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

from hermes_cli import gateway_connections as store
from hermes_cli.gateway_connections_normalize import (
    ConnectionStoreError,
    connection_id_for_label,
    label_key,
    normalize_remote_base_url,
    remove_connection,
    unique_label,
)

_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


@dataclass(frozen=True)
class Listing:
    """One account's successful listing as sync needs it."""
    account_id: str
    team_name: str
    machines: tuple[dict, ...]


def machine_link(entry: dict) -> Optional[tuple[str, str]]:
    """``(cloudAccountId, cloudMachineId)``: the server-owned link that makes *entry* a Cloud machine
    row, whatever its ``kind`` (an adopted hand-saved ``remote`` row keeps its own kind and fields)."""
    account_id, machine_id = entry.get("cloudAccountId"), entry.get("cloudMachineId")
    if isinstance(account_id, str) and account_id and isinstance(machine_id, str) and machine_id:
        return account_id, machine_id
    return None


def url_key(url: object) -> Optional[str]:
    try:
        return normalize_remote_base_url(url) if url else None
    except ConnectionStoreError:
        return None


def _dialable(url: str) -> bool:
    """https, or http on loopback (``cloudDashboardUrlAllowed``)."""
    return url.startswith("https://") or urlsplit(url).hostname in _LOOPBACK


def connectable(machine: dict) -> bool:
    url = url_key(machine.get("dashboardUrl"))
    return bool(url) and _dialable(url) and machine.get("status") != "STARTING"


def _label(machine: dict, team: str, taken: set[str]) -> str:
    name = str(machine.get("name") or "").strip() or machine["id"]
    candidate = f"{name} ({team})" if label_key(name) in taken and team else name
    return unique_label(candidate, taken)


_LINK = ("cloudAccountId", "cloudMachineId")


def _place(connections: list[dict], listing: Listing, machine: dict, released: dict[str, str]) -> None:
    """Save *machine* into *connections*; an auto row it no longer needs goes into *released*, mapped
    to the row that took the machine over."""
    url = url_key(machine["dashboardUrl"])
    at_url = next((c for c in connections if c["id"] not in released and c.get("kind") in ("cloud", "remote")
                   and url_key(c.get("url")) == url), None)
    own = next((c for c in connections
                if c.get("cloudAccountId") == listing.account_id and c.get("cloudMachineId") == machine["id"]), None)
    if own is not None:
        if url_key(own.get("url")) == url or (at_url is not None and at_url.get("cloudMachineId")):
            return
        if at_url is None:
            own["url"] = url
            return
        # Moved onto an address a hand-saved row holds: that row is adopted (its fields kept) and the
        # old one lets go of the machine; an auto row has nothing of the user's, so it goes.
        for key in _LINK:
            own.pop(key, None)
        at_url.update(cloudAccountId=listing.account_id, cloudMachineId=machine["id"])
        if own.get("autoDiscovered"):
            released[own["id"]] = at_url["id"]
        return
    if at_url is not None:
        if not at_url.get("cloudMachineId"):
            at_url.update(cloudAccountId=listing.account_id, cloudMachineId=machine["id"])
        return
    live = [c for c in connections if c["id"] not in released]
    label = _label(machine, listing.team_name, {label_key(c["label"]) for c in live})
    connections.append({"id": connection_id_for_label(label, [c["id"] for c in connections]), "kind": "cloud",
                        "label": label, "url": url, "authMode": "oauth", "name": machine.get("name") or machine["id"],
                        "cloudAccountId": listing.account_id, "cloudMachineId": machine["id"], "autoDiscovered": True})


def _without(registry: dict, drop: Callable[[dict], bool]) -> dict:
    for row in [c for c in registry["connections"] if drop(c)]:
        registry = remove_connection(registry, row["id"], suppress_cloud=False)
    return registry


def disconnected_links(registry: dict) -> set[tuple[str, str]]:
    return {
        (item["accountId"], item["machineId"])
        for item in (registry.get("disconnectedCloudMachines") or ())
        if isinstance(item, dict) and item.get("accountId") and item.get("machineId")
    }


def _with_disconnected(registry: dict, entries: list[dict]) -> dict:
    out = dict(registry)
    if entries:
        out["disconnectedCloudMachines"] = entries
    else:
        out.pop("disconnectedCloudMachines", None)
    return out


def _without_disconnected(registry: dict, account_ids: Iterable[str], machine_id: str) -> dict:
    accounts_set = {a for a in account_ids if a}
    kept = [
        item
        for item in (registry.get("disconnectedCloudMachines") or ())
        if not (item.get("accountId") in accounts_set and item.get("machineId") == machine_id)
    ]
    return _with_disconnected(registry, kept)


def _cleanup_pruned(rows: Iterable[dict]) -> None:
    """Drop cached passes, reach state and live relay sockets for pruned auto-discovered rows."""
    items = list(rows)
    if not items:
        return
    from hermes_cli.cloud_agents import passes
    from hermes_cli.gateway_connections_reach import forget
    from hermes_cli.web_routers.webapp_relay_proxy import close_gateway_sockets

    for row in items:
        close_gateway_sockets(row["id"])
        forget(row["id"])
        link = machine_link(row)
        if link is not None:
            passes.forget_machine(*link)


def reconcile(
    listing: Listing,
    is_self: Callable[[dict], bool],
    held: Callable[[], bool],
    *,
    unblock: Optional[tuple[Iterable[str], str]] = None,
    prune_absent: bool = False,
) -> dict:
    """Apply *listing* while its account is still ``held``; returns the registry as written.

    When *unblock* is ``(account_ids, machine_id)``, suppression for that machine is cleared inside
    the same registry lock only if *listing* contains a connectable, non-self entry for it.
    When *prune_absent* is True (a complete account listing, never a single-machine reconnect),
    ``autoDiscovered`` rows for ``listing.account_id`` whose machine id is no longer in
    ``listing.machines`` are removed; hand-saved/adopted rows are left intact so the snapshot keeps
    reporting them ``missing``.
    """
    self_ids = {m["id"] for m in listing.machines if is_self(m)}
    listed_ids = {m["id"] for m in listing.machines}
    pruned: list[dict] = []

    def change(registry: dict):
        pruned.clear()
        if not held():
            return registry, None
        if unblock is not None:
            unblock_accounts, unblock_mid = unblock
            if any(m.get("id") == unblock_mid and connectable(m) and m["id"] not in self_ids for m in listing.machines):
                registry = _without_disconnected(registry, unblock_accounts, unblock_mid)
        registry = _without(registry, lambda c: bool(c.get("autoDiscovered")) and c.get("cloudAccountId")
                            == listing.account_id and c.get("cloudMachineId") in self_ids)
        if prune_absent:
            absent_auto = [
                c for c in registry["connections"]
                if bool(c.get("autoDiscovered"))
                and c.get("cloudAccountId") == listing.account_id
                and c.get("cloudMachineId") not in listed_ids
            ]
            pruned.extend(absent_auto)
            if absent_auto:
                absent_ids = {c["id"] for c in absent_auto}
                registry = _without(registry, lambda c: c["id"] in absent_ids)
        suppressed = disconnected_links(registry)
        connections = [dict(c) for c in registry["connections"]]
        released: dict[str, str] = {}
        for machine in listing.machines:
            if (
                connectable(machine)
                and machine["id"] not in self_ids
                and (listing.account_id, machine["id"]) not in suppressed
            ):
                _place(connections, listing, machine, released)
        # The launch choices follow the machine to the row that took it over, not back to local.
        launch = {key: released.get(registry[key], registry[key]) for key in ("primary", "lastUsed")}
        return _without({**registry, **launch, "connections": connections}, lambda c: c["id"] in released), None

    updated = store.mutate_registry(change)
    _cleanup_pruned(pruned)
    return updated

def detach_account(account_id: str) -> dict:
    """Signing an account out: its auto rows go; hand-saved rows it adopted lose the ids only;
    per-machine disconnect suppressions clear so a later sign-in starts fresh."""
    def change(registry: dict):
        registry = _without(registry, lambda c: c.get("cloudAccountId") == account_id and bool(c.get("autoDiscovered")))
        strip = ("cloudAccountId", "cloudMachineId", "autoDiscovered")
        connections = [
            {k: v for k, v in c.items() if k not in strip} if c.get("cloudAccountId") == account_id else c
            for c in registry["connections"]
        ]
        kept = [item for item in (registry.get("disconnectedCloudMachines") or ()) if item.get("accountId") != account_id]
        return _with_disconnected({**registry, "connections": connections}, kept), None

    return store.mutate_registry(change)


def rows_for(registry: dict, account_id: str) -> list[dict]:
    return [c for c in registry["connections"] if (machine_link(c) or ("",))[0] == account_id]


def missing_rows(registry: dict, account_id: str, listed: Iterable[str]) -> list[dict]:
    ids = set(listed)
    return [c for c in rows_for(registry, account_id) if c["cloudMachineId"] not in ids]

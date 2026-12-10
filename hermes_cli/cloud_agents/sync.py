"""Fold one account's SUCCESSFUL listing into the shared gateway-connections store.

The gateway is the only writer of auto-saved cloud rows (Electron reads the same file). Rules:

- a machine with a dashboard that is not STARTING gets a ``cloud`` / ``oauth`` row carrying
  ``cloudAccountId``, ``cloudMachineId``, ``autoDiscovered: true``, labelled with its name (the team
  name is appended on a label collision);
- a row saved by hand at the same URL is ADOPTED: it gains the ids, keeps its label and stays
  ``autoDiscovered`` unset;
- a machine whose dashboard URL changed moves its row (same id);
- an auto row whose machine is absent from the account's whole listing is removed (the machine was
  deleted or left the team); a hand-saved row that adopted it is kept (the snapshot reports it
  ``missing``); a failed listing never reaches this module;
- the machine this gateway IS (``self``) is never saved, and an auto row for it is removed;
- primary / last-used are never touched, except that they follow a machine whose auto row was
  replaced by the hand-saved row it moved onto (the store resets any other removed row's to local);
- a listing whose account was signed out while it was in flight changes nothing (``held`` is read
  under the registry lock, after which sign-out's own detach runs).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

from hermes_cli import gateway_connections as store
from hermes_cli.cloud_agents import accounts
from hermes_cli.gateway_connections_normalize import (
    ConnectionStoreError,
    connection_id_for_label,
    label_key,
    normalize_remote_base_url,
    remove_connection,
    unique_label,
)

_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
#: Serializes ``reconcile`` and ``detach_account`` across the two store files (gateway-connections
#: and cloud_install_accounts) without nesting ``ui_preferences._store_lock`` (which is non-reentrant).
_SYNC_LOCK = threading.Lock()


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
_LOCAL_LABEL = "This device"


def _self_name(listing: Listing, is_self: Callable[[dict], bool]) -> Optional[str]:
    """The Cloud machine this gateway is, under the name its listing gives it (None: no name)."""
    machine = next((m for m in listing.machines if is_self(m)), None)
    name = str((machine or {}).get("name") or "").strip()
    return name if name and label_key(name) != label_key(_LOCAL_LABEL) else None


def _label_self(registry: dict, name: Optional[str], applied: Optional[str]) -> tuple[dict, Optional[str]]:
    """Name the ``local`` row after this gateway's Cloud machine while the label is ours to set."""
    local = next((c for c in registry["connections"] if c["id"] == "local"), None)
    if local is None or name is None:
        return registry, None
    current = local["label"]
    if label_key(current) != label_key(_LOCAL_LABEL) and current != applied:
        return registry, None  # the user named this machine: keep it
    taken = {label_key(c["label"]) for c in registry["connections"] if c["id"] != "local"}
    label = unique_label(name, taken)
    if label == current:
        return registry, (None if applied == label else label)
    return {**registry, "connections": [{**c, "label": label} if c["id"] == "local" else c
                                        for c in registry["connections"]]}, label


def _place(connections: list[dict], listing: Listing, machine: dict, released: dict[str, str],
           retired: list[str]) -> None:
    """Save *machine* into *connections*; an auto row it no longer needs goes into *released*, mapped
    to the row that took the machine over. A new row never takes a *retired* (just removed) row's id."""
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
    connections.append({"id": connection_id_for_label(label, [c["id"] for c in connections] + retired), "kind": "cloud",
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


def reconcile(
    listing: Listing,
    is_self: Callable[[dict], bool],
    held: Callable[[], bool],
    *,
    unblock: Optional[tuple[Iterable[str], str]] = None,
    complete: bool = False,
) -> dict:
    """Apply *listing* while its account is still ``held``; returns the registry as written.

    *complete* says *listing* is the account's whole answer, so its auto rows for machines the
    listing no longer names are removed (a one-machine reconnect listing is not).

    When *unblock* is ``(account_ids, machine_id)``, suppression for that machine is cleared inside
    the same registry lock only if *listing* contains a connectable, non-self entry for it.
    """
    self_ids = {m["id"] for m in listing.machines if is_self(m)}
    self_name = _self_name(listing, is_self)

    with _SYNC_LOCK:
        applied = accounts.self_label(listing.account_id)
        self_label: Optional[str] = None

        def change(registry: dict):
            nonlocal self_label
            if not held():
                return registry, None
            if unblock is not None:
                unblock_accounts, unblock_mid = unblock
                if any(m.get("id") == unblock_mid and connectable(m) and m["id"] not in self_ids for m in listing.machines):
                    registry = _without_disconnected(registry, unblock_accounts, unblock_mid)
            # Departed machines go before self-labeling and placement, so neither `_label_self` nor a
            # replacement at the same address collides with a departed row. Their ids stay taken in this
            # write: a client or sign-in still naming one must not land on the replacement.
            listed = {m["id"] for m in listing.machines}
            retired = [
                c["id"]
                for c in registry["connections"]
                if c.get("autoDiscovered")
                and c.get("cloudAccountId") == listing.account_id
                and (c.get("cloudMachineId") in self_ids or (complete and c.get("cloudMachineId") not in listed))
            ]
            registry = _without(registry, lambda c: c["id"] in retired)
            registry, self_label = _label_self(registry, self_name, applied)
            suppressed = disconnected_links(registry)
            connections = [dict(c) for c in registry["connections"]]
            released: dict[str, str] = {}
            for machine in listing.machines:
                if (
                    connectable(machine)
                    and machine["id"] not in self_ids
                    and (listing.account_id, machine["id"]) not in suppressed
                ):
                    _place(connections, listing, machine, released, retired)
            # The launch choices follow the machine to the row that took it over, not back to local.
            launch = {key: released.get(registry[key], registry[key]) for key in ("primary", "lastUsed")}
            return _without({**registry, **launch, "connections": connections}, lambda c: c["id"] in released), None

        result = store.mutate_registry(change)
        if self_label is not None:
            accounts.remember_self_label(listing.account_id, self_label)
        return result

def detach_account(account_id: str) -> dict:
    """Signing an account out: its auto rows go; hand-saved rows it adopted lose the ids only;
    per-machine disconnect suppressions clear so a later sign-in starts fresh."""
    with _SYNC_LOCK:
        applied = accounts.self_label(account_id)

        def change(registry: dict):
            registry = _without(registry, lambda c: c.get("cloudAccountId") == account_id and bool(c.get("autoDiscovered")))
            strip = ("cloudAccountId", "cloudMachineId", "autoDiscovered")
            connections = [
                {k: v for k, v in c.items() if k not in strip} if c.get("cloudAccountId") == account_id else c
                for c in registry["connections"]
            ]
            if applied is not None:
                connections = [
                    {**c, "label": _LOCAL_LABEL} if c["id"] == "local" and c["label"] == applied else c
                    for c in connections
                ]
            kept = [item for item in (registry.get("disconnectedCloudMachines") or ()) if item.get("accountId") != account_id]
            return _with_disconnected({**registry, "connections": connections}, kept), None

        result = store.mutate_registry(change)
        if applied is not None:
            accounts.forget_self_label(account_id)
        return result

def rows_for(registry: dict, account_id: str) -> list[dict]:
    return [c for c in registry["connections"] if (machine_link(c) or ("",))[0] == account_id]


def missing_rows(registry: dict, account_id: str, listed: Iterable[str]) -> list[dict]:
    ids = set(listed)
    return [c for c in rows_for(registry, account_id) if c["cloudMachineId"] not in ids]

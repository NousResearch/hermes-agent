"""Gateway-local native logins. The expiry map keeps its old digest entries;
login:<digest> entries pair them with a random integer across renewals.
"""
from __future__ import annotations

import secrets

from fastapi import HTTPException

from hermes_cli import webapp_sign_in as store


def record(request, records, given):
    """Under the record lock, never recreate a login ended during provider I/O."""
    previous = getattr(request.state, "native_renewal", None)
    if previous and previous not in records:
        raise HTTPException(401, "Native sign-in has ended")
    login = records.get("login:" + previous) if previous else (1 << 128) | secrets.randbits(128)
    pairs = {store._digest(token): expires for token, expires in given if token}
    if any(key in records and records.get("login:" + key) != login for key in pairs):
        raise HTTPException(409, "Provider returned a token already in use")
    records.update(pairs)
    if login is not None:  # Legacy renewals stay unlinked until a fresh sign-in.
        records.update({"login:" + key: login for key in pairs})


def is_current(binding: str) -> bool:
    from hermes_cli import browser_credential

    if not binding.startswith("native:"):
        return browser_credential.is_current(binding)
    with store._records_lock:
        login = int(binding.removeprefix("native:"))
        return any(login in records.values() for records in store._records.values())


def revoke(request, token: str, access_token: str = "") -> bool:
    from hermes_cli import web_session_sockets as sockets

    # A running pre-update listener cannot account for its open native sockets.
    if not store.applies(request) or not hasattr(sockets, "_admission_current"):
        return False
    home = store._home(request)
    with store._records_lock:
        records = store._loaded(home)
        login = records.get("login:" + store._digest(token))
        # The provider's access lifetime can exceed the gateway's refresh lifetime.
        if login is None and access_token:
            login = records.get("login:" + store._digest(access_token))
        if login is None:
            return False
        for key in [k for k, value in records.items() if k.startswith("login:") and value == login]:
            del records[key]
            records.pop(key.removeprefix("login:"), None)
        saved = home is None or store._write(home / store.RECORD_PATH, records)
    sockets.close_all(f"native:{login}")
    return bool(saved)

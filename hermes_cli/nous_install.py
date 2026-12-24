"""How this Hermes introduces itself when it signs in to Nous Portal.

The Portal gives each Hermes its own access to the person's connected apps. ``install_name`` is what the
person sees it called there. ``install_resume_key`` is a secret the Portal hands out: sent with the next
sign-in or refresh, it says "the same Hermes as before". Without it a new sign-in is a new agent, which has
no access until the person gives it some.

Keys are kept beside the shared login, one per account, and outlive a sign-out. A Portal that does not know
these fields ignores them and sends no key.
"""

from __future__ import annotations

import json
import logging
import socket
from pathlib import Path
from typing import Any, Optional

from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_cli.auth_store_read import read_store_text

logger = logging.getLogger(__name__)

INSTALL_STORE_FILENAME = "nous_install.json"
# The Portal refuses the whole token request over a longer value.
MAX_NAME_CHARS = 64
MAX_KEY_CHARS = 128


def install_fields(portal_base_url: str, access_token: Optional[str] = None) -> dict[str, str]:
    """The fields for one token request. A refresh passes the *access_token* it renews and sends that
    account's key; a sign-in cannot know who will approve it, so it sends the last one signed in."""
    key = _key_of(portal_base_url, _account_of(access_token)) if access_token else _key_of(portal_base_url)
    return {"install_name": _machine_name(), **({"install_resume_key": key} if key else {})}


def keep_install_key(portal_base_url: str, token_data: dict[str, Any]) -> None:
    """Save the resume key a token response carries. Never raises: the tokens beside it matter more, and
    the Portal sends a new key to a Hermes that comes back without one."""
    key, account = token_data.get("install_resume_key"), _account_of(token_data.get("access_token"))
    if not _is_key(key) or account is None:
        return
    from hermes_cli.auth import _save_private_json
    from hermes_cli.auth_nous import _nous_shared_store_lock
    try:
        with _nous_shared_store_lock():
            store = _read_store()
            _latest, keys = _kept(store, portal_base_url)
            store[portal_base_url.rstrip("/")] = {"latest": account, "keys": {**keys, account: key}}
            _save_private_json(_store_path(), store)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("This Hermes's Portal resume key was not saved: %s", type(exc).__name__)


def keep_taken_over_login(portal_base_url: str, client_id: str, token_data: dict[str, Any], sent: dict[str, str]) -> None:
    """Save the tokens of a sign-in whose *sent* fields held its own account's key, before anything can drop them.

    The Portal has already ended the session this one takes over from, so a sign-in that is cancelled or fails
    from here on would leave only the dead one saved. The copy goes beside the shared login as a renewal, which
    only a profile signed in as the same account picks up. With no shared login there is none to lose."""
    from hermes_cli.auth_nous import (
        _apply_nous_refreshed_tokens, _healed_nous_inference_url, _read_shared_nous_state, _write_shared_nous_state)
    account, key = _account_of(token_data.get("access_token")), sent.get("install_resume_key")
    if key is None or _read_shared_nous_state() is None or _key_of(portal_base_url, account) != key:
        return
    state: dict[str, Any] = {"portal_base_url": portal_base_url, "client_id": client_id}
    _apply_nous_refreshed_tokens(state, token_data, "", inference_base_url=_healed_nous_inference_url(token_data))
    state["grant_obtained_at"] = state["obtained_at"]
    _write_shared_nous_state(state, renewal=True)


def _machine_name() -> str:
    return socket.gethostname().split(".")[0].strip()[:MAX_NAME_CHARS].strip() or "Hermes"


def _account_of(access_token: Any) -> Optional[str]:
    claims = _decode_jwt_claims(access_token)
    return f"{claims.get('org_id') or ''}/{claims['sub']}" if claims.get("sub") else None


def _store_path() -> Path:
    from hermes_cli.auth_nous import _nous_shared_store_path
    return _nous_shared_store_path().with_name(INSTALL_STORE_FILENAME)


def _key_of(portal_base_url: str, *account: Optional[str]) -> Optional[str]:
    """The key held for *account*, or for the last one signed in when none is named."""
    try:
        latest, keys = _kept(_read_store(), portal_base_url)
    except (OSError, RuntimeError) as exc:
        logger.warning("This Hermes's Portal resume key cannot be read: %s", type(exc).__name__)
        return None
    return keys.get(account[0] if account else latest)


def _is_key(value: Any) -> bool:
    return isinstance(value, str) and value == value.strip() and 0 < len(value) <= MAX_KEY_CHARS


def _read_store() -> dict[str, Any]:
    """Raises OSError when the file is there and cannot be read: a writer must not take that for an empty one."""
    try:
        store = json.loads(read_store_text(_store_path()))
    except (FileNotFoundError, ValueError):
        return {}
    return store if isinstance(store, dict) else {}


def _kept(store: dict[str, Any], portal_base_url: str) -> tuple[Optional[str], dict[Optional[str], str]]:
    """The last account signed in to this Portal, and the usable key held for each."""
    entry = store.get(portal_base_url.rstrip("/"))
    if not isinstance(entry, dict) or not isinstance(entry.get("keys"), dict):
        return None, {}
    latest = entry.get("latest")
    return latest if isinstance(latest, str) else None, {a: key for a, key in entry["keys"].items() if _is_key(key)}

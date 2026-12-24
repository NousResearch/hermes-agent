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
MAX_NAME_CHARS = 64


def install_fields(portal_base_url: str, access_token: Optional[str] = None) -> dict[str, str]:
    """The fields for one token request. A refresh passes the *access_token* it renews and sends that
    account's key; a sign-in cannot know who will approve it, so it sends the last one signed in."""
    latest, keys = _kept(_read_store(), portal_base_url)
    key = keys.get(_account_of(access_token) if access_token else latest)
    return {"install_name": _machine_name(), **({"install_resume_key": key} if key else {})}


def keep_install_key(portal_base_url: str, token_data: dict[str, Any]) -> None:
    """Save the resume key a token response carries. Never raises: the tokens beside it matter more, and
    the Portal sends a new key to a Hermes that comes back without one."""
    key, account = token_data.get("install_resume_key"), _account_of(token_data.get("access_token"))
    if not isinstance(key, str) or not key or account is None:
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


def _machine_name() -> str:
    return socket.gethostname().split(".")[0].strip()[:MAX_NAME_CHARS].strip() or "Hermes"


def _account_of(access_token: Any) -> Optional[str]:
    claims = _decode_jwt_claims(access_token)
    return f"{claims.get('org_id') or ''}/{claims['sub']}" if claims.get("sub") else None


def _store_path() -> Path:
    from hermes_cli.auth_nous import _nous_shared_store_path
    return _nous_shared_store_path().with_name(INSTALL_STORE_FILENAME)


def _read_store() -> dict[str, Any]:
    try:
        store = json.loads(read_store_text(_store_path()))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("This Hermes's Portal resume keys cannot be read: %s", type(exc).__name__)
        return {}
    return store if isinstance(store, dict) else {}


def _kept(store: dict[str, Any], portal_base_url: str) -> tuple[Optional[str], dict[Optional[str], str]]:
    """The last account signed in to this Portal, and the key held for each."""
    entry = store.get(portal_base_url.rstrip("/"))
    if not isinstance(entry, dict) or not isinstance(entry.get("keys"), dict):
        return None, {}
    return entry.get("latest"), entry["keys"]

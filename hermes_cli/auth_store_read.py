"""Reading Hermes' own credential stores (``auth.json``, the shared Nous store) while other processes save them."""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Optional

from hermes_platform.host.facts import os_family

# A reader that opens the store while another process's ``os.replace`` swaps it in, or while a scanner holds it
# without read sharing, gets a bare ``PermissionError`` on Windows (the C runtime maps the sharing violation to
# EACCES); the file is intact a moment later. ~0.5 s in all, so a genuine ACL denial still raises, just later.
_READ_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.1, 0.1, 0.1)


def read_store_text(path: Path) -> str:
    """``path.read_text`` (``utf-8-sig``) that rides out a transient Windows sharing hold: the reader-side twin of
    ``utils.files.atomic_replace``'s rename retry. Any other error, and any error off Windows, raises at once."""
    for delay in _READ_RETRY_DELAYS_S:
        try:
            return path.read_text(encoding="utf-8-sig")
        except PermissionError:
            if os_family() != "win32":
                raise
            time.sleep(delay + random.SystemRandom().uniform(0, 0.5 * delay))  # jitter: concurrent readers decorrelate
    return path.read_text(encoding="utf-8-sig")


def _provider_state_in(store: dict[str, Any], provider_id: str) -> Optional[dict[str, Any]]:
    """Shallow copy of ``store["providers"][provider_id]`` when it is a dict, else None."""
    providers = store.get("providers") if store else None
    state = providers.get(provider_id) if isinstance(providers, dict) else None
    return dict(state) if isinstance(state, dict) else None


def _codex_tokens(state: dict[str, Any]) -> bool:
    tokens = state.get("tokens")
    return isinstance(tokens, dict) and bool(tokens.get("access_token") or tokens.get("refresh_token"))


def _shadows_root(store: dict[str, Any], provider_id: str, state: dict[str, Any]) -> bool:
    """False only for a token-less (quarantined) Codex block in a store with no Codex pool rows of its own:
    nothing there is a login, so it must not hide the root's."""
    pool = store.get("credential_pool")
    return provider_id != "openai-codex" or _codex_tokens(state) or bool(isinstance(pool, dict) and pool.get(provider_id))

"""Feature tests. Never use either kind for entitlements.

``evaluate_experiments`` asks the Portal which variant a signed-in person gets. ``experiment_group`` needs
no account and no network: this machine draws its own half and remembers it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from pathlib import Path
from typing import Literal, TypeGuard

import httpx

from hermes_cli.auth_constants import DEFAULT_NOUS_CLIENT_ID, DEFAULT_NOUS_PORTAL_URL

_log = logging.getLogger(__name__)


def valid_experiments(keys: object) -> TypeGuard[list[str]]:
    return isinstance(keys, list) and 1 <= len(keys) <= 5 and all(
        isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,79}", k) for k in keys)


def _device_token() -> str | None:
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth import AuthError, get_provider_auth_state, resolve_nous_access_token
    from hermes_cli.auth_nous import _nous_portal_base_url

    def current_token() -> str | None:
        state = get_provider_auth_state("nous")
        if not state or is_guest_state(state) or state.get("client_id") != DEFAULT_NOUS_CLIENT_ID:
            return None
        portal = state.get("portal_base_url") or DEFAULT_NOUS_PORTAL_URL
        if not isinstance(portal, str) or portal.rstrip("/") != DEFAULT_NOUS_PORTAL_URL:
            return None
        if _nous_portal_base_url(state) != DEFAULT_NOUS_PORTAL_URL:
            return None
        return state.get("access_token")

    try:
        if not current_token():
            return None
        token = resolve_nous_access_token(timeout_seconds=3)
        # The resolver can return a memoised token across a login change.
        return token if token == current_token() else None
    except (AuthError, OSError, ValueError, httpx.HTTPError):
        return None


async def evaluate_experiments(
    experiments: list[str], *, surface: Literal["cli", "desktop", "webapp"] = "cli",
    viewer_token: str | None = None,
) -> dict[str, str]:
    """Call at the decision, never for prefetch. A Webapp must never borrow local credentials."""
    if not valid_experiments(experiments):
        return {}
    variants = dict.fromkeys(experiments, "control")
    payload: dict[str, object] = {"experiments": list(variants)}
    if surface != "webapp":
        payload["surface"] = surface
    try:
        async with asyncio.timeout(4.5):
            token = viewer_token if surface == "webapp" else await asyncio.to_thread(_device_token)
            if not token:
                return variants
            async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
                response = await client.post(
                    f"{DEFAULT_NOUS_PORTAL_URL}/api/oauth/experiments/evaluate",
                    headers={"Authorization": f"Bearer {token}"}, json=payload)
            result = response.json() if response.status_code == 200 else None
            values = result.get("variants") if isinstance(result, dict) else None
            if isinstance(values, dict):
                for key in variants:
                    value = values.get(key)
                    if isinstance(value, str) and value:
                        variants[key] = value
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        _log.warning("Experiment evaluation unavailable; serving control")
    return variants


# A machine can join a test only this long after its first session.
_JOIN_WINDOW_S = 86_400
_GROUPS_FILENAME = "experiments.json"


def experiment_group(name: str) -> Literal["on", "off"] | None:
    """This machine's half of a feature test, or None when it is not in the test.

    The caller decides what None means: the routine offer waits for the result (``cron/routine_offer_gate.py``).

    * Drawn 50/50 once, kept in the root Hermes home and shared by every profile, so one person never
      sees both versions. A drawn group stands until the test leaves the code, whatever changes later.
    * Only a machine whose shared metrics are sent can be compared, so only such a machine is drawn.
      One that answered no is None.
    * Only a machine under a day old joins. An older one has already used Hermes without the test.
    * Until the metrics question is answered, a machine under a day old reads ``off`` and nothing is
      written: shown the feature first and drawn ``off`` a minute later, it would have seen both.

    Unreadable or unwritable state reads None and is never redrawn. Can change during a session.
    """
    from hermes_cli.observability.shared_metrics_experiments import EXPERIMENTS

    if name not in EXPERIMENTS:
        return None
    try:
        return _local_group(name)
    except Exception:  # health: allow BLE001 -- a test must never break the feature it gates
        _log.debug("Experiment group %s unavailable", name, exc_info=True)
        return None


def _local_group(name: str) -> Literal["on", "off"] | None:
    from hermes_cli.config import read_raw_config_readonly
    from hermes_cli.install_identity import _install_id_file_lock
    from hermes_cli.observability.shared_metrics_consent import consent_state
    from hermes_constants import get_default_hermes_root, get_hermes_home
    from utils import atomic_json_write

    root = get_default_hermes_root(home=get_hermes_home())
    path = root / _GROUPS_FILENAME
    groups = _read_groups(path)
    if name in groups:
        return _known(groups[name])
    consent = consent_state(read_raw_config_readonly() or {})
    if (consent["decided"] and not consent["send"]) or not _machine_is_new(root):
        return None
    if not consent["decided"]:
        return "off"
    with _install_id_file_lock(root):
        groups = _read_groups(path)
        if name not in groups:  # another process may have drawn while this one waited
            groups[name] = secrets.choice(("on", "off"))
            atomic_json_write(path, groups, mode=0o600)
    return _known(groups[name])


def _known(group: object) -> Literal["on", "off"] | None:
    return "on" if group == "on" else "off" if group == "off" else None


def _read_groups(path: Path) -> dict[str, object]:
    """The drawn groups; empty only when none were ever drawn. Raises on a damaged file."""
    try:
        groups = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(groups, dict):
        raise ValueError(f"{path.name} is not a mapping")
    return groups


def _machine_is_new(root: Path) -> bool:
    """No profile here had its first session more than a day ago. An unreadable store raises."""
    from hermes_cli.observability.shared_metrics_snapshot import _first_session_started_at

    oldest = time.time() - _JOIN_WINDOW_S
    return all(_first_session_started_at(home) > oldest for home in (root, *(root / "profiles").glob("*")))

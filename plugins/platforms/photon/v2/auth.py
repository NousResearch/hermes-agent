"""Photon 2.0 setup client: device login, project + API key provisioning, shared iMessage line.

Calls go through Photon's own Python SDK (``photonhq-api``, the ``photon`` extra) against
``https://api.photon.codes/v1``. Setup signs the operator in with Photon's device login, or reuses
the project credentials already in the environment, then picks or creates the project, mints a
project API key and assigns the operator's phone number to a shared iMessage line. The gateway
only ever uses the project key; the device-login session exists for setup alone.

Storage sits beside Spectrum's and never replaces it. The key goes to ``~/.hermes/.env`` as
``PHOTON_API_KEY`` (``pho_sk_…``). The project id goes to ``PHOTON_PROJECT_ID`` (``pho_prj_…``) unless a
Spectrum project id is there; ``auth.json`` always has it. The rest is in ``auth.json`` under
``credential_pool``: ``photon_v2`` (device-login session), ``photon_v2_project`` (organization, project
and key ids) and ``photon_v2_user`` (numbers).
"""
from __future__ import annotations

import contextlib
import logging
import os
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

from gateway.platforms._shared import get_scoped_secret as _get_scoped_secret

from ..auth import E164_RE, _load_auth, _normalize_phone, _pool_first, _save_auth, _store_pool_record
from ..auth import load_project_credentials as _spectrum_credentials
from ..auth import load_user_numbers as _spectrum_user_numbers

logger = logging.getLogger(__name__)

try:
    from photon_api import ApiError, PhotonError, TransportError
except ImportError:  # the `photon` extra installs on first use, see ensure_sdk()

    class PhotonError(Exception):  # type: ignore[no-redef]
        """Placeholder until ensure_sdk() binds the SDK's PhotonError."""

    class ApiError(PhotonError):  # type: ignore[no-redef]
        """Placeholder until ensure_sdk() binds the SDK's ApiError."""
        status: int = 0
        headers: dict[str, str] = {}

    class TransportError(PhotonError):  # type: ignore[no-redef]
        """Placeholder until ensure_sdk() binds the SDK's TransportError."""


DEFAULT_API_HOST = "https://api.photon.codes"
DASHBOARD_URL = "https://app.beta.photon.codes"
DEFAULT_PROJECT_NAME = "Hermes Agent"
PROJECT_ID_PREFIX = "pho_prj_"
# What the gateway needs: the event stream and message history (project:read), sends and
# uploads (project:write), and the line mode + assignments for setup and status
# (platforms:read). Seats stay with the account.
PROJECT_KEY_PERMISSIONS = ["project:read", "project:write", "platforms:read"]
DEVICE_CODE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
DEFAULT_POLL_INTERVAL = 5  # RFC 8628 default; Photon's `interval` wins
_KEY_REJECTED_STATUSES = (401, 403, 404, 410)
_SESSION, _PROJECT, _USER = "photon_v2", "photon_v2_project", "photon_v2_user"  # credential_pool keys

_T = TypeVar("_T")


class PhotonAuthError(RuntimeError):
    """A setup step Photon refused for a reason the operator has to fix (shown as-is)."""


def _now() -> int:
    return int(time.time())


# -- SDK plumbing -----------------------------------------------------------------

def sdk_installed() -> bool:
    """PASSIVE probe for the ``photon`` extra: never installs, never imports the client."""
    from pm.extras import available
    return available("photon")


def ensure_sdk() -> bool:
    """Install the ``photon`` extra on first use and bind the SDK's error classes (Slack's pattern)."""
    if PhotonError.__module__ != __name__:
        return True

    def _import() -> dict[str, Any]:
        from photon_api import ApiError, PhotonError, TransportError
        return {"ApiError": ApiError, "PhotonError": PhotonError, "TransportError": TransportError}

    from pm.extras import ensure_and_bind
    return ensure_and_bind("photon", _import, globals())


def _api_host() -> str:
    return (_get_scoped_secret("PHOTON_API_HOST") or DEFAULT_API_HOST).rstrip("/")


def _photon(token: Optional[str] = None, *, timeout: float = 30.0) -> Any:
    """An SDK client sending ``token`` as the bearer credential (none for the device-login calls)."""
    if not ensure_sdk():
        raise RuntimeError("Photon's Python client (the `photon` extra) could not be installed")
    from photon_api.v2026_07_01 import Photon  # over a second of generated models: only when a call is made
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return Photon(base_url=_api_host(), headers=headers, timeout=timeout)


def _data(model: Any) -> Any:
    """A response as plain JSON data, without the members Photon left out."""
    return model.model_dump(mode="json", by_alias=True, exclude_unset=True)


def problem_code(exc: BaseException) -> str:
    """The Photon problem ``code`` (or OAuth ``error``) carried by an ApiError, else ``""``."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return ""
    return str(body.get("code") or body.get("error") or "")


def _once_initialized(
    call: Callable[[], _T], *, timeout_s: float = 90.0,
    sleep_fn: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> _T:
    """``call()``, repeated while Photon still sets up the plan of a project created moments ago."""
    deadline = clock() + timeout_s
    while True:
        try:
            return call()
        except ApiError as e:
            if problem_code(e) != "PROJECT_INITIALIZING" or clock() >= deadline:
                raise
            retry_after = str(e.headers.get("retry-after") or "")
            sleep_fn(min(max(int(retry_after), 1), 15) if retry_after.isdigit() else 3)


# -- Device login (RFC 8628) --------------------------------------------------------

@dataclass
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: Optional[str]
    expires_in: int
    interval: int


def request_device_code() -> DeviceCode:
    """Start Photon's device login (the server picks the client, so no client_id is sent)."""
    with _photon() as photon:
        data = _data(photon.auth.device.authorize())
    return DeviceCode(
        device_code=data["device_code"], user_code=data["user_code"],
        verification_uri=data["verification_uri"],
        verification_uri_complete=data.get("verification_uri_complete"),
        expires_in=int(data["expires_in"]), interval=int(data.get("interval") or DEFAULT_POLL_INTERVAL))


def _token_grant(body: dict[str, Any]) -> dict[str, Any]:
    with _photon() as photon:
        return _data(photon.auth.device.token({"body": body}))


def poll_for_token(
    code: DeviceCode, *, on_pending: Optional[Callable[[], None]] = None,
    sleep_fn: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Poll until the user approves. ``authorization_pending`` and 5xx keep the interval,
    ``slow_down``/429 add 5 s, ``access_denied``/``expired_token`` abort."""
    deadline = clock() + code.expires_in
    interval = code.interval or DEFAULT_POLL_INTERVAL
    grant = {"grant_type": DEVICE_CODE_GRANT, "device_code": code.device_code}
    while clock() < deadline:
        sleep_fn(interval)
        try:
            return _token_grant(grant)
        except TransportError as e:
            logger.warning("photon: device-token poll failed: %s", e)
        except ApiError as e:
            err = problem_code(e)
            if e.status == 429 or err == "slow_down":
                interval += 5
            elif err in ("access_denied", "expired_token"):
                raise RuntimeError(f"Photon login failed: {err}") from e
            elif err != "authorization_pending" and e.status < 500:
                raise RuntimeError(f"Photon device login error: {err or e.status}") from e
        if on_pending:
            on_pending()
    raise TimeoutError("Photon device login timed out")


def _store_session(token: dict[str, Any]) -> str:
    """Persist a device-login token pair; refresh tokens rotate, so always keep the newest."""
    user = token.get("user") or {}
    _store_pool_record(_SESSION, {
        "access_token": token["access_token"], "refresh_token": token["refresh_token"],
        "expires_at": _now() + int(token.get("expires_in") or 0), "email": user.get("email"),
        "issued_at": _now()})
    return str(token["access_token"])


def login_device_flow(
    *, open_browser: bool = True, on_user_code: Optional[Callable[[DeviceCode], None]] = None,
    on_pending: Optional[Callable[[], None]] = None,
) -> str:
    """Run the device login, persist the session and return its account access token."""
    code = request_device_code()
    if on_user_code:
        on_user_code(code)
    if open_browser:
        import webbrowser
        with contextlib.suppress(webbrowser.Error):
            webbrowser.open(code.verification_uri_complete or code.verification_uri, new=2)
    return _store_session(poll_for_token(code, on_pending=on_pending))


def load_account_token() -> Optional[str]:
    """A live account token from the stored device-login session, refreshed when expired.
    None when there is no session or Photon refuses the refresh: sign in again."""
    session = _pool_first(_load_auth(), _SESSION) or {}
    if session.get("access_token") and float(session.get("expires_at") or 0) > time.time() + 30:
        return str(session["access_token"])
    refresh = session.get("refresh_token")
    if not refresh:
        return None
    try:
        return _store_session(_token_grant({"grant_type": "refresh_token", "refresh_token": refresh}))
    except ApiError as e:
        if e.status != 400:
            raise
        clear_session()
        return None


def clear_session() -> None:
    """Forget the device-login session (before signing in again)."""
    from hermes_cli.auth import _auth_store_lock
    with _auth_store_lock():
        auth = _load_auth()
        if auth.get("credential_pool", {}).pop(_SESSION, None) is not None:
            _save_auth(auth)


def signed_in_email() -> Optional[str]:
    session = _pool_first(_load_auth(), _SESSION) or {}
    return session.get("email") if session.get("refresh_token") else None


# -- Organizations and projects -----------------------------------------------------

def list_organizations(token: str) -> list[dict[str, Any]]:
    """The account's organizations, oldest first, each marked ``owned`` when the account owns it."""
    organizations: list[dict[str, Any]] = []
    owned: set[str] = set()
    query: dict[str, Any] = {}
    with _photon(token) as photon:
        while True:
            page = _data(photon.organizations.list_organizations({"query": query}))
            organizations += page.get("organizations") or []
            owned.update(page.get("ownedOrganizationIds") or [])
            if not page.get("nextPageToken"):
                break
            query["pageToken"] = page["nextPageToken"]
    return [{"organization_id": o["organizationId"], "name": o["name"], "owned": o["organizationId"] in owned}
            for o in organizations]


def find_projects_by_name(token: str, organizations: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The projects named ``name`` (case-insensitive) in ``organizations``, the last used first, each with what
    tells it from the others: when it was created, its phone numbers and its last message."""
    target = name.strip().lower()
    found: list[dict[str, Any]] = []
    with _photon(token) as photon:
        for organization in organizations:
            query: dict[str, Any] = {"query": name}
            while True:
                page = _data(photon.organizations.projects.list(
                    {"path": {"organizationId": organization["organization_id"]}, "query": query}))
                found += [{"project_id": str(p["projectId"]), "name": p["name"], "created_at": p["createdAt"],
                           "organization_id": organization["organization_id"], "organization": organization["name"]}
                          for p in page.get("projects") or [] if (p.get("name") or "").strip().lower() == target]
                if not page.get("nextPageToken"):
                    break
                query["pageToken"] = page["nextPageToken"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for project, activity in zip(found, pool.map(lambda p: _project_activity(photon, p["project_id"]), found)):
                project.update(activity)
    return sorted(found, key=lambda p: (p.get("last_message_at") or "", p["created_at"]), reverse=True)


def _project_activity(photon: Any, project_id: str) -> dict[str, Any]:
    """``numbers`` as ``(line, the person it was assigned to)``, with None for a dedicated line that serves
    everyone, and ``last_message_at``. Empty when Photon would not say: a list of projects is no place to fail."""
    path = {"projectId": project_id}
    try:
        latest = _data(photon.projects.list_messages(
            {"path": path, "query": {"pageSize": 1, "order": "desc"}})).get("items") or []
        if _data(photon.projects.platforms.get_imessage({"path": path})).get("mode") == "shared":
            page = _data(photon.projects.platforms.imessage.assignments.list({"path": path, "query": {"pageSize": 100}}))
            numbers = [(a["assignedPhoneNumber"], a["handle"]) for a in page.get("assignments") or []]
        else:
            people = [message.get(role) or {} for message in latest for role in ("sentBy", "receivedBy")]
            numbers = [(p["handle"], None) for p in people if p.get("kind") == "agent"]
    except PhotonError as e:
        logger.debug("photon: could not read the activity of %s: %s", project_id, e)
        return {}
    return {"numbers": numbers, "last_message_at": latest[0]["createdAt"] if latest else None}


def create_project(token: str, organization_id: str, name: str = DEFAULT_PROJECT_NAME) -> str:
    """Create a project and return its id. Slugs are immutable and globally unique, so it gets
    a random suffix rather than one derived from ``name``."""
    with _photon(token) as photon:
        project = _data(photon.organizations.projects.create({
            "path": {"organizationId": organization_id},
            "body": {"name": name, "slug": f"hermes-agent-{uuid.uuid4().hex[:8]}"}}))
    return str(project["projectId"])


def project_exists(token: str, project_id: str) -> bool:
    """False when Photon reports the project missing or deleted."""
    try:
        with _photon(token) as photon:
            photon.projects.get({"path": {"projectId": project_id}})
    except ApiError as e:
        if e.status in (404, 410):
            return False
        raise
    return True


def project_key_rejected(project_id: str, api_key: str) -> bool:
    """True only when Photon definitively refuses ``api_key`` for ``project_id``; network
    trouble is not a rejection, so it never forces a needless new key."""
    try:
        with _photon(api_key) as photon:
            photon.projects.get({"path": {"projectId": project_id}})
    except ApiError as e:
        return e.status in _KEY_REJECTED_STATUSES
    except TransportError as e:
        logger.debug("photon: could not verify the project key: %s", e)
    return False


def mint_project_key(token: str, project_id: str) -> tuple[str, str]:
    """Create the gateway's project API key; returns ``(api_key_id, secret)``. Photon shows the
    secret only in the first response, so a retry that lost it gets the key without one."""
    try:
        with _photon(token) as photon:
            created = _data(photon.projects.create_project_api_key({
                "path": {"projectId": project_id},
                "body": {"name": f"Hermes Agent ({socket.gethostname()})"[:128],
                         "permissions": PROJECT_KEY_PERMISSIONS}}))
    except ApiError as e:
        if problem_code(e) != "API_KEY_LIMIT_REACHED":
            raise
        raise PhotonAuthError(
            f"this project has reached Photon's API key limit; revoke an unused key at {DASHBOARD_URL} "
            "and try again") from e
    if not created.get("secret"):
        revoke_project_key(token, project_id, created["apiKeyId"])
        raise PhotonAuthError("the connection dropped while Photon created the API key; run the command again")
    return str(created["apiKeyId"]), str(created["secret"])


def revoke_project_key(token: str, project_id: str, api_key_id: str) -> None:
    with _photon(token) as photon:
        photon.projects.revoke_project_api_key({"path": {"projectId": project_id, "apiKeyId": api_key_id}})


# -- Runtime credentials ----------------------------------------------------------

def load_runtime_credentials(extra: Optional[dict[str, Any]] = None) -> tuple[Optional[str], Optional[str]]:
    """``(project_id, api_key)`` the gateway runs with. The process env wins (``.env`` is loaded at
    startup), then ``auth.json``, where an install that also keeps its Spectrum project id in
    ``PHOTON_PROJECT_ID`` has the 2.0 one, then the platform's ``extra`` block in config.yaml."""
    extra = extra or {}
    candidates = (_get_scoped_secret("PHOTON_PROJECT_ID"), load_project_record().get("project_id"), extra.get("project_id"))
    project_id = next((str(c) for c in candidates if c and str(c).startswith(PROJECT_ID_PREFIX)), None)
    return project_id, _get_scoped_secret("PHOTON_API_KEY") or extra.get("project_api_key") or None


def load_project_record() -> dict[str, Any]:
    """Organization, project and key ids of the project setup connected (empty before that)."""
    return _pool_first(_load_auth(), _PROJECT) or {}


def store_project_record(
    *, project_id: str, organization_id: Optional[str] = None,
    api_key_id: Optional[str] = None, name: Optional[str] = None, unfinished: bool = False) -> None:
    """Ids -> ``auth.json``. They select nothing: only ``PHOTON_API_KEY`` puts an install on Photon 2.0.
    ``unfinished`` until setup has saved a key for a project it picked: the next run may pick another."""
    record: dict[str, Any] = {"project_id": project_id, "issued_at": _now()}
    record.update({k: v for k, v in (
        ("organization_id", organization_id), ("api_key_id", api_key_id), ("name", name),
        ("unfinished", unfinished)) if v})
    _store_pool_record(_PROJECT, record)


def save_runtime_credentials(project_id: str, api_key: str) -> None:
    """Write the key to ``.env``, and the project id unless that would cover a Spectrum one (in ``.env``, or in
    ``auth.json``, which ``.env`` wins over): Spectrum's credentials stay whole, so an install can go back to them."""
    from hermes_cli.config import save_env_value
    current = _get_scoped_secret("PHOTON_PROJECT_ID") or ""
    _, spectrum_secret = _spectrum_credentials()
    if current.startswith(PROJECT_ID_PREFIX) or not (current or spectrum_secret):
        save_env_value("PHOTON_PROJECT_ID", project_id)
    save_env_value("PHOTON_API_KEY", api_key)


# -- Shared iMessage line -------------------------------------------------------------

def get_imessage_mode(token: str, project_id: str) -> str:
    """``shared`` (pooled lines, one assignment per user) or ``dedicated``."""
    with _photon(token) as photon:
        settings = _data(_once_initialized(
            lambda: photon.projects.platforms.get_imessage({"path": {"projectId": project_id}})))
    return str(settings.get("mode") or "")


def _assignment(record: dict[str, Any]) -> dict[str, Any]:
    # optIn turns "received" once the handle has texted the line since this assignment was
    # created; until then Photon refuses sends to it. Any other state counts as not opted in.
    opted_in = (record.get("optIn") or {}).get("state") == "received"
    return {"handle": record["handle"], "assigned_phone_number": record["assignedPhoneNumber"], "opted_in": opted_in}


def find_line_assignment(token: str, project_id: str, phone: str, *,
                         timeout: float = 30.0) -> Optional[dict[str, Any]]:
    """The active shared-line assignment for ``phone``, or None."""
    target = _normalize_phone(phone)
    query: dict[str, Any] = {"pageSize": 100}
    with _photon(token, timeout=timeout) as photon:
        while True:
            page = _data(photon.projects.platforms.imessage.assignments.list(
                {"path": {"projectId": project_id}, "query": query}))
            for record in page.get("assignments") or []:
                if _normalize_phone(record.get("handle") or "") == target:
                    return _assignment(record)
            if not page.get("nextPageToken"):
                return None
            query["pageToken"] = page["nextPageToken"]


def ensure_line_assignment(
    token: str, project_id: str, *, phone: str, first_name: Optional[str] = None,
    last_name: Optional[str] = None, email: Optional[str] = None) -> tuple[dict[str, Any], bool]:
    """Assign ``phone`` to a shared iMessage line unless it already has one: ``(assignment, created)``.
    An ``email`` makes Photon send the user an invite."""
    if not E164_RE.match(phone):
        raise ValueError(f"phone number must be E.164 (e.g. +15551234567); got {phone!r}")
    existing = find_line_assignment(token, project_id, phone)
    if existing is not None:
        return existing, False
    body: dict[str, Any] = {"handle": phone}
    body.update({k: v for k, v in (("firstName", first_name), ("lastName", last_name), ("email", email)) if v})
    try:
        with _photon(token) as photon:
            created = _data(_once_initialized(lambda: photon.projects.platforms.imessage.assignments.create(
                {"path": {"projectId": project_id}, "body": body})))
    except ApiError as e:
        raced = find_line_assignment(token, project_id, phone) if problem_code(e) == "ASSIGNMENT_EXISTS" else None
        if raced is None:
            raise
        return raced, False
    return _assignment(created), True


def has_texted_line(api_key: str, project_id: str, phone: str, *, timeout: float = 30.0) -> bool:
    """True once ``phone``'s shared-line assignment has opted in: a shared line can only message
    people who have texted it since their assignment, so this is when routing goes live."""
    found = find_line_assignment(api_key, project_id, phone, timeout=timeout)
    return bool(found and found["opted_in"])


def wait_for_first_text(
    api_key: str, project_id: str, phone: str, *, timeout_s: float = 300.0,
    interval_s: float = 5.0, on_waiting: Optional[Callable[[int], None]] = None,
    sleep_fn: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    """Poll until ``phone`` texts the line, bounded by both an attempt cap and a wall-clock
    deadline (each list call can take its 30 s HTTP timeout). A failed call is a missed poll."""
    deadline = clock() + timeout_s
    max_attempts = max(1, int(timeout_s / interval_s))
    for attempt in range(1, max_attempts + 1):
        try:
            if has_texted_line(api_key, project_id, phone):
                return True
        except PhotonError as exc:
            logger.debug("photon: first-text poll failed (attempt %d): %s", attempt, exc)
        if on_waiting is not None:
            on_waiting(attempt)
        if attempt == max_attempts or clock() + interval_s > deadline:
            break
        sleep_fn(interval_s)
    return False


# -- Operator numbers (display metadata) ---------------------------------------------

def store_user_numbers(*, phone_number: str, assigned_phone_number: str) -> None:
    """Persist the non-secret operator numbers for offline ``status`` output."""
    _store_pool_record(_USER, {
        "phone_number": phone_number, "assigned_phone_number": assigned_phone_number, "issued_at": _now()})


def load_user_numbers() -> tuple[Optional[str], Optional[str]]:
    """``(operator_phone_number, assigned_phone_number)``. The operator's own number may still come from
    a Spectrum setup or the allowlist; the assigned one is always Photon 2.0's."""
    entry = _pool_first(_load_auth(), _USER) or {}
    return entry.get("phone_number") or _spectrum_user_numbers()[0], entry.get("assigned_phone_number")


def refresh_user_numbers() -> None:
    """Re-read the operator's assignment from Photon with the runtime key, provisioning nothing."""
    phone, _ = load_user_numbers()
    project_id, api_key = load_runtime_credentials()
    if not (phone and project_id and api_key):
        return
    found = find_line_assignment(api_key, project_id, phone)
    if found:
        store_user_numbers(phone_number=phone, assigned_phone_number=found["assigned_phone_number"])


# -- Credential status (display-only — never emits raw secret material) ---------------

def print_credential_summary(emit: Any = print) -> None:
    """Pretty-print the credential status table via *emit*. Every secret-bearing read is
    reduced to a display literal here; the callback only ever receives the assembled
    banner, so no tainted value escapes to the caller."""
    project_id, api_key = load_runtime_credentials()
    phone, assigned = load_user_numbers()
    email = signed_in_email()
    emit("\n".join((
        "Photon 2.0 iMessage status",
        "──────────────────────────",
        "  Photon account      : " + (f"✓ signed in as {email}" if email else "– not signed in (only setup needs it)"),
        "  project id          : " + (project_id or "✗ missing (run `hermes photon setup`)"),
        "  API key             : " + ("✓ stored" if api_key else "✗ missing (run `hermes photon setup`)"),
        "  my number           : " + (phone or "✗ missing (run `hermes photon setup --phone ...`)"),
        "  assigned number     : " + (assigned or "✗ missing (run `hermes photon setup`)"))))


_STATUS_TIMEOUT_S = 5.0  # `photon status` stays quick when the API is unreachable


def print_routing_status(emit: Any = print) -> None:
    """Live routing row for ``status``: a shared line can only reach a number that has texted
    it since its assignment. Verified against the API, not local markers."""
    phone, assigned = load_user_numbers()
    project_id, api_key = load_runtime_credentials()
    if not (phone and assigned and project_id and api_key):
        return
    try:
        texted = has_texted_line(api_key, project_id, phone, timeout=_STATUS_TIMEOUT_S)
    except (PhotonError, RuntimeError) as e:
        emit(f"  routing             : ? could not verify ({str(e) or type(e).__name__})")
        return
    if texted:
        emit("  routing             : ✓ live (verified: you've texted your line)")
    else:
        emit(f"  routing             : ✗ not live — text {assigned} once from {phone}, then re-check")

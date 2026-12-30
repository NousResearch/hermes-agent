"""Scoped HTTP client for peer hosted-room member turns."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, NoReturn

from gateway.hosted_room_peer import (
    GatewayRoomCatalog, HostedMemberDispatch, saved_machine_target, stored_room_link_url)
from session_rules.hosted_tasks import followup_receipt
from tui_gateway import hosted_room_machine_link as machine_link

if TYPE_CHECKING:
    from persistence.gateway.hosted_rooms import HostedPlacement
    from persistence_assembly import Persistence


logger = logging.getLogger(__name__)


_NOT_ADMITTED_ERRNOS = frozenset(
    value for name in ("ECONNREFUSED", "ENETDOWN", "ENETUNREACH", "EHOSTDOWN", "EHOSTUNREACH")
    if (value := getattr(errno, name, None)) is not None)
_ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# A replay page may legitimately hold many bounded 64 KiB room events; cap it so a peer-sized
# response cannot scale memory use without limit.
MAX_PEER_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_PEER_ERROR_RESPONSE_BYTES = 16 * 1024
_PEER_RESPONSE_CHUNK_BYTES = 64 * 1024

# Receipt fields that must match between a stored receipt and a dispatch.
_RECEIPT_SCOPE_FIELDS = (
    "room_id", "home_install_id", "authority_gateway_id", "authority_epoch",
    "member_id", "target_install_id", "target_profile")
_TERMINAL_RUN_STATES = frozenset({"completed", "failed", "interrupted", "cancelled"})
_ACTIVE_RUN_STATES = frozenset({"queued", "running", "waiting_for_approval", "stopping"})
_KNOWN_RUN_STATES = _TERMINAL_RUN_STATES | _ACTIVE_RUN_STATES
_RUN_STATUS_KEYS = (
    "run_id", "status", "output", "error", "approval", "last_event", "tool", "progress_at",
    "execution_generation")
# Older target gateways wrap these inside the generic dispatch error; normalize locally.
_LEGACY_DISPATCH_MESSAGE_CODES = (
    ("room grant", "invalid_room_grant"),
    ("capability catalog changed", "room_capability_catalog_changed"),
    ("execution policy changed", "room_execution_policy_changed"))
_GRANT_RENEWAL_CODES = frozenset({"invalid_room_grant", "room_reauthorization_required"})
# (error_code, human message) for the two digest checks after a grant refresh.
_EXECUTION_POLICY_CHANGED = (
    "room_execution_policy_changed", "peer room execution policy needs reauthorization")
_CAPABILITY_CHANGED = (
    "room_capability_catalog_changed", "peer room capabilities need reauthorization")
_REAUTHORIZATION_CODES = _GRANT_RENEWAL_CODES | {
    _EXECUTION_POLICY_CHANGED[0], _CAPABILITY_CHANGED[0]}
# Human messages for 401/403 reauthorization codes (any other status keeps the generic text).
_REAUTHORIZATION_MESSAGES = {
    **dict.fromkeys(_GRANT_RENEWAL_CODES, "peer room authorization needs renewal"),
    _EXECUTION_POLICY_CHANGED[0]: _EXECUTION_POLICY_CHANGED[1],
    _CAPABILITY_CHANGED[0]: _CAPABILITY_CHANGED[1]}
_BUDGET_MESSAGES = {
    "size": "peer{kind} response exceeded the RoomLink size limit",
    "time": "peer{kind} response exceeded the RoomLink time budget"}


class _PeerResponseTooLarge(ValueError):
    """A peer response exceeded its endpoint-specific byte budget."""


class _PeerResponseDeadlineExceeded(TimeoutError):
    """A peer response exceeded the request's monotonic wall-clock budget."""


def _set_response_socket_timeout(response: Any, remaining: float) -> None:
    """Best-effort urllib socket timeout tightened to the remaining budget."""
    frontier, seen = [response], set()
    for _depth in range(5):
        next_frontier = []
        for value in frontier:
            if value is None or id(value) in seen:
                continue
            seen.add(id(value))
            setter = getattr(value, "settimeout", None)
            if callable(setter):
                with suppress(OSError, ValueError):
                    setter(max(0.001, remaining))
                return
            next_frontier.extend(getattr(value, field, None) for field in ("fp", "raw", "_sock"))
        frontier = next_frontier


def _read_bounded_response(response: Any, *, max_bytes: int, deadline: float) -> bytes:
    try:
        declared = int(response.headers.get("Content-Length"))
    except (AttributeError, TypeError, ValueError):
        declared = -1
    if declared > max_bytes:
        raise _PeerResponseTooLarge
    reader = getattr(response, "read1", None)
    reader = reader if callable(reader) else response.read
    body = bytearray()
    while len(body) <= max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _PeerResponseDeadlineExceeded
        _set_response_socket_timeout(response, remaining)
        try:
            chunk = reader(min(_PEER_RESPONSE_CHUNK_BYTES, max_bytes + 1 - len(body)))
        except Exception as exc:
            if time.monotonic() >= deadline:
                raise _PeerResponseDeadlineExceeded from exc
            raise
        if not chunk:
            return bytes(body)
        if not isinstance(chunk, (bytes, bytearray)):
            raise ValueError("peer returned a non-byte response")
        body.extend(chunk)
        if len(body) > max_bytes:
            raise _PeerResponseTooLarge
    raise _PeerResponseTooLarge


def _read_body(response: Any, *, max_bytes: int, deadline: float, kind: str, **flags: Any) -> str:
    """Read a bounded body as text; budget overruns become classified ``PeerRunsHTTPError``."""
    try:
        return _read_bounded_response(
            response, max_bytes=max_bytes, deadline=deadline).decode("utf-8", "replace")
    except _PeerResponseTooLarge as exc:
        raise PeerRunsHTTPError(_BUDGET_MESSAGES["size"].format(kind=kind), **flags) from exc
    except _PeerResponseDeadlineExceeded as exc:
        raise PeerRunsHTTPError(
            _BUDGET_MESSAGES["time"].format(kind=kind), retryable=True, **flags) from exc


def _is_proven_pre_admission_failure(exc: BaseException) -> bool:
    """Return whether no HTTP connection could have carried the request."""
    reason: Any = exc
    while isinstance(reason, urllib.error.URLError):
        reason = reason.reason
    return isinstance(reason, (socket.gaierror, machine_link.ConnectFailed)) or (
        isinstance(reason, OSError) and reason.errno in _NOT_ADMITTED_ERRNOS)


def _valid_code(code: Any) -> str | None:
    return code if isinstance(code, str) and _ERROR_CODE_RE.fullmatch(code) else None


def _response_error_code(detail: str) -> str | None:
    """Extract a machine error code without returning response credentials."""
    try:
        payload = json.loads(detail)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        code = _valid_code(error["code"])
        if code == "invalid_room_dispatch":
            message = str(error.get("message") or "").lower()
            for needle, normalized in _LEGACY_DISPATCH_MESSAGE_CODES:
                if needle in message:
                    return normalized
        return code
    return _valid_code(payload.get("code"))


class PeerRunsHTTPError(RuntimeError):
    """Controlled peer HTTP failure."""

    def __init__(
        self, message: str, *, retryable: bool = False, ambiguous: bool = False,
        not_admitted: bool = False, status_code: int | None = None, error_code: str | None = None,
        link_reason: str = "",
    ) -> None:
        super().__init__(message)
        self.retryable, self.ambiguous, self.not_admitted = retryable, ambiguous, not_admitted
        self.status_code, self.error_code = status_code, error_code
        self.link_reason = link_reason  # why a saved machine was not reached, else ""
        self.needs_reauthorization = (
            status_code in {401, 403} and error_code in _REAUTHORIZATION_CODES)


def digest_reauthorization_error(
    catalog: GatewayRoomCatalog, *, capability_digest: str | None,
    execution_policy_digest: str | None) -> PeerRunsHTTPError | None:
    """Return the fail-closed error when a refreshed catalog drifted from the frozen digests.

    Execution policy is checked before capabilities; a ``None`` digest skips its check.
    """
    for expected, actual, (code, message) in (
        (
            execution_policy_digest, catalog.execution_policy.policy_digest,
            _EXECUTION_POLICY_CHANGED),
        (capability_digest, catalog.catalog_digest, _CAPABILITY_CHANGED)):
        if expected is not None and actual != expected:
            return PeerRunsHTTPError(message, status_code=403, error_code=code, not_admitted=True)
    return None


def _proves_no_admission(method: str, path: str) -> bool:
    """Whether a request that never left proves its turn was not admitted. Only a POST can, and not the
    acknowledgement of a lost run, which is sent for a turn the member did admit."""
    return method == "POST" and not path.endswith("/resolve-unknown")


def _run_path(record: Mapping[str, Any], *suffix: str) -> str:
    return "/".join(("/v1/runs", urllib.parse.quote(str(record["run_id"]), safe=""), *suffix))


def _attempt_headers(task_id, execution_generation, thread_id, turn_id):
    return {"X-Hermes-Room-Task": task_id, "X-Hermes-Room-Generation": str(execution_generation),
            "X-Hermes-Room-Thread": thread_id, "X-Hermes-Room-Turn": turn_id}


def _run_status(full: Mapping[str, Any]) -> dict[str, Any]:
    status = {key: full[key] for key in _RUN_STATUS_KEYS if key in full}
    if full.get("status") == "completed" and (cohort := followup_receipt(full.get("room_followup"))) is not None:
        status["room_followup"] = cohort
    if "pending_controls" in full:
        prompt = next((p for p in full["pending_controls"] if p.get("kind") == "approval"), None)
        status["approval"] = None if prompt is None else {
            "request_id": prompt["prompt_id"],
            **{key: prompt[key] for key in ("command", "description", "choices", "edit", "timeout_s")
               if key in prompt}}
    return status


class PeerRunsHTTPClient:
    """Drive a peer's dedicated group session via scoped async Runs APIs."""

    def __init__(
        self, *, base_url: str, api_key: str, timeout_seconds: float = 30,
        total_deadline: bool = False,
        receipt_store: Persistence | None = None, receipt_placement: HostedPlacement = "shared",
        poll_min_seconds: float = 0.1,
        poll_max_seconds: float = 2.0, clock: Callable[[], float] = time.monotonic) -> None:
        base_url, self.transport_security = stored_room_link_url(base_url)
        #: The saved machine this client's requests go through, or "" for a RoomLink URL.
        self.connection_id, self.machine_profile = saved_machine_target(base_url)
        if api_key and len(api_key) < 16:
            raise ValueError("peer API key is missing or too short")
        self.base_url, self.api_key, self.clock = base_url, api_key, clock
        self.timeout_seconds = float(timeout_seconds)
        self.total_deadline = total_deadline
        self.receipt_store, self.receipt_placement = receipt_store, receipt_placement
        if poll_min_seconds <= 0 or poll_max_seconds < poll_min_seconds:
            raise ValueError("peer polling bounds are invalid")
        self.poll_min_seconds = float(poll_min_seconds)
        self.poll_max_seconds = float(poll_max_seconds)
        self._runs: dict[tuple[str, int], dict[str, Any]] = {}
        self._observation_key: tuple[str, int] | None = None
        self._status_cache: dict[str, dict[str, Any]] = {}
        self._recovery_backoff: dict[tuple[str, int], dict[str, Any]] = {}
        self._terminal_receipts: set[tuple[str, int]] = set()
        self._room_scope: dict[str, Any] | None = None

    def bind_receipt_store(self, store: Persistence, *, placement: HostedPlacement) -> None:
        """Attach the gateway-wide durable receipt store idempotently."""
        if self.receipt_store is not None and (self.receipt_store, self.receipt_placement) != (store, placement):
            raise PeerRunsHTTPError("peer receipt store changed")
        self.receipt_store, self.receipt_placement = store, placement

    def bind_room_scope(
        self, *, room_id: str, home_install_id: str, authority_gateway_id: str,
        authority_epoch: int, member_id: str, target_install_id: str, target_profile: str) -> None:
        """Fence every in-memory and durable receipt to one room authority."""
        epoch = int(authority_epoch or 0)
        names = [str(v or "") for v in (
            room_id, home_install_id, authority_gateway_id, member_id, target_install_id,
            target_profile)]
        if not all(names):
            raise PeerRunsHTTPError("peer room receipt scope is incomplete")
        if epoch < 1:
            raise PeerRunsHTTPError("peer room receipt authority epoch is invalid")
        scope = dict(zip(_RECEIPT_SCOPE_FIELDS, names[:3] + [epoch] + names[3:]))
        if self._room_scope == scope:
            return
        self._room_scope, self._observation_key = scope, None
        for table in (
                self._runs, self._status_cache, self._recovery_backoff, self._terminal_receipts):
            table.clear()

    def forget_refusals(self) -> None:
        """A renewed grant: ask again now instead of answering from a refusal of the old one."""
        self._status_cache.clear()
        self._recovery_backoff.clear()

    def _receipt(self, task_id: str, execution_generation: int) -> dict[str, Any] | None:
        """Return the in-memory receipt, falling back to the durable store."""
        record = self._runs.get((task_id, execution_generation))
        if record is not None or self.receipt_store is None or self._room_scope is None:
            return record
        from gateway import hosted_rooms
        identity = {"task_id": task_id, "execution_generation": execution_generation}
        return hosted_rooms.remote_run_receipt(
            self.receipt_store, placement=self.receipt_placement, record={**self._room_scope, **identity})

    def bind_observation(self, *, task_id: str, execution_generation: int) -> None:
        """Pin history/status reads to one exact logical task attempt."""
        key = (str(task_id or ""), int(execution_generation or 0))
        if not key[0] or key[1] < 1:
            raise PeerRunsHTTPError("peer observation identity is invalid")
        if self._observation_key == key:
            return
        for terminal_key in self._terminal_receipts - {key}:
            self._runs.pop(terminal_key, None)
        self._terminal_receipts.intersection_update({key})
        self._observation_key = key
        self._status_cache.clear()
        self._recovery_backoff.clear()

    def _request(
        self, path: str, *, method: str = "GET", body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None, room_grant: str | None = None) -> dict[str, Any]:
        if self.connection_id:
            return self._machine_request(path, method=method, body=body, headers=headers, room_grant=room_grant)
        return self._send(self.base_url, path, method=method, body=body, headers={
            "Authorization": f"HermesRoom {room_grant}" if room_grant else f"Bearer {self.api_key}",
            **(headers or {})})

    def _machine_request(
        self, path: str, *, method: str, body: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None, room_grant: str | None) -> dict[str, Any]:
        """Send over the saved machine: its own sign-in in the headers it uses, the grant in
        ``X-Hermes-Room-Grant``. Its 401 to that sign-in is before any forwarding and earns one renewed
        sign-in and one resend. A failure to reach it is a proven non-admission, for a POST only: a
        failed status read of an admitted run proves nothing about the run."""
        grant, rejected = self._require_room_grant(room_grant or ""), ""

        def unreached(reason: str, code: str | None = None) -> PeerRunsHTTPError:
            return PeerRunsHTTPError(
                f"the member's machine cannot be reached: {reason}", retryable=True,
                not_admitted=_proves_no_admission(method, path), link_reason=reason,
                status_code=401 if code else None, error_code=code)
        for attempt in range(2):
            try:
                target = machine_link.resolve(self.connection_id, rejected=rejected, timeout=self.timeout_seconds)
            except machine_link.MachineUnreachable as exc:
                raise unreached(exc.reason) from exc
            try:
                return self._send(
                    f"{target.base_url}/api/room-link/p/{urllib.parse.quote(self.machine_profile, safe='')}", path, method=method, body=body,
                    headers={**target.headers, "X-Hermes-Room-Grant": grant, **(headers or {})},
                    opener=machine_link.open_direct)
            except PeerRunsHTTPError as exc:
                if exc.status_code == 401 and not exc.needs_reauthorization:
                    machine_link.forget(self.connection_id)
                    if attempt:
                        raise unreached("sign_in_required", "machine_sign_in_refused") from exc
                    rejected = target.bearer
                    continue
                if exc.status_code is None:
                    machine_link.forget(self.connection_id)
                    exc.link_reason = "unreachable"
                elif exc.status_code == 503 and exc.error_code == "gateway_unavailable":
                    # Its web listener answers, its gateway does not run: nothing was forwarded.
                    raise unreached("gateway_unavailable") from exc
                elif exc.error_code == "profile_unknown":
                    exc.link_reason = "profile_unknown"
                elif exc.status_code in {404, 405} and exc.error_code is None:
                    exc.link_reason = "member_update_required"  # its web listener has no RoomLink routes
                raise
        raise AssertionError("unreachable")

    def _send(
        self, base_url: str, path: str, *, method: str, body: Mapping[str, Any] | None,
        headers: Mapping[str, str], opener: Callable[..., Any] | None = None) -> dict[str, Any]:
        if opener is None:
            from hermes_cli.urllib_security import open_credentialed_url as opener
            if self.total_deadline:
                from tui_gateway.hosted_room_peer_deadline import open_peer_url as opener
        deadline, ambiguous = time.monotonic() + self.timeout_seconds, method == "POST"
        request = urllib.request.Request(
            f"{base_url}{path}", method=method,
            data=None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={
                "Content-Type": "application/json", "User-Agent": "Hermes-RoomLink/1.0",
                **headers})
        try:
            with opener(request, timeout=self.timeout_seconds) as response:
                raw = _read_body(
                    response, max_bytes=MAX_PEER_RESPONSE_BYTES, deadline=deadline, kind="",
                    ambiguous=ambiguous)
        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc, method=method, path=path, deadline=deadline)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            not_admitted = _proves_no_admission(method, path) and _is_proven_pre_admission_failure(exc)
            raise PeerRunsHTTPError(
                "peer RoomLink endpoint is unreachable", retryable=True,
                ambiguous=ambiguous and not not_admitted, not_admitted=not_admitted,
            ) from exc
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            raise PeerRunsHTTPError(
                "peer returned non-JSON data",
                retryable=ambiguous,
                ambiguous=ambiguous,
            ) from exc
        if not isinstance(payload, dict):
            raise PeerRunsHTTPError(
                "peer returned a non-object response",
                retryable=ambiguous,
                ambiguous=ambiguous,
            )
        return payload

    @staticmethod
    def _raise_http_error(
        exc: urllib.error.HTTPError, *, method: str, path: str, deadline: float) -> NoReturn:
        """Raise the classified PeerRunsHTTPError for an HTTP error response."""
        # A 4xx refuses this admission request before any run starts (the target answers 429
        # only for keys it holds no run for), except a 409 idempotency_key_conflict: a run
        # already exists under this key. Any other 409 (permission_denied, admission_conflict)
        # is a proven refusal. A 409 whose code cannot be read stays uncertain.
        admission = method == "POST" and path == "/v1/runs"

        def flags(conflict: bool) -> dict[str, Any]:
            return {"ambiguous": method == "POST" and (exc.code >= 500 or conflict), "status_code": exc.code,
                    "not_admitted": admission and 400 <= exc.code < 500 and not conflict}
        try:
            # Until its code is read, a 409 on admission is uncertain.
            detail = _read_body(
                exc, max_bytes=MAX_PEER_ERROR_RESPONSE_BYTES, deadline=deadline, kind=" error",
                **flags(admission and exc.code == 409))[:500]
        except PeerRunsHTTPError:
            raise
        except Exception:
            detail = ""
        error_code = _response_error_code(detail)
        conflict = admission and exc.code == 409 and error_code in {None, "idempotency_key_conflict"}
        logger.debug(
            "Peer RoomLink request returned HTTP %s (%s)", exc.code, error_code or "no-code")
        renewal = exc.code in {401, 403} and error_code in _GRANT_RENEWAL_CODES
        drift = exc.code == 403 and error_code in {
            _EXECUTION_POLICY_CHANGED[0], _CAPABILITY_CHANGED[0]}
        raise PeerRunsHTTPError(
            _REAUTHORIZATION_MESSAGES[error_code] if renewal or drift
            else f"peer rejected {method} {path} with HTTP {exc.code}",
            retryable=exc.code in {408, 425, 429} or exc.code >= 500,
            error_code=error_code, **flags(conflict),
        ) from exc

    def prepare(
        self, *, room_id: str, profile: str, source: str, grant: str, create: bool,
        expected_session_id: str | None = None) -> Mapping[str, Any] | None:
        if source != "bot_room":
            raise PeerRunsHTTPError("peer room source must be bot_room")
        self._require_room_grant(grant)
        logical_session = "roomlink_" + hashlib.sha256(
            f"{room_id}\0{profile}".encode()).hexdigest()[:32]
        if expected_session_id and expected_session_id != logical_session:
            raise PeerRunsHTTPError("peer room session identity changed")
        return {"session_id": logical_session, "title": f"Group: {room_id}", "source": source}

    def _checked_dispatch(self, dispatch: Mapping[str, Any], grant: str) -> HostedMemberDispatch:
        """Validate a dispatch, its grant, and pin scope + observation to it."""
        checked = HostedMemberDispatch.from_mapping(dispatch)
        self._require_room_grant(grant)
        self.bind_room_scope(**{f: getattr(checked, f) for f in _RECEIPT_SCOPE_FIELDS})
        self.bind_observation(
            task_id=checked.task_id, execution_generation=checked.execution_generation)
        return checked

    def dispatch(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any]:
        return self._admit_dispatch(self._checked_dispatch(dispatch, grant), grant=grant)

    def recover_dispatch(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any]:
        """Recover one exact admission by receipt or idempotent POST replay."""
        checked = self._checked_dispatch(dispatch, grant)
        existing = self._receipt(checked.task_id, checked.execution_generation)
        if existing is not None:
            if any(existing[field] != getattr(checked, field) for field in _RECEIPT_SCOPE_FIELDS):
                raise PeerRunsHTTPError("peer run receipt conflicts with the recovered dispatch")
            return self._accepted(
                checked, run_id=str(existing["run_id"]), session_id=str(existing["session_id"]),
                replayed=True)
        key, now = (checked.task_id, checked.execution_generation), self.clock()
        backoff = self._recovery_backoff.get(key)
        if backoff is not None and now < float(backoff["next_attempt_at"]):
            raise PeerRunsHTTPError(
                "peer admission recovery is backing off", retryable=True, ambiguous=True)
        try:
            recovered = self._admit_dispatch(checked, grant=grant)
        except PeerRunsHTTPError as exc:
            if exc.retryable or exc.ambiguous:
                delay = self._next_poll_delay(backoff)
                self._recovery_backoff = {key: {"delay": delay, "next_attempt_at": now + delay}}
            raise
        self._recovery_backoff.pop(key, None)
        return recovered

    def close_admission(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any]:
        """Find the run this admission's key started, never starting it: by receipt, else by
        asking the member gateway to look the key up and close it when unused
        (``POST /v1/room-members/runs/close``). ``{"closed": True}`` means nothing runs under the
        key and nothing ever will; otherwise the receipt is saved and the accepted run returned.
        A member too old to answer raises (404/405 on the route): Discard then keeps the turn,
        since replaying the admission to find out could start it."""
        checked = self._checked_dispatch(dispatch, grant)
        existing = self._receipt(checked.task_id, checked.execution_generation)
        if existing is not None:
            return self._accepted(
                checked, run_id=str(existing["run_id"]), session_id=str(existing["session_id"]),
                replayed=True)
        result = self._scoped_post("/v1/room-members/runs/close", grant, body={
            "task_id": checked.task_id, "execution_generation": checked.execution_generation})
        if result.get("closed") is True:
            return {"closed": True}
        run_id = str(result.get("run_id") or "")
        if not run_id:
            raise PeerRunsHTTPError("peer answered a run close with no run")
        session_id = self._session_id(checked, grant=grant)
        self._save_receipt(checked, run_id=run_id, session_id=session_id)
        return self._accepted(checked, run_id=run_id, session_id=session_id, replayed=True)

    @staticmethod
    def _accepted(
        checked: HostedMemberDispatch, *, run_id: str, session_id: str, replayed: bool,
    ) -> dict[str, Any]:
        return {
            "status": "accepted", "task_id": checked.task_id,
            "execution_generation": checked.execution_generation, "run_id": run_id,
            "session_id": session_id, "replayed": replayed}

    def _admit_dispatch(self, checked: HostedMemberDispatch, *, grant: str) -> Mapping[str, Any]:
        session_id = self._session_id(checked, grant=grant)

        headers = {"Idempotency-Key": f"room:{checked.task_id}:{checked.execution_generation}"}
        if followup := checked.room_followup:
            origin = self._room_attempt_receipt(followup["task_id"], followup["execution_generation"])
            if origin is None:
                raise PeerRunsHTTPError("peer room follow-up has no originating run", not_admitted=True)
            headers["X-Hermes-Room-Parent-Run"] = origin["run_id"]

        def admit() -> dict[str, Any]:
            result = self._request(
                "/v1/runs", method="POST",
                body={"input": checked.prompt, "hosted_room_dispatch": checked.as_mapping()},
                headers=headers, room_grant=grant)

            if not str(result.get("run_id") or ""):
                raise PeerRunsHTTPError(
                    "peer did not return a run id",
                    retryable=True,
                    ambiguous=True,
                )
            return result

        try:
            result = admit()
        except PeerRunsHTTPError as first_error:
            if not first_error.ambiguous:
                raise
            try:
                result = admit()
            except PeerRunsHTTPError as replay_error:
                raise PeerRunsHTTPError(
                    str(replay_error),
                    retryable=(first_error.retryable or replay_error.retryable),
                    ambiguous=True,
                    not_admitted=False,
                    status_code=replay_error.status_code,
                    error_code=replay_error.error_code,
                ) from replay_error
        run_id = str(result.get("run_id") or "")
        self._save_receipt(checked, run_id=run_id, session_id=session_id)
        if followup:
            self._terminal_receipts.add((followup["task_id"], followup["execution_generation"]))
        return self._accepted(
            checked, run_id=run_id, session_id=session_id,
            replayed=bool(result.get("replayed", False)))

    def _save_receipt(self, checked: HostedMemberDispatch, *, run_id: str, session_id: str) -> None:
        receipt = {
            "run_id": run_id, "session_id": session_id,
            **{field: getattr(checked, field) for field in _RECEIPT_SCOPE_FIELDS},
            "task_id": checked.task_id, "execution_generation": checked.execution_generation}
        if self.receipt_store is not None:
            from gateway import hosted_rooms
            hosted_rooms.upsert_remote_run_receipt(
                self.receipt_store, placement=self.receipt_placement, record=receipt)
        self._runs[(checked.task_id, checked.execution_generation)] = receipt
        self._status_cache.pop(run_id, None)

    def _session_id(self, dispatch: HostedMemberDispatch, *, grant: str) -> str:
        existing = self._receipt(dispatch.task_id, dispatch.execution_generation)
        if existing:
            return str(existing["session_id"])
        prepared = self.prepare(
            room_id=dispatch.room_id, profile=dispatch.target_profile, source="bot_room",
            grant=grant, create=True)
        if prepared is None:
            raise PeerRunsHTTPError("peer room session is unavailable")
        return str(prepared.get("session_id") or prepared.get("id") or "")

    def _observation_receipt(
        self, *, room_id: str, profile: str, session_id: str,
        task_id: str | None = None, execution_generation: int | None = None,
    ) -> dict[str, Any] | None:
        key = self._observation_key
        if task_id is not None or execution_generation is not None:
            key = (str(task_id or ""), int(execution_generation or 0))
            if not key[0] or key[1] < 1:
                raise PeerRunsHTTPError("peer observation identity is invalid")
        record = None if key is None else self._receipt(*key)
        if record is None:
            return None
        scope = (record["room_id"], record["target_profile"], record["session_id"])
        if scope != (room_id, profile, session_id):
            raise PeerRunsHTTPError("peer observation receipt changed scope")
        return record

    def _next_poll_delay(self, cached: Mapping[str, Any] | None) -> float:
        previous = float(cached["delay"]) if cached is not None else self.poll_min_seconds / 2
        return min(self.poll_max_seconds, max(self.poll_min_seconds, previous * 2))

    def _poll_receipt(self, record: Mapping[str, Any], *, grant: str) -> dict[str, Any]:
        run_id, now = str(record["run_id"]), self.clock()
        cached = self._status_cache.get(run_id)
        if cached is not None:
            status = cached["status"]
            if status.get("status") in _TERMINAL_RUN_STATES:
                return status
            if now < float(cached["next_poll_at"]):
                error = cached.get("error")
                if isinstance(error, PeerRunsHTTPError):
                    raise error
                return status
        delay = self._next_poll_delay(cached)
        entry = {"delay": delay, "next_poll_at": now + delay,
                 "approvals": cached.get("approvals", {}) if cached is not None else {}}
        try:
            full = self._request(_run_path(record), room_grant=self._require_room_grant(grant),
                                 headers={"X-Hermes-Room-Followup-Status": "1"})
            if full.get("status") == "unknown" and str(full.get("run_id") or "") == run_id:
                full = self._resolve_unknown(record, full, grant)
            status = _run_status(full)
            if (
                str(status.get("run_id") or "") != run_id
                or status.get("status") not in _KNOWN_RUN_STATES):
                raise PeerRunsHTTPError("peer returned a mismatched run status")
        except PeerRunsHTTPError as exc:
            previous = cached["status"] if cached is not None else {}
            self._status_cache = {run_id: {"status": previous, "error": exc, **entry}}
            raise
        if approval := status.get("approval"):
            # Keep the identity shown to the user even if a later poll fails or replaces it.
            entry["approvals"].setdefault(approval["request_id"], {
                "request_id": approval["request_id"],
                **{key: status[key] for key in ("execution_generation",) if key in status}})
        self._status_cache = {run_id: {"status": status, **entry}}
        # Keep a receipt for the second poll even when the room moves on to another
        # member. A bound durable store can always load it again after memory eviction.
        if status.get("status") in _TERMINAL_RUN_STATES and (
                self.receipt_store is not None or "room_followup" not in status):
            self._terminal_receipts.add(
                (str(record["task_id"]), int(record["execution_generation"])))
        return status

    def _resolve_unknown(self, record: Mapping[str, Any], full: Mapping[str, Any], grant: str) -> dict[str, Any]:
        """A member gateway that restarted mid-turn reports the run ``unknown`` and holds its later
        turns behind it. The room cannot resume that lost execution: acknowledge exactly the polled
        admission (``stop`` grant; an exact retry replays the receipt) and settle it interrupted."""
        self._request(_run_path(record, "resolve-unknown"), method="POST", room_grant=grant, body={
            "admission_id": full.get("admission_id"), "execution_generation": full.get("execution_generation")})
        return {"run_id": full["run_id"], "status": "interrupted", "error": "member gateway restarted"}

    def history(
        self, *, room_id: str, profile: str, session_id: str, grant: str,
        task_id: str | None = None, execution_generation: int | None = None,
    ) -> Sequence[Mapping[str, Any]]:
        receipt = self._observation_receipt(
            room_id=room_id, profile=profile, session_id=session_id,
            task_id=task_id, execution_generation=execution_generation)
        if receipt is None:
            return []
        status = self._poll_receipt(receipt, grant=grant)
        state = str(status.get("status") or "")
        if state not in {"completed", "failed", "interrupted"}:
            return []
        return [{
            "role": "assistant", "task_id": receipt["task_id"],
            "execution_generation": receipt["execution_generation"],
            "status": "settled" if state == "completed" else "failed",
            "message_id": f"peer-run:{status.get('run_id')}",
            **({"room_followup": status["room_followup"]} if "room_followup" in status else {}),
            "content": status.get("output") or status.get("error") or ""}]

    def status(
        self, *, room_id: str, profile: str, session_id: str, grant: str,
        task_id: str | None = None, execution_generation: int | None = None,
    ) -> Mapping[str, Any]:
        receipt = self._observation_receipt(
            room_id=room_id, profile=profile, session_id=session_id,
            task_id=task_id, execution_generation=execution_generation)
        if receipt is None:
            return {"active": False, "task_id": None}
        status = self._poll_receipt(receipt, grant=grant)
        return {
            "active": status.get("status") in _ACTIVE_RUN_STATES, "task_id": receipt["task_id"],
            "execution_generation": receipt["execution_generation"],
            "run_execution_generation": status.get("execution_generation"),
            "status": status.get("status"), "run_id": status.get("run_id"),
            "approval": status.get("approval"),
            **{key: status[key] for key in ("tool", "progress_at", "room_followup") if key in status}}

    def _room_attempt_receipt(self, task_id, execution_generation):
        if type(execution_generation) is not int or execution_generation < 1 or not self._room_scope:
            return None
        record = self._receipt(task_id, execution_generation)
        if not record or any(record.get(k) != v for k,v in self._room_scope.items()):
            return None
        return record

    def room_observe(
        self, *, task_id: str, execution_generation: int, thread_id: str, turn_id: str, grant: str,
    ) -> dict[str, Any] | None:
        record = self._room_attempt_receipt(task_id, execution_generation)
        if record is None:
            return None
        response = self._request(
            _run_path(record), room_grant=self._require_room_grant(grant),
            headers={**_attempt_headers(task_id, execution_generation, thread_id, turn_id),
                     "X-Hermes-Room-Followup-Status": "exact"})
        if response.get("run_id") != record["run_id"]:
            return None
        from gateway.room_delegations import checked_children
        cohort = followup_receipt(response.get("room_followup"))
        return {
            "children": checked_children(response.get("children")),
            **({"room_followup": cohort} if cohort is not None else {}),
        }

    def approve_receipt(
        self, *, task_id: str, execution_generation: int, request_id: str, choice: str, grant: str
    ) -> Mapping[str, Any] | None:
        """Resolve approval for the exact durable remote run."""
        record = self._receipt(task_id, execution_generation)
        if record is None:
            return None
        request_id = str(request_id or "").strip()
        if not request_id:
            raise PeerRunsHTTPError("an exact approval request_id is required")
        self._require_room_grant(grant)
        cached = self._status_cache.get(str(record["run_id"]), {})
        identity = cached.get("approvals", {}).get(request_id)
        if identity is None:
            status = self._poll_receipt(record, grant=grant)
            if "execution_generation" in status:
                if (status.get("approval") or {}).get("request_id") != request_id:
                    raise PeerRunsHTTPError("room approval is no longer pending")
                identity = {"request_id": request_id, "execution_generation": status["execution_generation"]}
            else:
                identity = {"request_id": request_id}
        try:
            return self._post_run_action(record, "approval", body={"choice": choice, **identity}, grant=grant)
        except PeerRunsHTTPError as exc:
            if exc.error_code in {"stale_generation", "approval_not_pending", "approval_not_active"}:
                raise PeerRunsHTTPError(
                    "room approval is no longer pending", status_code=exc.status_code,
                    error_code=exc.error_code) from exc
            raise

    def _post_run_action(
        self, record: Mapping[str, Any], action: str, *, body: dict[str, Any], grant: str
    ) -> dict[str, Any]:
        result = self._request(
            _run_path(record, action), method="POST", body=body, room_grant=grant)
        self._status_cache.pop(str(record["run_id"]), None)
        return result

    def stop(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any] | None:
        checked = HostedMemberDispatch.from_mapping(dispatch)
        self.bind_room_scope(**{f: getattr(checked, f) for f in _RECEIPT_SCOPE_FIELDS})
        return self.stop_receipt(
            task_id=checked.task_id, execution_generation=checked.execution_generation, grant=grant)

    def forget_receipt(self, *, task_id: str, execution_generation: int, run_id: str) -> bool:
        """Drop this attempt's receipt while it still names *run_id*, which its member gateway
        answered it does not hold (an admission refused after Discard found its reservation)."""
        key = (str(task_id), int(execution_generation))
        if str((self._runs.get(key) or {}).get("run_id") or "") == run_id:
            self._runs.pop(key, None)
        self._status_cache.pop(run_id, None)
        self._terminal_receipts.discard(key)
        if self.receipt_store is None or self._room_scope is None:
            return True
        from gateway import hosted_rooms
        return hosted_rooms.drop_remote_run_receipt(self.receipt_store, placement=self.receipt_placement, record={
            **self._room_scope, "task_id": key[0], "execution_generation": key[1]}, run_id=run_id)

    def refresh_receipt(self, *, dispatch: Mapping[str, Any], grant: str) -> None:
        """Explicit Retry checks its saved run still exists before trusting it to recover the turn."""
        # Binds the group chat's scope first: a client new since a restart has none yet.
        checked = self._checked_dispatch(dispatch, grant)
        record = self._receipt(checked.task_id, checked.execution_generation)
        if record is None:
            return
        try:
            self._request(_run_path(record), room_grant=self._require_room_grant(grant))
        except PeerRunsHTTPError as exc:
            if exc.status_code != 404 or exc.error_code != "run_not_found":
                raise
            self.forget_receipt(task_id=checked.task_id, execution_generation=checked.execution_generation,
                                run_id=str(record["run_id"]))

    def stop_receipt(
        self, *, task_id: str, execution_generation: int, grant: str) -> Mapping[str, Any] | None:
        """Stop the exact durable remote run after a home restart."""
        record = self._receipt(task_id, execution_generation)
        if record is None:
            return None
        try:
            result = self._post_run_action(
                record, "stop", body={}, grant=self._require_room_grant(grant))
        except PeerRunsHTTPError as exc:
            if exc.error_code != "unknown_execution":
                raise
            # Stop needs fresh confirmation, even while observation is backing off.
            self._status_cache.pop(str(record["run_id"]), None)
            return self._poll_receipt(record, grant=grant)
        if result.get("status") in _TERMINAL_RUN_STATES:
            self._terminal_receipts.add((str(task_id), int(execution_generation)))
        return result

    def issue_invitation(
        self, *, room_id: str, home_install_id: str, authority_gateway_id: str,
        authority_epoch: int, member_id: str, grant_id: str, ttl_seconds: float = 3600,
        status_ttl_seconds: float | None = None) -> Mapping[str, Any]:
        """Ask the target gateway to mint a scoped room-member grant."""
        if not self.api_key:
            raise PeerRunsHTTPError("issuing an invitation requires the target gateway API key")
        return self._request(
            "/v1/room-members/invitations", method="POST",
            body={
                "room_id": room_id, "home_install_id": home_install_id,
                "authority_gateway_id": authority_gateway_id, "authority_epoch": authority_epoch,
                "member_id": member_id, "grant_id": grant_id, "ttl_seconds": ttl_seconds,
                **({} if status_ttl_seconds is None else {
                    "status_ttl_seconds": status_ttl_seconds})})

    def refresh_grant(
        self, *, grant: str, ttl_seconds: float = 24 * 60 * 60,
        capability_digest: str | None = None, execution_policy_digest: str | None = None,
    ) -> Mapping[str, Any]:
        """Renew dispatch access only while its frozen authority is unchanged."""
        refreshed = self._scoped_post(
            "/v1/room-members/grants/refresh", grant, body={"ttl_seconds": ttl_seconds})
        replacement = str(refreshed.get("grant") or "")
        if not replacement:
            raise PeerRunsHTTPError("peer returned no refreshed room grant")
        # Persist only after the target proves the replacement authorizes the scoped endpoint.
        probe = self.probe(grant=replacement)
        error = digest_reauthorization_error(
            GatewayRoomCatalog.from_mapping(probe.get("catalog")),
            capability_digest=capability_digest, execution_policy_digest=execution_policy_digest)
        if error is not None:
            raise error
        return {**refreshed, "catalog": probe.get("catalog")}

    def revoke_grant(self, *, grant: str) -> Mapping[str, Any]:
        """Revoke this grant's exact room/home/target/profile scope."""
        return self._scoped_post("/v1/room-members/grants/revoke", grant, body={})

    def probe(self, *, grant: str) -> Mapping[str, Any]:
        """Verify gateway reachability and the live scoped capability catalog."""
        return self._request(
            "/v1/room-members/capabilities", room_grant=self._require_room_grant(grant))

    def _scoped_post(self, path: str, grant: str, *, body: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            path, method="POST", body=body, room_grant=self._require_room_grant(grant))

    @staticmethod
    def _require_room_grant(grant: str) -> str:
        """Prevent scoped operations from falling back to broad Bearer auth."""
        value = str(grant or "")
        if not value or value in {"compat", "compatibility-only"}:
            raise PeerRunsHTTPError("a scoped room grant is required")
        return value

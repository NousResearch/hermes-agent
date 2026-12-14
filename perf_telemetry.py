"""Per-request perf telemetry (ADR-293): knob-gated round-trip records on a dedicated log file.

Evan asked for round-trip logging of every API operation and websocket message so server-side
hotspots can be found after the fact ("a fuckton of small requests can tip the scales" — the
per-caller frequency attribution is why raw records exist and why ``conn`` is required). The
contract lives in elight/llmbox ``docs/adr/ADR-293-perf-telemetry-two-artefacts-knob-gated-log-always-on-metrics.md``;
this module implements the raw-log half (Decisions 1-6). The always-on metrics half (Decision 7)
hangs off the same completion points: every record funnels through :func:`emit`, which bumps the
``perf_metrics`` registry BEFORE the ENABLED check — the knob never gates an increment, only the
log line. Do not widen the call sites.

Gate (Decision 1, final ruling 2026-12-09): the env knob ``HERMES_PERF_TELEMETRY`` (truthy) is the
SOLE trigger for the RAW LOG, parsed at import like ``HERMES_RPC_SLOW_MS``. ``logging.level`` plays
no role in either direction. Decision 7 (landed 2026-12-10) rules the measurement cost itself
always-on: :func:`now` always reads the monotonic clock and the ``finish_*`` helpers always build
the record, so gate-off the remaining cost is the ``ENABLED`` check that drops the record line plus
the always-on bucket increments (cost ceiling: the rpc_metrics baseline — escalate above it, never
silently re-gate).

Emission (Decision 3): single logfmt lines on the dedicated ``hermes.telemetry`` logger, routed
through the existing hermes_logging queue listener into its OWN capped rotating file
``perf-telemetry.log`` — never stdout (it is the stdio-TUI JSON-RPC channel), never sharing
agent.log's rotation budget. Every line starts with ``ts=<RFC3339Nano UTC>Z``; the house
``%(asctime)s`` prefix is not that field, so the handler gets its own formatter, and the line
passes through the house ``agent.redact`` redaction so secrets are covered on every field value.

Granularity (Decision 2): one record per request/response pair; a stream contributes ONE aggregate
at close (``ttfb_ms``/``ms``/``frames``), never a record per frame.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import threading
import time
import uuid
from typing import Any

import perf_metrics
from utils.env import env_var_enabled

# Parsed at import (same convention as rpc_metrics' _SLOW_MS); tests monkeypatch this attribute.
ENABLED = env_var_enabled("HERMES_PERF_TELEMETRY")

TELEMETRY_LOGGER_NAME = "hermes.telemetry"
LOG_FILENAME = "perf-telemetry.log"
# Independent rotation budget (Decision 3): sized like gui.log, never shared with agent.log.
_MAX_BYTES = 10 * 1024 * 1024
_BACKUPS = 5

_LOGGER = logging.getLogger(TELEMETRY_LOGGER_NAME)
_INSTALL_LOCK = threading.Lock()
_installed = False
# Counts swallowed emit failures (never logged: see emit's last-resort except). Read by tests/diagnostics.
_EMIT_FAILED = 0

# ── long-poll declaration contract (card 8959) ───────────────────────────────
# A handler that parks on purpose (long-poll: answers once work arrives, e.g. the conduit
# plugin's /pc/next) declares it on the RESPONSE: ``X-Hermes-Perf-Kind: long-poll``. The
# dashboard middleware then records the exchange in the stream-aggregate family
# (finish_http's long_poll branch) instead of the request-duration histogram — a by-design
# wait is not a slow request. The header survives the plugin-host forward (which drops only
# Set-Cookie/content-length/transfer-encoding/connection), so hosted plugins opt in with a
# plain ``response.headers[...]`` assignment.
PERF_KIND_HEADER = "x-hermes-perf-kind"
PERF_KIND_LONG_POLL = "long-poll"

# ── op normalization (part of the contract) ─────────────────────────────────
# Query strings never ride (auth/session tokens live in them); high-cardinality path segments
# fold to "*" so route cardinality cannot eat the file's cap.
_QUERY_SPLIT = re.compile(r"[?#]")
_PROFILE_PREFIX_RE = re.compile(r"^/p/[^/]+(?=/|$)")
_MODEL_SLUG_RE = re.compile(r"^(/v1/models)/[^/]+")
# Numeric ids, hex/uuid-ish tokens (>=16 chars of hex/dash), minted session keys
# (``\d{8}_\d{6}_[0-9a-f]{6}``), opaque relay/turn hex ids, and base64url-opaque tokens
# (>=20 chars of ``[A-Za-z0-9_-]`` — the ``secrets.token_urlsafe`` alphabet, e.g. the 22-char
# OAuth session keys riding ``/oauth/{provider}/poll/{sid}`` and ``/oauth/sessions/{sid}``)
# all read as dynamic. The 20-char floor is above every literal route segment live on the
# dashboard as of 2026-12-11 (route-table census: longest is 19, ``gateway-connections``),
# so route names keep their spelling (card t_d3ed71a9).
_DYNAMIC_SEGMENT_RE = re.compile(
    r"^(?:\d+|[0-9a-fA-F][0-9a-fA-F-]{15,}|\d{8}_\d{6}_[0-9a-f]{6}|[A-Za-z0-9_-]{20,})$"
)


def normalize_op(path: str) -> str:
    """``path`` as an ``op`` value: no query string, dynamic segments folded to ``*``."""
    path = _QUERY_SPLIT.split(path, 1)[0] or "/"
    path = _PROFILE_PREFIX_RE.sub("/p/*", path)
    path = _MODEL_SLUG_RE.sub(r"\1/*", path)
    segments = path.split("/")
    folded = ["*" if seg and _DYNAMIC_SEGMENT_RE.match(seg) else seg for seg in segments]
    out = "/".join(folded)
    return out if out.startswith("/") else "/" + out


def ts_utc(created: float) -> str:
    """``time.time()`` value as the Decision 3 ``ts`` field (RFC3339Nano UTC, Z suffix)."""
    from datetime import UTC, datetime

    seconds = int(created)
    micro = round((created - seconds) * 1_000_000)
    if micro >= 1_000_000:  # a float round can spill into the next second; carry, don't emit 6 digits of 9s+1
        seconds, micro = seconds + 1, micro - 1_000_000
    stamp = datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{stamp}.{micro:06d}Z"


class TelemetryLogfmtFormatter(logging.Formatter):
    """Line: ``ts=<producer time> `` + the redacted logfmt message. No ``%(asctime)s`` prefix.

    Applies the house ``agent.redact`` secret redaction and control-char (record-forgery)
    scrubbing to every field value; the ADR calls out that the plain
    ``RedactingFormatter(_LOG_FORMAT)`` line does NOT satisfy the ts-keyed contract.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Control chars (record-forgery guard) on the message, then house redaction on the
        # composed line; the ts key matches no secret pattern and is kept verbatim.
        from agent.redact import _LOG_UNSAFE_CHARS  # lazy: circular at module load

        safe = _LOG_UNSAFE_CHARS.sub(" ", record.getMessage())
        return f"ts={ts_utc(record.created)} {_redact_line(safe)}"


def _redact_line(line: str) -> str:
    from agent.redact import redact_log_urls, redact_sensitive_text  # lazy: circular at module load

    return redact_log_urls(redact_sensitive_text(line))


def install(log_dir: Any = None) -> bool:
    """Attach the capped rotating file handler to ``hermes.telemetry`` (idempotent).

    Runs on the first emit, not at import: importing the module in a test or CLI must not create
    log files. Uses ``hermes_logging._add_rotating_handler`` so the record rides the existing
    queue listener (emitting threads never block on the rotation lock) and keeps its own rotation
    budget. Returns False when the log dir cannot be prepared — telemetry then stays silent
    rather than falling back to stdout, which on the stdio sidecar is the JSON-RPC channel.
    """
    global _installed
    if _installed:
        return True
    with _INSTALL_LOCK:
        if _installed:
            return True
        try:
            from pathlib import Path

            import hermes_logging

            if log_dir is not None:
                directory = Path(log_dir)
                directory.mkdir(parents=True, exist_ok=True)
            else:
                directory = hermes_logging.mkdir_under_hermes_home(
                    hermes_logging.get_hermes_home() / "logs")
            # One dedicated file per process (ADR-293), one rotation budget, and never
            # profile-routed: record-home routing would rewrite this handler into a router
            # once the multiplexer adopts a second home, moving every worker RPC's line (served
            # under its profile's HOME override) into a per-profile file while the metrics keep
            # counting per-process — the artefacts silently disagree (87% loss, t_564409b9).
            hermes_logging._add_rotating_handler(  # house seam (ADR-293 card): shared queue listener
                directory / LOG_FILENAME,
                level=logging.INFO,
                max_bytes=_MAX_BYTES,
                backup_count=_BACKUPS,
                formatter=TelemetryLogfmtFormatter(),
                log_filter=hermes_logging._ComponentFilter((TELEMETRY_LOGGER_NAME,)),
                profile_routable=False,
            )
            # Records must reach the queue without walking root's other handlers: on the stdio
            # sidecar a root StreamHandler (--verbose) would print telemetry into the JSON-RPC
            # channel. The shared QueueHandler (installed by _add_rotating_handler above) is
            # attached directly and propagation is cut.
            qh = next((h for h in logging.getLogger().handlers
                       if getattr(h, "_hermes_queue", False)), None)
            if qh is not None:
                _LOGGER.propagate = False
                _LOGGER.addHandler(qh)
            # Own effective level so the knob works regardless of the global level (Decision 1):
            # this changes the TELEMETRY logger only, never the root logger.
            _LOGGER.setLevel(logging.INFO)
        except Exception:  # health: allow BLE001 -- install is best-effort; a missing log dir must silence telemetry, never crash the server
            return False
        _installed = True
        return True


def now() -> float:
    """Monotonic stamp for a starting exchange.

    ALWAYS reads the clock (ADR-293 Decision 7): the always-on metrics half bumps from
    the same completion points, so it needs every exchange's duration whether or not the
    raw-log knob is on. The knob now gates only the writing of the log RECORD — Decision 1
    survives for the raw log (``emit`` still drops records when ``ENABLED`` is false); the
    ruled-in always-on cost is this monotonic read plus the bucket increments, the same
    order as the always-on ``rpc_metrics`` accounting. A ``None`` stamp stays the caller's
    explicit opt-out (the helpers no-op on it), not a gate state.
    """
    return time.monotonic()


# ── honest clock: one receive stamp, riding the dispatch context (card t_9d1433b7) ──
#
# The measured defect (wiki/analyses/hermes-perf-telemetry-honesty-2026-12-13.md): the timer
# started where the handler STARTED, so a frame that queued 55 s in the socket's serial lane
# reported ~48 ms. The stamp is taken once at the transport read loop (frame ARRIVAL) and
# bound here for the duration of one dispatch; seams that close records later — the pool
# worker writing its own reply (``finish_pool``), the turn cursor built inside the handler
# (``TurnSegments``) — report from it without threading a parameter through every RPC
# plumbing. The carrier is the context copy ``asyncio.to_thread`` and the RPC pool already
# perform (the ``serving_local_desktop`` pattern proved this ride in production).

_RECEIVE_T0: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "hermes_perf_receive_t0", default=None)


def bind_receive(t0: float | None) -> contextvars.Token[float | None] | None:
    """Bind *t0* (a :func:`now` stamp taken at frame receive) for this dispatch context.
    ``None`` binds nothing and returns ``None``, so callers holding an opted-out stamp
    stay no-ops."""
    return None if t0 is None else _RECEIVE_T0.set(t0)


def reset_receive(token: contextvars.Token[float | None] | None) -> None:
    """Undo :func:`bind_receive`; safe to call with the ``None`` token it may return."""
    if token is not None:
        _RECEIVE_T0.reset(token)


def receive_t0() -> float | None:
    """The frame-receive stamp bound for this context, or ``None`` (unbound callers fall
    back to their own construction/submit time)."""
    return _RECEIVE_T0.get()


# ── request id: one short rid follows a request end to end (card t_9b6e840a) ──
#
# Evan's ask (2026-12-13): "A uuid request-id that follows the a request end to end
# that will let us time individual calls by marrying up the request-ids… places like
# method entry and method exit." The server mints rid = uuid4 hex, FIRST 8 CHARS, at
# dispatch entry and writes ONE ``kind=enter`` journal line there (the method-entry
# record; the EXISTING completion record is the method-exit record — its kind is
# unchanged, relabelling would break the metrics kind routing). The rid rides the
# same carrier the receive stamp proved (``asyncio.to_thread`` and the RPC pool's
# ``copy_context()``), so a pool worker closing ``finish_pool`` minutes later names
# the same request. :func:`emit` reads the ContextVar — EVERY record the bound
# context closes carries ``rid=`` with no plumbing through any helper.
#
# The two hard rules, both pinned by tests: rid NEVER reaches a Prometheus label
# (2.7M new values/day is head death — it rides emit's raw line only, and observe()
# never sees it; Loki keeps it as LINE CONTENT, logfmt-filtered, per ADR-293
# Decision 8), and nothing is sampled (Evan's ruling on the storm-ops accept:
# "Record all of them" — prompt.receipt's ~23/s gets its pair too). 8 hex chars is
# the card's accepted trade: greppable, ~850 duplicate VALUES expected per full
# 24 h at 2.7M/day, rare inside the narrow windows real queries carry.

_RID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "hermes_perf_rid", default=None)


def current_rid() -> str | None:
    """The rid bound for this context, or ``None`` (unbound threads, CLI, harnesses)."""
    return _RID.get()


def bind_rid(rid: str | None) -> contextvars.Token[str | None] | None:
    """Bind an ALREADY-minted *rid* for this context (late-closing wrapper sites that
    saved the id, e.g. the api_server stream aggregate). ``None`` binds nothing."""
    return None if rid is None else _RID.set(rid)


def reset_rid(token: contextvars.Token[str | None] | None) -> None:
    """Undo :func:`bind_rid`/:func:`begin_request`; safe with the ``None`` token they return."""
    if token is not None:
        _RID.reset(token)


# Semantic alias: the pairing call site reads begin/end, not bind/reset.
end_request = reset_rid


def begin_request(*, proto: str, surface: str, op: str, conn: str,
                  session_id: str | None = None) -> contextvars.Token[str | None] | None:
    """Mint the request id, bind it for this dispatch context, and write the method-entry
    record. Returns the token for :func:`end_request` at the seam's finally.

    Knob-gated (Decision 1): with ``HERMES_PERF_TELEMETRY`` off this is one bool check
    and a ``None`` — the rid is a raw-log artefact; the always-on metrics half has no
    use for it (and must never get one). The entry record carries no ``ms``/``status``:
    at method entry nothing has happened yet; timing comes from marrying the pair.
    """
    if not ENABLED:
        return None
    token = _RID.set(uuid.uuid4().hex[:8])
    emit(proto=proto, surface=surface, op=op, conn=conn, kind="enter",
         session_id=session_id)
    return token


def note_request_enter(req: Any, transport: Any = None, *, proto: str | None = None,
                       conn: str | None = None) -> contextvars.Token[str | None] | None:
    """JSON-RPC sugar over :func:`begin_request`: derives the same op/conn/session fields
    the matching ``finish_ws``/``finish_stdio`` completion helper will, so the entry and
    exit lines of one exchange name it identically. ws lanes pass the *transport*;
    stdio relies on the defaults (it names proto/conn the same way ``finish_stdio`` does).
    """
    return begin_request(
        proto=proto if proto is not None else (_proto_of(transport) if transport is not None else "stdio"),
        surface="tui_gateway.rpc",
        op=_method_of(req),
        conn=conn if conn is not None else (_conn_of(transport) if transport is not None
                                            else f"pid{os.getpid()}"),
        session_id=_session_id_of(_params_of(req), None))


def emit(*, proto: str, surface: str, op: str, conn: str, kind: str = "request",
         ms: float | None = None, status: Any = None, **extra: Any) -> None:
    """Record one completed exchange: ALWAYS bumps the metrics registry (Decision 7),
    then writes the raw log record when the knob is on. Never raises: telemetry must
    not break the reply it measures."""
    # ADR-293 Decision 7: the always-on half joins HERE, above the ENABLED check —
    # the knob gates the log RECORD only. observe() swallows its own errors.
    perf_metrics.observe(kind=kind, proto=proto, surface=surface, op=op, ms=ms,
                         status=status, ttfb_ms=extra.get("ttfb_ms"),
                         frames=extra.get("frames"))
    if not ENABLED:
        return
    try:
        if not _installed and not install():
            return
        parts = [f"proto={proto}", f"surface={surface}", f"op={_value(op)}"]
        rid = _RID.get()
        if rid:
            parts.append(f"rid={rid}")  # minted at dispatch entry; raw line only, never a label
        if ms is not None:
            parts.append(f"ms={ms:.2f}")
        parts.append(f"conn={_value(conn)}")
        profile = _profile_of_context()
        if profile:
            parts.append(f"profile={_value(profile)}")
        parts.append(f"kind={kind}")
        if status is not None:
            parts.append(f"status={_value(status)}")
        for key, val in extra.items():
            if val is not None:
                parts.append(f"{key}={_value(val)}")
        _LOGGER.info(" ".join(parts))
    except Exception:  # health: allow BLE001 -- last-resort boundary (rpc_metrics doctrine): accounting must never fail the reply it measures
        global _EMIT_FAILED
        _EMIT_FAILED += 1  # counted, not logged: a failing emit must not spawn a log-write loop


# A value must be quoted when it can resplit the line. The unsafe class IS the
# formatter's scrub class — the SAME imported object, not a copy: scrubbing runs
# AFTER quoting, and these two whitespace classes drifting apart is exactly the
# defect (card t_fade5292: a value whose only whitespace was one control char was
# emitted unquoted, the scrub turned it into a real space, and a bare token rode
# the line). Space/tab split bare tokens (tab also lives inside the scrub class;
# named per the card), '=' confuses key/value scanners, '"' must reach the line
# only as our own delimiter — an unquoted client quote could swallow later fields.
_FORCE_QUOTE_RE = re.compile(r"[ \t=\"]")


def _value(val: Any) -> str:
    """logfmt value: quoted on anything the line can resplit on, never empty."""
    text = str(val)
    if not text:
        return '"empty"'
    from agent.redact import _LOG_UNSAFE_CHARS  # lazy: circular at module load
    if _LOG_UNSAFE_CHARS.search(text) or _FORCE_QUOTE_RE.search(text):
        return '"' + text.replace('"', "'") + '"'
    return text


def _profile_of_context() -> str | None:
    """Profile id when this exchange is served under another profile's HOME override, else None.

    The raw line no longer routes to a per-profile file (t_564409b9: routing split the stream
    that Prometheus counts whole), so the owning profile rides on the line — per-profile
    forensics stay a grep. Absent on process-home records; a HOME that names no profile
    yields no field. Runs on the emitting thread, where the contextvar is live (the listener
    thread that formats would see it gone). Decorative: never drops a record.
    """
    try:
        from hermes_constants import get_hermes_home_override, profile_name_for_home

        override = get_hermes_home_override()
        return profile_name_for_home(override) if override else None
    except Exception:  # health: allow BLE001 -- attribution field, never at the record's expense
        return None


# ── transport identity (proto + conn tags) ──────────────────────────────────


def _proto_of(transport: Any) -> str:
    return getattr(transport, "perf_proto", None) or "stdio"


def _conn_of(transport: Any) -> str:
    conn = getattr(transport, "perf_conn", None)
    if conn is None:
        conn = getattr(transport, "_peer", None) or f"pid{os.getpid()}"
    return str(conn)


def _peers_of(transport: Any) -> int | None:
    """FanoutTransport peer count (mirror trap: one response, N peers — record once, note N)."""
    peers = getattr(transport, "_peers", None)
    if peers is None or getattr(transport, "perf_proto", None) != "fanout":
        return None
    return len(peers)


def _rpc_status(resp: Any) -> str:
    return "error" if isinstance(resp, dict) and "error" in resp else "ok"


def _err_code_of(resp: Any) -> int | None:
    """The JSON-RPC contract code carried by an error response (None: no envelope code).

    The code is the error-CLASS identity (session.resume answers 4007/4009/5035/4130/4132/
    -32603 ...), and card t_af61cac4 proved an error burst is unattributable without it.
    Strict int, bool excluded (Python ints include bool; bool is never a code): a string
    code or a flat-string error leaves the record class-unnamed rather than inventing one.
    Raw-log field only — the metrics label set stays the ADR-293 five.
    """
    if isinstance(resp, dict) and isinstance(resp.get("error"), dict):
        code = resp["error"].get("code")
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


def _method_of(req: Any) -> str:
    if isinstance(req, dict):
        method = req.get("method")
        if isinstance(method, str) and method:
            return method[:200]
        return "<invalid-request>"
    return "<invalid-request>"


# ── session attribution (card t_e145383a, requested on t_96e93eed) ──────────
# Which CHAT an exchange belongs to: the resume retry question (same chat retried, or a
# convoy of different chats?) is unanswerable from conn= alone and the gateway journal
# logs zero resume lines. Raw-log field only — session ids are high-cardinality and stay
# OUT of the metrics label set (ADR-293 Decision 8), same rule that keeps err_code raw-only.
_SESSION_ID_MAX = 128  # same discipline as op[:200]: one hostile value cannot eat the line


def _clean_session_id(val: Any) -> str | None:
    """Usable session id: non-empty str, capped. Non-str values are refused, not coerced
    (the err_code doctrine): a malformed envelope leaves the field off rather than inventing."""
    if not isinstance(val, str):
        return None
    val = val.strip()
    return val[:_SESSION_ID_MAX] or None


def _params_of(req: Any) -> Any:
    return req.get("params") if isinstance(req, dict) else None


def _session_id_of(params: Any, resp: Any) -> str | None:
    """The session this exchange names: prefer ``result.session_id``, fall back to the
    request params (``session_id``, then the minted ``session_key``). None = field omitted.

    The params fallback is the load-bearing half: an error envelope carries no result, so
    a refusal/retry burst is attributable ONLY through the request — that is exactly the
    shape (slow session.resume rows, 96 errors/3 h) the PE must classify.
    """
    if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
        sid = _clean_session_id(resp["result"].get("session_id"))
        if sid is not None:
            return sid
    if isinstance(params, dict):
        for key in ("session_id", "session_key"):
            sid = _clean_session_id(params.get(key))
            if sid is not None:
                return sid
    return None


# ── completion helpers (one per hook; all no-op on a None stamp) ────────────


def emit_error(*, proto: str, surface: str, op: str, conn: str, ms: float | None = None,
               status: Any = "error", err_code: int | None = None) -> None:
    """A malformed/pre-method failure (JSON-RPC parse error): kind=error, never kind=request.

    ``err_code`` names the class the same way the finish_* helpers do; None leaves it off.
    """
    emit(proto=proto, surface=surface, op=op, conn=conn, kind="error", ms=ms, status=status,
         err_code=err_code)


def finish_stdio(t0: float | None, req: Any, resp: Any) -> None:
    """Stdio JSON-RPC exchange closed (entry.py wrote the response, or it was a notification)."""
    if t0 is None:
        return
    if resp is None:
        if isinstance(req, dict) and req.get("id") is None:
            emit(proto="stdio", surface="tui_gateway.rpc", op=_method_of(req),
                 conn=f"pid{os.getpid()}", kind="event-count")
        return
    emit(proto="stdio", surface="tui_gateway.rpc", op=_method_of(req),
         conn=f"pid{os.getpid()}", ms=(time.monotonic() - t0) * 1000.0,
         status=_rpc_status(resp), err_code=_err_code_of(resp),
         session_id=_session_id_of(_params_of(req), resp))


def finish_ws(t0: float | None, req: Any, resp: Any, transport: Any) -> None:
    """WS JSON-RPC inline lane: the reply was written by ``handle_ws`` after ``dispatch`` returned.

    A ``None`` resp with an id means the pool lane owns this exchange — nothing is recorded here;
    :func:`finish_pool` fires when the worker writes the reply (which for a long handler is
    minutes later: closing at dispatch return would report ~0 ms for exactly the slowest methods).
    """
    if t0 is None:
        return
    if resp is None:
        if isinstance(req, dict) and req.get("id") is None:
            emit(proto=_proto_of(transport), surface="tui_gateway.rpc", op=_method_of(req),
                 conn=_conn_of(transport), kind="event-count")
        return
    peers = _peers_of(transport)
    emit(proto=_proto_of(transport), surface="tui_gateway.rpc", op=_method_of(req),
         conn=_conn_of(transport), ms=(time.monotonic() - t0) * 1000.0,
         status=_rpc_status(resp), err_code=_err_code_of(resp), peers=peers,
         session_id=_session_id_of(_params_of(req), resp))


def finish_pool(t0_submit: float | None, method: str, transport: Any, resp: Any,
                params: Any = None) -> None:
    """Pool-lane RPC closed AT THE RESPONSE WRITE (rpc_dispatch ``run()``, after ``t.write``).

    ``t0_submit`` is the dispatch-time stamp, so ``ms`` covers queue + handler + write — the
    full round trip for exchanges whose reply arrives long after dispatch returned.

    Honest clock (card t_9d1433b7): when the dispatch context carries the frame-receive stamp
    (the ws read loop bound it), ``ms`` is measured from THERE instead — the reported time
    then also covers the socket's serial-lane wait before dispatch was reached, which
    ``t0_submit`` cannot see. ``t0_submit`` stays the fallback for unbound callers (stdio
    pool legs, contexts that never inherited the binding).

    ``params`` is the request's params dict (dispatch passes it from the normalized frame):
    the session-attribution fallback for error responses, which carry no result.
    """
    if t0_submit is None:
        return
    recv = _RECEIVE_T0.get()
    t0 = t0_submit if recv is None else recv
    peers = _peers_of(transport)
    emit(proto=_proto_of(transport), surface="tui_gateway.rpc", op=_method_of({"method": method}),
         conn=_conn_of(transport), ms=(time.monotonic() - t0) * 1000.0,
         status=_rpc_status(resp), err_code=_err_code_of(resp), peers=peers,
         session_id=_session_id_of(params, resp))


def finish_http(t0: float | None, *, surface: str, path: str, route: str | None,
                conn: str, status: Any, streaming: bool = False, long_poll: bool = False,
                proto: str = "http") -> None:
    """ASGI (dashboard/uvicorn) request closed. Streaming responses (SSE push lanes) are counted,
    never timed at header time — an SSE response returning fast says nothing about the stream.

    A ``long_poll`` response (declared via :data:`PERF_KIND_HEADER`) is a deliberate park that
    answers once work arrives: Decision-2 stream semantics apply — ONE timed aggregate at close
    (kind=stream, duration only; a long-poll delivers one body, so ttfb_ms/frames would read
    as noise), never a request-duration observation. Deliberate waits belong in the stream
    family, not the request histogram (card 8959: /pc/next's by-design 25 s park was 6% of
    gateway service-time). ``streaming`` wins: an SSE lane that also declares long-poll keeps
    the out-of-scope rule.
    """
    if t0 is None:
        return
    op = route if route else normalize_op(path)
    if streaming:
        emit(proto=proto, surface=surface, op=op, conn=conn, kind="event-count", status=status)
        return
    if long_poll:
        emit(proto=proto, surface=surface, op=op, conn=conn, kind="stream",
             ms=(time.monotonic() - t0) * 1000.0, status=status)
        return
    emit(proto=proto, surface=surface, op=op, conn=conn,
         ms=(time.monotonic() - t0) * 1000.0, status=status)


def finish_relay(t0: float | None, transport: Any, action: Any, status: str) -> None:
    """Relay outbound round trip settled (send stamp → future resolve / timeout / failure).

    Takes the raw ``action``/transport so field work (op extraction, conn tag) happens
    strictly inside this helper — after the ``t0 is None`` opt-out — keeping the hook site
    to one cheap call on the send path.
    """
    if t0 is None:
        return
    op = str(action.get("op") or "<no-op>") if isinstance(action, dict) else "<no-op>"
    conn = f"{getattr(transport, '_platform', '?')}:{getattr(transport, '_bot_id', '?')}"
    emit(proto="relay", surface="relay", op=op, conn=conn,
         ms=(time.monotonic() - t0) * 1000.0, status=status)


def finish_stream(t0: float | None, *, proto: str, surface: str, op: str, conn: str,
                  first_byte_s: float | None, frames: int, status: Any = "ok") -> None:
    """One aggregate record per stream (Decision 2): never per frame."""
    if t0 is None:
        return
    now_s = time.monotonic()
    emit(proto=proto, surface=surface, op=op, conn=conn, kind="stream",
         ms=(now_s - t0) * 1000.0, status=status,
         ttfb_ms=None if first_byte_s is None else first_byte_s * 1000.0,
         frames=frames)


def note_turn_stream_closed(segments: Any, sid: str, session: dict, *,
                            error_retained: bool = False) -> None:
    """Stream aggregate for one tui_gateway prompt turn, from its :class:`TurnSegments` cursor.

    Called where the turn's cursor is popped (prompt_turn finally). ``segments`` may already have
    been superseded by a newer turn's cursor — the caller only invokes this for the cursor it
    popped, so a stale cursor never reports.
    """
    # No ENABLED check here: the turn's stream aggregate is metrics fuel too (Decision 7),
    # and finish_stream drops the raw record itself when the knob is off.
    transport = session.get("transport")
    t0_s = getattr(segments, "t0_s", None)
    first_delta_s = getattr(segments, "first_delta_s", None)
    finish_stream(
        t0_s,
        proto=_proto_of(transport), surface="tui_gateway.turn", op="turn",
        conn=sid or _conn_of(transport),
        # TurnSegments stores absolute monotonic stamps; finish_stream takes elapsed-seconds.
        first_byte_s=None if (t0_s is None or first_delta_s is None)
        else max(0.0, first_delta_s - t0_s),
        frames=int(getattr(segments, "deltas", 0)),
        status="error" if error_retained else "ok",
    )

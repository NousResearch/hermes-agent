"""Outbound webhooks: ``hooks.outbound`` entries (url, events, secret_env|secret, matcher for
pre/post_tool_call, timeout clamped to [1, 60], name) -> notify-only callbacks on the plugin hook
manager, so every ``invoke_hook()`` site can POST lifecycle events (mirror of
``gateway/platforms/webhook.py``).  Fire-and-forget through a bounded queue + one daemon worker,
so a target can never block a tool call or influence agent flow.  HMAC-SHA256 signed
(``X-Hermes-Signature-256: sha256=<hex>`` over the raw body, plus the generic V2 pair
``X-Webhook-Timestamp`` / ``X-Webhook-Signature-V2`` that Hermes's own inbound webhook routes verify)
when a secret is configured;
``HERMES_SAFE_MODE=1`` skips registration; registration is idempotent.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import hmac
import json
import logging
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from agent.deadline import poll_until
from agent.image_routing import _sniff_mime_from_bytes
from agent.redact import redact_credential_shapes, redact_for_egress
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE, secret_source_values
from agent.redact_structured import distinct_keys
from agent.redact_vault_values import REDACTED_VAULT_VALUE, vault_scope, vault_values
from agent.redaction.as_read import as_read
from agent.shell_hooks.registry import _forget_home_registrations, _home_key
from agent.shell_hooks.spec import _TOOL_EVENTS as _TOOL_SCOPED_EVENTS, _ToolMatcherMixin
from agent.shell_hooks.wire import _payload_fields, _utc_now_iso
from hermes_constants import get_hermes_home_override, hermes_home_key
from hermes_scope import push_state

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 10
MAX_TIMEOUT_SECONDS = 60
MAX_DELIVERY_ATTEMPTS = 2
RETRY_BACKOFF_SECONDS = 1.0
QUEUE_MAX_SIZE = 256

_JSON_STRING_RE = re.compile(r'(?P<string>"(?:[^"\\]|\\.)*+")(?P<colon>\s*:\s*)?')
_OPAQUE_SAMPLE = "9f3kd0alsq7xhw2mzv81ab34cd56"  # matches no credential shape of its own

_MIN_MEDIA_CHARS = 64
_MIN_DISTINCT_CHARS = 8  # a shorter registered value (a PIN) also turns up in encoded media by chance
_BASE64_RUN_RE = re.compile(rf"[A-Za-z0-9+/]{{{_MIN_MEDIA_CHARS},}}+={{0,2}}")
_MEDIA_MAGIC = (b"RIFF", b"OggS", b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"fLaC", b"\x1aE\xdf\xa3", b"%PDF-")  # besides images
# One private-use character stands for one file, so no value that is masked can be a part of a mark.
_FIRST_MEDIA_MARK = 0x100000
_MEDIA_MARK_RE = re.compile("[\U00100000-\U0010fffd]")

# A ``\\"`` pair is the same assignment inside a double-quoted shell argument.
_QUOTED_ASSIGNMENT_RE = re.compile(
    r"""(?<![\w.-])(?P<name>[\w.-]++)=(?:(?P<quote>\\?")(?P<double>(?:(?!(?P=quote))(?:\\.|[^\\\n]))*+)(?P=quote)"""
    r"""|'(?P<single>[^'\n]*+)')""")

_Secrets = tuple[tuple[str, str], ...]  # (exact value, its mask)

# (home, event, url) triples already wired in this process. Home is part of the key so a
# multiplexed gateway's secondary profiles (own plugin managers) can register identical targets.
_registered: set[tuple[str, str, str]] = set()
_registered_lock = threading.Lock()

_delivery_queue: queue.Queue[Optional[dict[str, Any]]] = queue.Queue(maxsize=QUEUE_MAX_SIZE)
_worker_lock = threading.Lock()
_worker: Optional[threading.Thread] = None


@dataclass
class WebhookTarget(_ToolMatcherMixin):
    """Parsed and validated representation of one ``hooks.outbound`` entry."""
    _MATCHER_KIND = "outbound webhook"
    url: str
    events: list[str]
    name: str = ""
    secret: Optional[str] = None
    matcher: Optional[str] = None
    timeout: int = DEFAULT_TIMEOUT_SECONDS
    compiled_matcher: Optional[re.Pattern] = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return self.name or self.url


def register_from_config(cfg: Optional[dict[str, Any]]) -> list[WebhookTarget]:
    """Register every configured outbound webhook on the plugin manager.  Malformed ``hooks.outbound``
    means zero targets — never raises.  Returns the targets that ended up wired (deduplicated)."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return []
    if not isinstance(cfg, dict):
        return []
    from utils import env_var_enabled
    if env_var_enabled("HERMES_SAFE_MODE"):
        logger.info("HERMES_SAFE_MODE=1 — outbound webhook registration skipped")
        return []
    targets = iter_configured_targets(cfg)
    if not targets:
        return []
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    home_key = _home_key()
    registered: list[WebhookTarget] = []
    with _registered_lock:
        for target in targets:
            wired_any = False
            for event in target.events:
                key = (home_key, event, target.url)
                if key in _registered:
                    continue
                manager._hooks.setdefault(event, []).append(_make_callback(event, target))
                _registered.add(key)
                wired_any = True
                logger.info(
                    "outbound webhook registered: %s -> %s (matcher=%s, timeout=%ds)",
                    event, target.label, target.matcher, target.timeout,
                )
            if wired_any:
                registered.append(target)
    return registered


def iter_configured_targets(cfg: Optional[dict[str, Any]]) -> list[WebhookTarget]:
    """Parse ``hooks.outbound`` without registering anything (``hermes hooks list``)."""
    if not isinstance(cfg, dict):
        return []
    hooks_cfg = cfg.get("hooks")
    raw = hooks_cfg.get("outbound") if isinstance(hooks_cfg, dict) else None
    if raw is None:
        return []
    if not isinstance(raw, list):
        logger.warning("hooks.outbound must be a list of webhook targets; got %s", type(raw).__name__)
        return []
    return [t for t in (_parse_single_target(i, entry) for i, entry in enumerate(raw)) if t is not None]


def flush(timeout: float = 5.0) -> bool:
    """Block until all queued deliveries are done (or *timeout* elapses); True if drained."""
    def _drained() -> bool:
        with _delivery_queue.all_tasks_done:
            return _delivery_queue.unfinished_tasks == 0

    return poll_until(_drained, timeout, 0.02)


def re_register_config_hooks() -> None:
    """Re-register outbound webhooks after a plugin force-reload cleared ``_hooks``.  Only the
    current home's idempotence keys are cleared so a force-reload in one profile cannot
    invalidate another profile's still-live registration.

    Mirrors ``agent.shell_hooks.re_register_config_hooks``: config-owned outbound-webhook callbacks live in
    the same ``_hooks`` dict that ``PluginManager.discover_and_load(force=True)`` clears via ``unload()``,
    so without this the force-reloaded profile's outbound webhooks go silently inert (#92682 review).
    """
    from hermes_cli.config import load_config
    _forget_home_registrations(_registered, _registered_lock)
    register_from_config(load_config())


def reset_for_tests() -> None:
    """Clear the idempotence set and drain the queue.  Test-only helper."""
    with _registered_lock:
        _registered.clear()
    try:
        while True:
            _delivery_queue.get_nowait()
            _delivery_queue.task_done()
    except queue.Empty:
        pass


def _parse_single_target(index: int, raw: Any) -> Optional[WebhookTarget]:
    from hermes_cli.plugins import VALID_HOOKS

    def warn(msg: str, *args: Any) -> None:
        logger.warning("hooks.outbound[%d]" + msg, index, *args)

    if not isinstance(raw, dict):
        warn(" must be a mapping with 'url' and 'events' keys; got %s", type(raw).__name__)
        return None
    url = raw.get("url")
    if not isinstance(url, str) or not url.strip():
        warn(" is missing a non-empty 'url'")
        return None
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        warn(".url must be http(s); got %r — skipped", url)
        return None
    if url.lower().startswith("http://"):
        warn(".url uses plain http:// — payloads (including tool inputs) travel unencrypted. Prefer https.")
    events_raw = raw.get("events")
    valid_list = ", ".join(sorted(VALID_HOOKS))
    if not isinstance(events_raw, list) or not events_raw:
        warn(" needs a non-empty 'events' list (valid: %s)", valid_list)
        return None
    events: list[str] = [ev for ev in events_raw if ev in VALID_HOOKS]
    for ev in events_raw:
        if ev not in VALID_HOOKS:
            warn(": unknown event %r ignored (valid: %s)", ev, valid_list)
    if not events:
        warn(" has no valid events — skipped")
        return None
    matcher = raw.get("matcher")
    if matcher is not None and not isinstance(matcher, str):
        warn(".matcher must be a string regex; ignoring")
        matcher = None
    if matcher is not None and not any(e in _TOOL_SCOPED_EVENTS for e in events):
        warn(".matcher=%r will be ignored — matcher is only honored for pre_tool_call / post_tool_call.", matcher)
        matcher = None
    timeout_raw = raw.get("timeout", DEFAULT_TIMEOUT_SECONDS)
    try:
        timeout = int(timeout_raw)
    except (TypeError, ValueError):
        warn(".timeout must be an int (got %r); using default %ds", timeout_raw, DEFAULT_TIMEOUT_SECONDS)
        timeout = DEFAULT_TIMEOUT_SECONDS
    name = raw.get("name")
    # ``secret_env`` (env var name, preferred) wins over inline ``secret``. Read through the profile
    # secret scope: the gateway registers each multiplexed profile's targets inside that profile's
    # scope, and a raw environ read would sign a secondary's deliveries with the DEFAULT profile's
    # secret (or leave them unsigned when the var lives only in the secondary's .env).
    secret_env = raw.get("secret_env")
    if isinstance(secret_env, str) and secret_env.strip():
        from agent.secret_scope import get_secret
        secret = get_secret(secret_env.strip(), "") or None
        if secret is None:
            warn(".secret_env=%r is not set in the environment — deliveries will be UNSIGNED", secret_env.strip())
    else:
        secret = raw.get("secret")
        secret = secret if isinstance(secret, str) and secret else None
    return WebhookTarget(
        url=url, events=events, name=name.strip() if isinstance(name, str) else "", secret=secret,
        matcher=matcher, timeout=max(1, min(timeout, MAX_TIMEOUT_SECONDS)),
    )


def _make_callback(event: str, target: WebhookTarget):
    """Build the notify-only closure ``invoke_hook()`` calls per firing."""

    def _callback(**kwargs: Any) -> None:
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return
        if event in _TOOL_SCOPED_EVENTS and not target.matches_tool(kwargs.get("tool_name")):
            return
        delivery_id = uuid.uuid4().hex
        try:
            body = _serialize_payload(event, kwargs, delivery_id)
            secrets = _registered_secrets()
        except Exception:  # a bad payload must not hurt the loop
            logger.warning("outbound webhook payload serialization failed (event=%s target=%s)", event, target.label, exc_info=True)
            return
        # The exact secret values to mask are registered per profile, and the worker serves them all.
        build = partial(_build_delivery, event, target, body, delivery_id, get_hermes_home_override(), secrets)
        _enqueue({"event": event, "label": target.label, "build": build})

    _callback.__name__ = f"outbound_webhook[{event}:{target.label}]"
    _callback.__qualname__ = _callback.__name__
    return _callback


def _serialize_payload(event: str, kwargs: dict[str, Any], delivery_id: str) -> bytes:
    """Render the POST body: shell-hooks stdin shape plus delivery metadata.  ``delivery_id``
    (also the ``X-Hermes-Delivery`` header) and ``timestamp`` live inside the HMAC-signed
    body, so they double as replay protection."""
    # Profile resolved at fire time so a multiplexed gateway's receivers can tell which profile emitted.
    # See #92674.
    from hermes_cli.profiles import get_active_profile_name
    payload = {
        "hook_event_name": event, "profile": get_active_profile_name(), **_payload_fields(kwargs),
        "delivery_id": delivery_id, "timestamp": _utc_now_iso(),
    }
    return json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")


def _registered_secrets() -> _Secrets:
    """Every exact value registered for the calling profile now. A queued delivery keeps them: a reload or a
    newer vault entry can unregister one before the worker masks the event that holds it. Longest first
    across both registries: masking a value inside a longer one would leave the rest of the longer one."""
    pairs = [*((value, REDACTED_VAULT_VALUE) for value in vault_values(vault_scope())),
             *((value, REDACTED_SECRET_SOURCE_VALUE) for value in secret_source_values(hermes_home_key()))]
    return tuple(sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))


def _redact_body(body: bytes, secrets: _Secrets) -> bytes:
    """*body* with credentials masked in the tool input and the event extras.  Leaf strings are
    rewritten, never the JSON text: a mask there can swallow a closing quote.  The other top-level
    fields are Hermes' own ids and names, which receivers match on."""
    payload = json.loads(body)
    mask = _Masker(secrets).value
    payload.update({name: mask(payload[name]) for name in ("tool_input", "extra") if name in payload})
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class _Masker:
    """Masks the strings of one delivery.  It remembers every answer: a conversation repeats the same field
    names and strings thousands of times, and at exit the worker has five seconds for all that is queued."""

    def __init__(self, secrets: _Secrets) -> None:
        # A registered value that is itself a JSON document also counts without the space around it.
        self._documents = {_unix_lines(value.strip()): mask for value, mask in secrets if _is_json_document(value)}
        first: dict[str, str] = {}
        for value, mask in (*secrets, *self._documents.items()):
            first.setdefault(value, mask)
        exact = sorted(first.items(), key=lambda pair: len(pair[0]), reverse=True)
        self._exact = tuple(pair for pair in exact if len(pair[0]) >= _MIN_DISTINCT_CHARS)
        self._short = tuple(pair for pair in exact if len(pair[0]) < _MIN_DISTINCT_CHARS)
        self._tokens = _JSON_STRING_RE
        if self._documents:
            documents = "|".join(map(_any_line_ends, self._documents))
            self._tokens = re.compile(f"(?P<document>{documents})(?!\\s*:)|{_JSON_STRING_RE.pattern}")
        self._scrubbed: dict[str, str] = {}
        self._texts: dict[tuple[str, str], str] = {}
        self._secret_names: dict[str, bool] = {"": False}

    def value(self, value: Any, key: str = "") -> Any:
        if isinstance(value, str):
            return self._text(value, key)
        if isinstance(value, dict):
            names = distinct_keys(value, [self._scrub(name) for name in value])
            return {name: self.value(item, original)
                    for name, (original, item) in zip(names, value.items(), strict=True)}
        if isinstance(value, list):
            return [self.value(item, key) for item in value]
        return value

    def _scrub(self, text: str) -> str:
        if (known := self._scrubbed.get(text)) is None:
            known = self._scrubbed[text] = _scrub(text, self._exact, self._short)
        return known

    def _text(self, text: str, key: str) -> str:
        if (secret_name := self._secret_names.get(key)) is None:
            secret_name = self._secret_names[key] = _names_a_secret(key)
        key = key if secret_name else ""
        if (known := self._texts.get((text, key))) is None:
            known = self._texts[text, key] = self._mask_text(text, key)
        return known

    def _mask_text(self, text: str, key: str) -> str:
        """*key* is empty unless it names a secret."""
        if _is_json_document(text):  # most tool results are one in a string: keep it parseable
            return self._json_strings(text, key)
        if key:
            # An opaque value, or the opaque rest of a partly recognised one, only shows next to its field name.
            # Not every name rule reads past an escaped quote, so the value is asked about without its quotes.
            field_text = json.dumps({key: text.replace('"', "'")}, ensure_ascii=False)
            if _scrub(field_text, self._exact, self._short) != field_text:
                return "***"
        return self._scrub(text)

    def _json_strings(self, document: str, key: str) -> str:
        """Valid JSON text with its strings masked in place, so numbers, layout and repeated keys stay.
        *key* is the field the document sits under: it names a document that is one bare string.
        A registered value that is itself a JSON document is masked as one string, whatever its line ends.
        Strings are matched whole, so it is only found where a JSON value can stand; a member name is never one."""
        value_at = document.find('"')

        def mask(token: re.Match) -> str:
            nonlocal key, value_at
            if self._documents and token["document"]:
                return json.dumps(self._documents[_unix_lines(token["document"])], ensure_ascii=False)
            text = json.loads(token["string"])
            if token["colon"]:
                key, value_at = text, token.end()
                masked = self._scrub(text)
            else:
                masked = self._text(text, key if token.start() == value_at else "")
            return token[0] if masked == text else json.dumps(masked) + (token["colon"] or "")

        return self._tokens.sub(mask, document)


@as_read
def _mask_exact(text: str, secrets: _Secrets) -> str:
    for value, mask in secrets:
        if "\n" in value:
            text = re.sub(_any_line_ends(value), lambda _match, mask=mask: mask, text)
        else:
            text = text.replace(value, mask)
    return text


def _scrub(text: str, secrets: _Secrets, short: _Secrets) -> str:
    # The receiver is another machine, so this holds even with ``security.redact_secrets: false``. Phone
    # numbers stay: they are the chat and sender ids of WhatsApp, Signal and SMS events, not credentials.
    text, media = _take_out_media(_mask_exact(text, secrets) if secrets else text)
    text = _mask_exact(text, short) if short else text
    text = redact_for_egress(_mask_quoted_assignments(text), urls=True, keep_phone_numbers=True)
    return _MEDIA_MARK_RE.sub(lambda mark: media[ord(mark[0]) - _FIRST_MEDIA_MARK], text) if media else text


def _take_out_media(text: str) -> tuple[str, list[str]]:
    """*text* with a mark for each base64 image, audio clip, video or PDF, and what the marks stand for.
    Token patterns match inside encoded bytes by chance, and one masked character ruins the file."""
    media: list[str] = []

    def take_out(run: re.Match) -> str:
        mark = chr(_FIRST_MEDIA_MARK + len(media))
        if not _MEDIA_MARK_RE.match(mark) or not _is_base64_media(run[0]):
            return run[0]
        media.append(run[0])
        return mark

    if len(text) < _MIN_MEDIA_CHARS or _MEDIA_MARK_RE.search(text):
        return text, media
    return _BASE64_RUN_RE.sub(take_out, text), media


def _is_base64_media(run: str) -> bool:
    try:
        raw = base64.b64decode(run, validate=True)
    except ValueError:
        return False
    return raw.startswith(_MEDIA_MAGIC) or raw[4:8] == b"ftyp" or _sniff_mime_from_bytes(raw) is not None


def _mask_quoted_assignments(text: str) -> str:
    """``DB_PASSWORD="two words"``: the redactor's assignment rules end the value at its first space."""
    def mask(assignment: re.Match) -> str:
        name, quote = assignment["name"], assignment["quote"] or "'"
        first, *rest = (assignment["double"] or assignment["single"] or "").split() or [""]
        if not rest:
            return assignment[0]
        # The redactor decides, by the name. A first word that is a token of its own says nothing about the name.
        word = first if redact_credential_shapes(first, force=True) == first else _OPAQUE_SAMPLE
        if redact_credential_shapes(f"{name}={word}", force=True) == f"{name}={word}":
            return assignment[0]
        return f"{name}={quote}***{quote}"

    return _QUOTED_ASSIGNMENT_RE.sub(mask, text) if "=" in text else text


def _is_json_document(text: str) -> bool:
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return False
    try:
        json.loads(text, parse_int=str)  # str: int() refuses more than 4300 digits
    except (ValueError, RecursionError):
        return False
    return True


def _names_a_secret(key: str) -> bool:
    """Whether the redactor masks an opaque value for being in the field *key*. Asked with a sample value, so
    every name rule counts (``MYSQL_PWD``, ``api_key_value``, ``X-Api-Key``, ``Cookie``)."""
    field_text = json.dumps({key: _OPAQUE_SAMPLE}, ensure_ascii=False)
    return _OPAQUE_SAMPLE not in redact_credential_shapes(field_text, force=True)


def _unix_lines(text: str) -> str:
    return text.replace("\r\n", "\n")


def _any_line_ends(text: str) -> str:
    """A pattern for *text* with either kind of line end."""
    return r"\r?\n".join(map(re.escape, _unix_lines(text).split("\n")))


def _build_delivery(
    event: str, target: WebhookTarget, body: bytes, delivery_id: str, home: Optional[str] = None,
    secrets: _Secrets = (),
) -> dict[str, Any]:
    """The masked, signed POST for one event of the profile at *home* (``None``: the process's own).
    Runs on the delivery worker: masking a long conversation would hold up the turn that fired it."""
    with push_state(home=home):
        body = _redact_body(body, secrets)
    # X-Request-ID repeats the delivery id for receivers that dedupe retries on a request id: an
    # unsigned loopback route here, an older Hermes, a third party.
    headers = {
        "Content-Type": "application/json", "User-Agent": "Hermes-Agent-Outbound-Webhook",
        "X-Hermes-Event": event, "X-Hermes-Delivery": delivery_id, "X-Request-ID": delivery_id,
    }
    if target.secret:
        digest = hmac.new(target.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-Hermes-Signature-256"] = f"sha256={digest}"
    return {"url": target.url, "label": target.label, "event": event, "body": body, "headers": headers,
            "timeout": target.timeout, "secret": target.secret}


def _signed_headers(delivery: dict[str, Any]) -> dict[str, str]:
    """Headers for one delivery, taken when sending starts.  Generic V2 (HMAC of "<timestamp>.<body>")
    is the timestamp-bound scheme a Hermes inbound route accepts (body-only MACs are rejected as
    replayable, #154153), so Hermes -> Hermes works (#127471).  Not signed at enqueue: a backed-up queue
    would send a timestamp already outside the receiver's replay window.  Not re-signed per retry: the
    receiver identifies a delivery by that timestamp and body, so a fresh one would run it twice."""
    if not delivery.get("secret"):
        return delivery["headers"]
    from hermes_cli.webhook import generic_v2_signature_headers
    return {**delivery["headers"], **generic_v2_signature_headers(delivery["secret"], delivery["body"])}


def _enqueue(delivery: dict[str, Any]) -> None:
    global _worker
    if _worker is None or not _worker.is_alive():
        with _worker_lock:
            if _worker is None or not _worker.is_alive():
                _worker = threading.Thread(target=_worker_loop, name="outbound-webhooks", daemon=True)
                _worker.start()
                # Daemon worker: a short-lived process could exit right after enqueuing on_session_end.
                # Drain at interpreter shutdown, bounded so a dead endpoint can only delay exit, never hang it.
                atexit.register(flush, timeout=5.0)
    try:
        _delivery_queue.put_nowait(delivery)
    except queue.Full:
        logger.warning(
            "outbound webhook queue full (%d pending) — dropping %s event for %s",
            QUEUE_MAX_SIZE, delivery["event"], delivery["label"],
        )


def _worker_loop() -> None:
    while True:
        delivery = _delivery_queue.get()
        try:
            if delivery is not None:
                _deliver(delivery["build"]())
        except Exception:  # pragma: no cover — defensive
            label = delivery.get("label") if isinstance(delivery, dict) else "?"
            logger.warning("outbound webhook delivery crashed (target=%s)", label, exc_info=True)
        finally:
            _delivery_queue.task_done()
        del delivery  # a worker waiting for the next delivery must not pin the last payload


class _NoRedirectHandler(urlrequest.HTTPRedirectHandler):
    """Refuse redirects: urllib would turn a redirected POST into a body-less GET,
    silently dropping the signed payload. Any 3xx surfaces as HTTPError instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urlrequest.build_opener(_NoRedirectHandler)


def _deliver(delivery: dict[str, Any]) -> None:
    """POST with bounded retries: retry on connection errors and 5xx; 4xx and 3xx are final."""
    event, label = delivery["event"], delivery["label"]
    last_error = ""
    headers = _signed_headers(delivery)
    for attempt in range(1, MAX_DELIVERY_ATTEMPTS + 1):
        req = urlrequest.Request(delivery["url"], data=delivery["body"], headers=headers, method="POST")
        try:
            with _opener.open(req, timeout=delivery["timeout"]) as resp:
                status = getattr(resp, "status", 200)
            if 200 <= status < 300:
                logger.debug("outbound webhook delivered: %s -> %s (HTTP %d)", event, label, status)
                return
            last_error = f"HTTP {status}"
        except urlerror.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if 300 <= exc.code < 400:
                logger.warning(
                    "outbound webhook target redirected (event=%s target=%s): %s -> %s — redirects are not "
                    "followed; update the configured url", event, label, last_error, exc.headers.get("Location", "?"),
                )
                return
            if 400 <= exc.code < 500:
                logger.warning("outbound webhook rejected (event=%s target=%s): %s — not retrying", event, label, last_error)
                return
        except Exception as exc:
            last_error = str(exc) or type(exc).__name__
        if attempt < MAX_DELIVERY_ATTEMPTS:
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    logger.warning(
        "outbound webhook delivery failed after %d attempt(s) (event=%s target=%s): %s",
        MAX_DELIVERY_ATTEMPTS, event, label, last_error,
    )

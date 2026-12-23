"""Optional Webapp sender. Endpoint material is encrypted before entering SQLite."""
import asyncio
import base64
from email.utils import parsedate_to_datetime
import hashlib
import hmac
from http.client import HTTPSConnection
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import ssl
import stat
import time
from threading import Condition
from types import SimpleNamespace

from gateway.session_authorities import served_profile_name
from gateway.session_persistence import authority_persistence
from hermes_cli import browser_credential
from persistence.gateway.web_push import PushAdmissionTarget, PushEnrollment

logger = logging.getLogger(__name__)


class PreviewSendUnconfirmed(Exception):
    """The generic preference committed while a reserved preview was in flight."""


_ENDPOINT = re.compile(
    r"https://(fcm\.googleapis\.com)/(wp|fcm/send)/[A-Za-z0-9_-][A-Za-z0-9_:-]{15,2047}"
)
_INSTALLATION = re.compile(r"[a-f0-9]{64}")


def installation_digest(value):
    if not isinstance(value, str) or not _INSTALLATION.fullmatch(value):
        return None
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def endpoint_route(endpoint):
    if not isinstance(endpoint, str) or not (match := _ENDPOINT.fullmatch(endpoint)):
        raise ValueError("Unsupported Web Push endpoint")
    host = match[1]
    return host, endpoint[len("https://") + len(host):]


def _key(value, size):
    if (not isinstance(value, str) or len(value) != (size * 8 + 5) // 6
            or not re.fullmatch(r"[A-Za-z0-9_-]+", value)):
        raise ValueError("Invalid Web Push key")
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if len(raw) != size or _b64(raw) != value:
        raise ValueError("Invalid Web Push key")
    return raw


def _b64(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def normalize_subscription(value):
    from cryptography.hazmat.primitives.asymmetric import ec

    if not isinstance(value, dict) or set(value) - {"endpoint", "keys", "expirationTime"}:
        raise ValueError("Invalid Web Push subscription")
    endpoint = value.get("endpoint")
    endpoint_route(endpoint)
    keys = value.get("keys")
    if not isinstance(keys, dict) or set(keys) != {"p256dh", "auth"}:
        raise ValueError("Invalid Web Push keys")
    point = _key(keys["p256dh"], 65)
    if point[0] != 4:
        raise ValueError("Invalid Web Push key")
    ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)
    _key(keys["auth"], 16)
    expires = value.get("expirationTime")
    if expires is not None and (type(expires) is not int or not time.time() * 1000 < expires < 2**53):
        raise ValueError("Expired Web Push subscription")
    return {"endpoint": endpoint, "keys": keys, "expirationTime": expires}


def _public_address(host):
    for family, _, _, _, address in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM):
        ip = ipaddress.IPv4Address(address[0])
        if ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local):
            return family, address
    raise OSError("No public Web Push address")


class _PushConnection(HTTPSConnection):
    def connect(self):
        family, address = _public_address(self.host)
        with socket.socket(family, socket.SOCK_STREAM) as raw:
            raw.settimeout(self.timeout)
            raw.connect(address)
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


class PushTransport:
    """A pywebpush session adapter with pinned DNS, normal TLS, and no redirect/proxy handling."""
    def post(self, endpoint, *, timeout, data, headers):
        host, path = endpoint_route(endpoint)
        connection = _PushConnection(host, 443, timeout=timeout, context=ssl.create_default_context())
        try:
            connection.request("POST", path, body=data, headers=headers)
            response = connection.getresponse()
            return SimpleNamespace(status_code=response.status, reason="", text="",
                                   headers={"Retry-After": response.getheader("Retry-After")})
        finally:
            connection.close()


def retry_at(status, header, attempts, now, expires):
    if status not in (None, 429) and not 500 <= status <= 599:
        return None
    delay = min(300, 5 * 2 ** min(attempts, 6))
    try:
        if header:
            requested = int(header) if header.isascii() and header.isdigit() else (
                parsedate_to_datetime(header).timestamp() - now)
            delay = max(delay, requested)
    except (ValueError, TypeError, OverflowError):
        pass
    next_at = now + delay + min(1, delay / 4) * secrets.randbelow(100) / 100
    return next_at if next_at < expires else None


def _read_credentials(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        mode = os.fstat(stream.fileno())
        if not stat.S_ISREG(mode.st_mode) or (
            os.name == "posix" and (stat.S_IMODE(mode.st_mode) & 0o077 or mode.st_uid != os.getuid())
        ):
            raise ValueError("Web Push credentials must be private")
        raw = stream.read(8193)
        if len(raw) > 8192:
            raise ValueError("Web Push credentials are too large")
        return json.loads(raw)


class WebPush:
    def __init__(self, credentials, send=None, *, control_db=None):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from py_vapid import Vapid
        from pywebpush import webpush

        self.signer = Vapid.from_pem(credentials["vapid_private_key"].encode("ascii"))
        self.public_key = _b64(self.signer.public_key.public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint))
        self.contact = credentials["contact"]
        if not re.fullmatch(r"mailto:[^@\s]{1,100}@[^@\s]{1,100}", self.contact):
            raise ValueError("Invalid Web Push contact")
        self.storage_secret = _key(credentials["storage_key"], 32)
        self.vapid_id = hmac.digest(self.storage_secret, self.public_key.encode(), "sha256").hex()
        self.control_db = control_db
        self._dispatch = Condition()
        self._sending = None
        self._sending_preview = None
        self.cipher = AESGCM(self.storage_secret)
        self.send = send or webpush

    @classmethod
    def from_home(cls, home, control_db=None):
        try:
            return cls(_read_credentials(home / "webapp" / "web-push.json"), control_db=control_db)
        except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
            logger.warning("Webapp push unavailable: check the web-push extra and private credentials")
            return None

    def register(self, authority, device, owner, login, value, *, authority_owner=None):
        subscription = normalize_subscription(value)
        target = authority_persistence(authority)
        control = self.control_db or target
        encoded = self._encoded(subscription)
        fingerprint = hmac.digest(self.storage_secret, subscription["endpoint"].encode(), "sha256").hex()
        material = hmac.digest(self.storage_secret, encoded, "sha256").hex()
        nonce = secrets.token_bytes(12)
        sealed = nonce + self.cipher.encrypt(nonce, encoded, self._aad(authority, device))
        enrollment = PushEnrollment(device, owner, login, self.vapid_id, fingerprint, material,
                                    sealed, time.time(), authority_owner)
        epoch = authority.epoch if authority_owner is not None else None

        def accept():
            if epoch is not None:
                from gateway.session_authorities import require_serving
                require_serving(authority)
                authority._require_admission_open()
            return browser_credential.is_current(login)

        elsewhere = None
        if control is not target and not control.serves_same_store(target):
            def elsewhere(grant, profile_grant):
                return target.web_push.install(enrollment, epoch, accept, grant, profile_grant)
        return control.web_push.enroll(enrollment, served_profile_name(authority.profile_id), epoch, accept, elsewhere)

    @staticmethod
    def _encoded(subscription):
        return json.dumps(subscription, sort_keys=True, separators=(",", ":")).encode()

    @staticmethod
    def _aad(authority, device):
        return json.dumps([authority.profile_id, device]).encode()

    def _open(self, authority, row):
        from cryptography.exceptions import InvalidTag

        sealed = row["sealed"]
        try:
            return normalize_subscription(json.loads(
                self.cipher.decrypt(sealed[:12], sealed[12:], self._aad(authority, row["device"]))))
        except (InvalidTag, ValueError, TypeError, RecursionError):
            self._retire(authority, row)
            return None

    def _retire(self, authority, row):
        authority_persistence(authority).web_push.retire(row["device"], row["version"])

    def _grants(self, authority, device):
        repo = (self.control_db or authority_persistence(authority)).web_push
        return repo.grants(device, served_profile_name(authority.profile_id))

    def active(self, authority, device, owner, login):
        (current, grant, recorded_login), profile_grant = self._grants(authority, device)
        if (current, recorded_login) != (owner, login):
            return None
        target = PushAdmissionTarget(device, owner, login, self.vapid_id, grant, "")
        row = authority_persistence(authority).web_push.active(target)
        if row is not None and row["profile_grant"] == profile_grant and self._open(authority, row) is not None:
            return row
        return None

    def can_open(self, authority, device, owner, login, event_id, session_id):
        grants = self._grants(authority, device)
        (current, grant, recorded_login), profile_grant = grants
        if (current, recorded_login) != (owner, login):
            return False
        target = PushAdmissionTarget(device, owner, login, self.vapid_id, grant, "")
        allowed = authority_persistence(authority).web_push.click_target(
            target, profile_grant, event_id, session_id, time.time())
        # Device/profile revocation can land in the control database during the profile read.
        return allowed and self._grants(authority, device) == grants and browser_credential.is_current(login)

    def matches(self, authority, device, owner, login, value):
        encoded = self._encoded(normalize_subscription(value))
        material = hmac.digest(self.storage_secret, encoded, "sha256").hex()
        row = self.active(authority, device, owner, login)
        return row is not None and hmac.compare_digest(row["material"], material)

    def set_preview(self, authority, device, owner, login, preview):
        row = self.active(authority, device, owner, login)
        if row is None:
            return None
        saved = authority_persistence(authority).web_push.set_preview(row, preview)
        if saved is False:
            with self._dispatch:
                if not self._dispatch.wait_for(
                    lambda: self._sending_preview != (authority.profile_id, device), timeout=7
                ):
                    raise PreviewSendUnconfirmed()
        return saved

    def _reserve_dispatch(self, authority, row, preview):
        # An opt-out writes before joining this boundary. It either wins the fresh
        # read or waits for this reserved attempt before acknowledging.
        with self._dispatch:
            if dict(row).get("report_owner") is not None and (
                    not browser_credential.is_current(row["login"])
                    or self._grants(authority, row["device"]) != (
                        (row["owner"], row["grant"], row["login"]), row["profile_grant"])):
                return None
            allowed = authority_persistence(authority).web_push.dispatch_preview(row)
            if allowed and preview is not None:
                self._sending_preview = (authority.profile_id, row["device"])
            return allowed

    def binding(self, authority, device, owner, login):
        row = self.active(authority, device, owner, login)
        if row is None:
            return None
        return PushAdmissionTarget(device, owner, login, self.vapid_id, row["grant"], row["version"])

    def report_installations(self, authority, owner):
        """Snapshot verified bindings off the profile writer (control owns grants)."""
        try:
            login = browser_credential.generation()
        except OSError:
            return []
        rows = authority_persistence(authority).web_push.installation_candidates(owner, login, self.vapid_id)
        return [dict(row) for row in rows if self.active(authority, row["device"], row["owner"], login)]

    def test(self, authority, device, owner, login):
        row = self.active(authority, device, owner, login)
        if row is None:
            return "inactive"
        target = PushAdmissionTarget(device, owner, login, self.vapid_id, row["grant"], row["version"])
        return authority_persistence(authority).web_push.test_delivery(target, time.time())

    def wait_for_dispatch(self, device):
        # The caller has already persisted revocation. A sender that entered the dispatch
        # section first must finish before we confirm; a later sender rechecks the grant.
        with self._dispatch:
            return self._dispatch.wait_for(lambda: self._sending != device, timeout=7)

    def _send(self, profile, row, remaining, subscription, preview):
        from pywebpush import WebPushException

        host, _ = endpoint_route(subscription["endpoint"])
        value = {"kind": "turn" if row["session_id"] is not None else "test",
                 "id": row["id"], "session": row["session_id"], "profile": profile}
        if preview is not None:
            value["preview"] = preview
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        try:
            response = self.send(subscription, data=payload, vapid_private_key=self.signer,
                                 vapid_claims={"aud": f"https://{host}", "sub": self.contact},
                                 headers={"Urgency": "high"},
                                 requests_session=PushTransport(), ttl=remaining, timeout=6)
        except WebPushException as exc:
            response = exc.response
        return (response.status_code, response.headers.get("Retry-After")) if response is not None else (None, None)

    def deliver_one(self, authority, profile, login):
        now = time.time()
        repo = authority_persistence(authority).web_push
        if not repo.next_ready(now):
            return False
        row = repo.claim(now)
        if row is None:
            return False
        with self._dispatch:
            self._sending = row["device"]
        try:
            self._deliver_claim(authority, profile, login, row)
        finally:
            with self._dispatch:
                self._sending = None
                self._sending_preview = None
                self._dispatch.notify_all()
        return True

    def _deliver_claim(self, authority, profile, login, row):
        device_grant, profile_grant = self._grants(authority, row["device"])
        if (row["vapid"] != self.vapid_id or row["login"] != login
                or device_grant != (row["owner"], row["grant"], login) or row["profile_grant"] != profile_grant):
            self._retire(authority, row)
            return
        subscription = self._open(authority, row)
        if subscription is None:
            return
        try:
            repo = authority_persistence(authority).web_push
            allowed, source = repo.preview_data(row)
            preview = None
            if source is not None:
                from gateway.web_push.preview import make_preview

                preview = make_preview(source["title"], source["answer"])
                allowed = repo.dispatch_preview(row)
                if not allowed:
                    preview = None
            allowed = self._reserve_dispatch(authority, row, preview) if allowed is not None else None
            if allowed is None:
                repo.finish(row, None)
                return
            if not allowed:
                preview = None
            remaining = int(row["expires_at"] - time.time())
            status, retry = self._send(profile, row, remaining, subscription, preview) if remaining > 0 else (400, None)
        except OSError:
            status, retry = None, None
        except Exception:
            # Third-party exceptions can contain endpoint credentials and response bodies.
            status, retry = 400, None
            logger.warning("Web Push delivery failed to encode or complete")
        if status in (404, 410):
            self._retire(authority, row)
        else:
            retry_time = retry_at(status, retry, row["attempts"], time.time(), row["expires_at"])
            authority_persistence(authority).web_push.finish(row, retry_time)

    async def run(self, runner, stopped, current_login):
        from gateway.session_authorities import local_bots

        next_prune = 0
        while not stopped.is_set():
            busy = False
            now = time.time()
            for bot in local_bots(runner):
                if stopped.is_set():
                    break
                if bot.problem or bot.retiring:
                    continue
                try:
                    if now >= next_prune:
                        await asyncio.to_thread(authority_persistence(bot.authority).web_push.prune, now)
                    busy = await asyncio.to_thread(self.deliver_one, bot.authority, bot.name, current_login()) or busy
                except Exception:
                    logger.warning("Web Push queue unavailable for this pass")
            if now >= next_prune:
                next_prune = now + 60
            try:
                await asyncio.wait_for(stopped.wait(), timeout=0.15 if busy else 1)
            except TimeoutError:
                continue

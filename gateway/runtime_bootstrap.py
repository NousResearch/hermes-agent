"""Private local bootstrap grants; never put these credentials in discovery."""
from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import threading
import time

logger = logging.getLogger(__name__)

# Domain separation for the store's HMAC signatures (Req 21a): a ticket MAC never verifies as a
# forward-token MAC and the other way round.
_TICKET_DOMAIN = 'hermes-ticket-v1'
_FORWARD_DOMAIN = 'hermes-forward-v1'
_MAC_HEX_LENGTH = 64

_PURPOSE_CAPABILITIES = {
    'interactive': frozenset({'session:create', 'session:read', 'session:submit',
                              'session:control', 'session:approve', 'session:respond'}),
    'native-http': frozenset({'http:owner'}),
    # Same-user host operation, not permission to read or mutate another profile.
    'native-profile-create': frozenset({'profiles:create'}),
    # Rename/delete of the ONE profile it is minted for (#140345): a registry write on that home,
    # never a read of it or any other route.
    'native-profile-registry': frozenset({'profiles:registry'}),
    'exposure': frozenset({'transport:delegate'}),
    'worker-adoption': frozenset({'worker:adopt'}),
}
# A grant's profile reach: its own home, or (interactive only) every served sibling.
_SCOPES = frozenset({'profile', 'host'})
# The one ``via`` a mint may name: the dashboard relaying a chat for a client signed in to it. The
# grant carries it to the socket that redeems the ticket; nothing that socket sends can set it.
DASHBOARD_LOGIN = 'dashboard-login'


def _is_browser_base(value) -> bool:
    from hermes_cli.dashboard_auth.prefix import _normalise_public_url
    return isinstance(value, str) and len(value) <= 2048 and _normalise_public_url(value) == value


class TicketStore:
    TTL_SECONDS = 30
    MAX_ENTRIES = 1024

    def __init__(self, instance_id: str, profile_ids: frozenset[str]):
        if not instance_id or not profile_ids:
            raise ValueError('bootstrap requires instance and served profiles')
        self.instance_id = instance_id
        self.profile_ids = frozenset(profile_ids)
        # Per-store HMAC key: never part of a ticket, discovery answer, log line or repr.
        self.__signing_key = secrets.token_bytes(32)
        self._entries: dict[str, tuple[float, dict]] = {}
        # One-time nonces of already-spent forward tokens (Req 21a/d, N4): neither a mint nor a
        # forwarded-verb verification may replay a token inside its 30 s window. Values are the
        # monotonic deadline after which the nonce can no longer match an unexpired token.
        self._spent_forward: dict[str, float] = {}
        self._lock = threading.Lock()

    def _mac(self, domain: str, *, profile_id: str, subject: str, purpose: str, expiry: int) -> str:
        """HMAC-SHA256 over the canonical binding ``instance|profile|subject|purpose|expiry``."""
        message = f'{domain}|{self.instance_id}|{profile_id}|{subject}|{purpose}|{expiry}'.encode()
        return hmac.new(self.__signing_key, message, hashlib.sha256).hexdigest()

    @staticmethod
    def _structured_login_subject(subject) -> bool:
        """Whether ``subject`` is the gateway's structured dashboard-login form (``auth:v1:[...]``).

        Only that form needs a gateway-signed forward token to be minted (Req 21a/c); a peer
        subject (``uid:``/``sid:``/``local:``) mints without one as before.
        """
        from gateway.session_identity import parse_authenticated_subject
        return parse_authenticated_subject(subject) is not None

    @staticmethod
    def _deny(reason: str, error: str, *, warn: bool = True) -> PermissionError:
        """One WARN per refused bootstrap credential; the reason names no subject or secret.

        ``warn=False`` keeps an intermediate purpose attempt silent so a redeem that goes on to
        succeed (or fail once) logs exactly one refusal."""
        if warn:
            logger.warning('bootstrap refused: %s', reason)
        return PermissionError(error)

    def sign_forward(self, subject, *, profile_id, purpose, expiry=None) -> str:
        """Gateway-signed forward token: the one proof that lets a same-user peer mint a ticket for
        the named dashboard login subject (Req 21a/c). Format ``<nonce>.<mac>``; the TTL is hard
        capped at :attr:`TTL_SECONDS`, a caller can never choose a longer expiry."""
        if (not isinstance(subject, str) or not subject or len(subject) > 256
                or profile_id not in self.profile_ids or purpose not in _PURPOSE_CAPABILITIES):
            raise PermissionError('bootstrap binding rejected')
        now = int(time.time())
        hard_expiry = now + self.TTL_SECONDS
        if expiry is None:
            deadline = hard_expiry
        elif isinstance(expiry, bool) or not isinstance(expiry, int) or expiry <= now:
            raise PermissionError('bootstrap binding rejected')
        else:
            deadline = min(expiry, hard_expiry)
        nonce = secrets.token_urlsafe(32)
        mac = self._mac(_FORWARD_DOMAIN, profile_id=profile_id, subject=subject,
                        purpose=purpose, expiry=deadline)
        return f'{nonce}.{mac}'

    def verify_forward(self, token, *, profile_id, subject, purpose, consume: bool = True) -> bool:
        """Whether ``token`` is this store's signature over exactly ``(profile_id, subject, purpose)``
        with an expiry still in the future. Logs nothing: the refusing caller warns once.

        The token is single-use (N4): its nonce is recorded on first acceptance and every later
        verification is refused, so a captured forward token cannot be replayed inside its 30 s
        window. ``consume=False`` checks without marking (the ``session-ticket`` pre-check, whose
        ``mint`` performs the one consuming verification).
        """
        if (not isinstance(token, str) or len(token) > 256
                or not all(isinstance(value, str) and value for value in (profile_id, subject, purpose))):
            return False
        nonce, separator, mac = token.partition('.')
        if not separator or not nonce or len(mac) != _MAC_HEX_LENGTH:
            return False
        now = int(time.time())
        # The expiry is MAC-bound, not carried: only expiries inside the live window can match,
        # so an old or long-lived token never verifies even with a valid MAC.
        matched = False
        for expiry in range(now + 1, now + self.TTL_SECONDS + 1):
            expected = self._mac(_FORWARD_DOMAIN, profile_id=profile_id, subject=subject,
                                 purpose=purpose, expiry=expiry)
            if hmac.compare_digest(expected, mac):
                matched = True
                break
        if not matched:
            return False
        with self._lock:
            now_mono = time.monotonic()
            self._spent_forward = {k: v for k, v in self._spent_forward.items() if v > now_mono}
            if nonce in self._spent_forward:
                return False
            if consume:
                self._spent_forward[nonce] = now_mono + self.TTL_SECONDS
        return True

    def mint(self, *, profile_id, subject, purpose, scope='profile', refuse_restart_wait=False, via=None,
             browser_base='', forward_token=None) -> str:
        """``scope='host'`` lets an interactive connection select every profile this process
        serves (the Desktop's one shared socket); the default binds exactly ``profile_id``.
        ``refuse_restart_wait``: the socket redeeming it is refused while a restart's after-turn
        wait is open, however long after the mint that wait began (a machine poller, never a human).
        ``via``: ``DASHBOARD_LOGIN`` when the dashboard mints an interactive ticket for a signed-in
        client's relayed chat; the grant then carries it.
        ``browser_base``: where that client's browser reaches the dashboard, as the dashboard itself worked
        it out; a card's OAuth redirect returns there.
        A structured login subject is minted only against a valid ``forward_token`` for exactly this
        ``(profile_id, subject, purpose)``; without one it is refused (Req 21a/c)."""
        if (profile_id not in self.profile_ids or purpose not in _PURPOSE_CAPABILITIES or not subject
                or scope not in _SCOPES or (scope == 'host' and purpose != 'interactive')
                or (via is not None and (via != DASHBOARD_LOGIN or purpose != 'interactive'))
                or (browser_base and (purpose != 'interactive' or not _is_browser_base(browser_base)))):
            raise PermissionError('bootstrap binding rejected')
        if self._structured_login_subject(subject) and not self.verify_forward(
                forward_token, profile_id=profile_id, subject=subject, purpose=purpose):
            raise self._deny('forwarded subject without a valid signature', 'forwarded subject requires signature')
        with self._lock:
            now = time.monotonic()
            self._entries = {k: v for k, v in self._entries.items() if v[0] > now}
            if len(self._entries) >= self.MAX_ENTRIES:
                raise PermissionError('bootstrap capacity exhausted')
            expiry = int(time.time()) + self.TTL_SECONDS
            nonce = secrets.token_urlsafe(32)
            mac = self._mac(_TICKET_DOMAIN, profile_id=profile_id, subject=subject,
                            purpose=purpose, expiry=expiry)
            ticket = f'{nonce}.{mac}'
            self._entries[hashlib.sha256(ticket.encode()).hexdigest()] = (
                now + self.TTL_SECONDS,
                {'instance_id': self.instance_id, 'profile_id': profile_id, 'subject': subject,
                 'purpose': purpose, 'capabilities': _PURPOSE_CAPABILITIES[purpose], 'scope': scope,
                 'expiry': expiry, 'mac': mac,
                 'refuse_restart_wait': bool(refuse_restart_wait), **({'via': via} if via else {}),
                 **({'browser_base': browser_base} if browser_base else {})})
            return ticket

    def redeem(self, ticket, *, profile_id, purpose, warn: bool = True) -> dict:
        """``profile_id=None`` accepts a ticket minted for ANY served profile; the returned grant's
        ``profile_id`` then selects the authority. A named profile must match exactly.
        The ticket's MAC is recomputed over the stored binding and compared in constant time; a
        forged, malformed or expired credential is refused with one WARN (Req 21d). ``warn=False``
        keeps an intermediate purpose attempt silent (``_redeem_http_ticket`` warns after its last)."""
        if not isinstance(ticket, str) or len(ticket) > 256:
            raise self._deny('malformed ticket', 'invalid bootstrap ticket', warn=warn)
        key = hashlib.sha256(ticket.encode()).hexdigest()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise self._deny('unknown ticket', 'invalid bootstrap ticket', warn=warn)
            expires, grant = entry
            if expires <= time.monotonic():
                del self._entries[key]
                raise self._deny('expired ticket', 'expired bootstrap ticket', warn=warn)
            expected = self._mac(_TICKET_DOMAIN, profile_id=grant['profile_id'], subject=grant['subject'],
                                 purpose=grant['purpose'], expiry=grant['expiry'])
            nonce, separator, mac = ticket.partition('.')
            if not separator or not nonce or not hmac.compare_digest(expected, mac):
                raise self._deny('ticket signature mismatch', 'invalid bootstrap ticket', warn=warn)
            served = grant['profile_id'] in self.profile_ids if profile_id is None else grant['profile_id'] == profile_id
            if not served or grant['purpose'] != purpose:
                raise self._deny('ticket binding mismatch', 'bootstrap binding rejected', warn=warn)
            del self._entries[key]
            return dict(grant)

    def outstanding(self) -> bool:
        """An unexpired ticket was minted and not yet redeemed: a client is attaching right now."""
        with self._lock:
            now = time.monotonic()
            return any(expires > now for expires, _grant in self._entries.values())

    def revoke(self) -> None:
        with self._lock:
            self._entries.clear()
            self._spent_forward.clear()

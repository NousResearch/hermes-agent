"""Process-local callback provenance; private snapshots are revalidated, not grants."""
from contextlib import contextmanager
from copy import copy
from contextvars import ContextVar
from pathlib import Path
import weakref
import hashlib
import hmac
import json

from persistence.core.errors import AuthorityRefusal

_callback: ContextVar[tuple | None] = ContextVar('native_ingress_callback', default=None)
_relay_callback: ContextVar[tuple | None] = ContextVar('relay_ingress_callback', default=None)


@contextmanager
def relay_callback(transport, event, *, arrival=None):
    # Only the authenticated WS reader installs this; wire fields cannot mint it.
    # Order both inbound events and raw forwards before any adapter await.
    from gateway.session_authority import route_order
    event._relay_arrival = next(route_order) if arrival is None else arrival
    token = _relay_callback.set((transport, event))
    try:
        yield
    finally:
        _relay_callback.reset(token)


@contextmanager
def relay_passthrough_event(transport, forward, event):
    # A passthrough frame is decoded after the reader bound its proof to the raw forward; move
    # that proof onto the decoded event. Without the reader's binding nothing is minted.
    bound = _relay_callback.get()
    if bound is None or bound[0] is not transport or bound[1] is not forward:
        yield
        return
    with relay_callback(transport, event, arrival=forward._relay_arrival):
        yield


def _relay_connector(adapter, source):
    from gateway.relay.ws_transport import WebSocketRelayTransport
    transport = getattr(adapter, '_transport', None)
    if (not isinstance(transport, WebSocketRelayTransport)
            or not transport._gateway_id or not transport._upgrade_secret
            or transport.auth_revoked or transport._closing or transport._ws is None
            or transport.descriptor_for_platform(source.platform.value) is None
            or transport._bot_id_for(source.platform.value) is None):
        raise AuthorityRefusal('permission_denied')
    identity = json.dumps([transport._url, transport._gateway_id, transport._identities],
                          sort_keys=True, separators=(',', ':'))
    connector = hmac.new(transport._upgrade_secret.encode(), identity.encode(), hashlib.sha256).hexdigest()
    return transport, connector


def _relay_seal(transport, source, provenance):
    binding = [provenance, source.to_dict(), source.is_bot]
    return hmac.new(transport._upgrade_secret.encode(),
                    json.dumps(binding, sort_keys=True, separators=(',', ':')).encode(),
                    hashlib.sha256).hexdigest()


def reseal_relay(adapter, source, provenance):
    """*provenance* bound to the stored *source* dict instead; only for a seal the caller verified."""
    from gateway.session import SessionSource
    stored = SessionSource.from_dict(source)
    stored.is_bot = source['is_bot']
    base = {key: value for key, value in provenance.items() if key != 'relay'}
    return {**base, 'relay': _relay_seal(adapter._transport, stored, base)}


def register_transport_home(runner, profile, home):
    """Called when the server creates a callback, never from event home fields."""
    homes = getattr(runner, '_native_transport_homes', None)
    if homes is None:
        homes = runner._native_transport_homes = {}
    homes[profile] = Path(home).resolve() if home is not None else None


@contextmanager
def native_callback(runner, event, transport_home, profile=None):
    if transport_home is None:
        if getattr(runner, 'session_authority', None) is not None:
            raise AuthorityRefusal('profile_mismatch')
        yield
        return
    token = _callback.set((runner, event, Path(transport_home).resolve(), profile))
    try:
        yield
    finally:
        _callback.reset(token)


def carry_callback(event, rewritten):
    """Gateway code that rebuilds a callback's event (a ``pre_gateway_dispatch`` rewrite, the
    ``/retry`` re-send) keeps the callback's provenance, but only on the source object the callback
    authenticated: a new event with a swapped source carries nothing (#139045, #139040)."""
    for bound_var in (_callback, _relay_callback):
        bound = bound_var.get()
        if bound is not None and bound[1] is event and rewritten.source is event.source:
            if bound_var is _relay_callback:
                rewritten._relay_arrival = event._relay_arrival
            bound_var.set((bound[0], rewritten, *bound[2:]))


_PREFIX_PRODUCERS = ('webhook', 'api_server', 'msgraph_webhook')


def _runtime_profile(runner, source, profile, owner_name, homes, relay):
    """The multiplexed runtime profile *source* routes to; ``_binding`` checks it is served."""
    # Same matcher as ingress stamping, ``user_id`` included: a ``user_id`` route stamps the
    # source upstream, so it must resolve here too. A route applies only to its bot_profile's
    # bot (#104933), so the receiving adapter's owner is part of the match.
    matches = [route for route in runner.config.profile_routes if route.matches(
        source.platform.value, guild_id=source.scope_id, chat_id=source.chat_id,
        thread_id=source.thread_id, parent_chat_id=source.parent_chat_id,
        adapter_profile=profile, user_id=source.user_id)]
    if source.profile and source.platform.value in _PREFIX_PRODUCERS:
        # ``/p/<profile>/`` producers address a profile explicitly on the HOST's listener; that
        # URL prefix names the profile and wins over ``profile_routes`` (webhook.py /
        # api_server.py stamp it; a bare producer source carries the routed name itself).
        return source.profile
    if matches:
        rank = max(route.specificity for route in matches)
        best = [route for route in matches if route.specificity == rank]
        if len(best) != 1:
            raise AuthorityRefusal('admission_conflict')
        return best[0].profile
    if relay and profile is None and source.profile in homes:
        # The instance's one authenticated connector (relay is process-level) routes scopes to
        # served profiles (Team Gateway); the relay seal covers ``source.profile``.
        return source.profile
    return owner_name


def _mention_profile(adapter, source, homes, relay):
    """The served profile an in-message ``$<profile>`` address re-homed *source* to, else None.

    Only the receiving bot can make that claim: ``profile_mention`` is an in-process marker its
    adapter sets on the copy it dispatches (never serialized, so no wire field, relay frame or
    stored row mints it; ``restore_provenance`` re-arms it only from provenance this binding
    recorded). The bot re-confirms on every check that the target is still served and opted in
    (``profile_mention_targets``), as a ``profile_routes`` match is re-matched against the config."""
    if relay or getattr(source, 'profile_mention', False) is not True or source.profile not in homes:
        return None
    targets = getattr(adapter, 'profile_mention_targets', None)
    return source.profile if callable(targets) and source.profile in targets() else None


def _binding(runner, source, profile):
    registries = [(None, runner.adapters), *getattr(runner, '_profile_adapters', {}).items()]
    from gateway.config import Platform
    relay = source.delivered_via_upstream_relay is True
    platform = Platform.RELAY if relay else source.platform
    candidates = [(owner, mapping.get(platform)) for owner, mapping in registries]
    adapter = next((adapter for owner, adapter in candidates if owner == profile), None)
    if adapter is None or sum(item is adapter for _, item in candidates) != 1:
        raise AuthorityRefusal('not_found')
    home = getattr(runner, '_native_transport_homes', {}).get(profile)
    if home is None or not home.is_dir():
        raise AuthorityRefusal('profile_mismatch')
    runtime_home = home
    multiplex = getattr(runner.config, 'multiplex_profiles', False)
    if not multiplex and source.profile:
        raise AuthorityRefusal('profile_mismatch')
    mentioned = None
    if multiplex:
        # Only the reservation-backed server registry proves a served home. Directory
        # discovery and _resolve_profile_home_for_source's primary fallback do not.
        reserved = getattr(runner.config, '_runtime_profile_homes', None)
        if reserved is None:
            raise AuthorityRefusal('profile_mismatch')
        homes = {}
        for name, path in reserved:
            canonical = Path(path).resolve()
            if name in homes or canonical in homes.values():
                raise AuthorityRefusal('profile_mismatch')
            homes[name] = canonical
        # The primary is the reserved entry whose home IS the launch home (identity, not the
        # display name: a custom HERMES_HOME reports 'custom' while its reservation says 'default').
        from hermes_constants import get_process_hermes_home
        launch = get_process_hermes_home().resolve()
        primary = next((name for name, path in homes.items() if path == launch), None)
        if primary is None:
            raise AuthorityRefusal('profile_mismatch')
        owner_name = profile or primary
        if homes.get(owner_name) != home:
            raise AuthorityRefusal('profile_mismatch')
        mentioned = _mention_profile(adapter, source, homes, relay)
        runtime_profile = mentioned or _runtime_profile(runner, source, profile, owner_name, homes, relay)
        if (source.profile or primary) != runtime_profile or runtime_profile not in homes:
            raise AuthorityRefusal('profile_mismatch')
        runtime_home = homes[runtime_profile]
        # Revoking ONE served profile (its directory removed) fails that profile only.
        if not runtime_home.is_dir():
            raise AuthorityRefusal('profile_mismatch')
    # A configured/transport home is NOT proof of a runtime DB owner: the runtime home must be
    # one this process reserved and built an authority for, never a borrowed launch DB.
    from gateway.session_authorities import authority_for_home
    authority = authority_for_home(runner, runtime_home)
    if authority is None:
        raise AuthorityRefusal('profile_mismatch')
    if relay:
        transport, connector = _relay_connector(adapter, source)
    else:
        # The connector pins "the same credential still serves this route" across a restart. A
        # plugin platform with no discoverable credential (in-memory / socket-only adapters) is
        # still one registered adapter; it binds by platform + owning profile rather than being
        # refused as not_found.
        connector = (runner._adapter_credential_fingerprint(adapter)
                     or f'adapter:{source.platform.value}:{profile or ""}')
    if connector is None:
        raise AuthorityRefusal('not_found')
    provenance = {'transport_home': str(home), 'runtime_home': str(runtime_home),
                  'platform': source.platform.value, 'connector': connector}
    if multiplex:
        provenance['transport_profile'] = profile
        provenance.update({'profile_mention': True} if mentioned else {})
    if relay:
        provenance['relay'] = _relay_seal(transport, source, provenance)
    return adapter, home, runtime_home, provenance


def capture_provenance(runner, event):
    context = _callback.get()
    if context is None or context[0] is not runner or context[1] is not event:
        return None
    adapter, home, _, provenance = _binding(runner, event.source, context[3])
    if event.source.delivered_via_upstream_relay:
        delivery = _relay_callback.get()
        if delivery is None or delivery[0] is not adapter._transport or delivery[1] is not event:
            raise AuthorityRefusal('permission_denied')
        owner = (adapter, context[3])
    else:
        owner = runner._transport_owner(event.source)
    if owner is None or owner[0] is not adapter or home != context[2]:
        raise AuthorityRefusal('not_found')
    return provenance


def restore_provenance(runner, source, provenance):
    """Resolve current owned connector/home before installing in-process auth context."""
    if not isinstance(provenance, dict):
        raise AuthorityRefusal('invalid_params')
    candidate = copy(source)
    candidate.delivered_via_upstream_relay = 'relay' in provenance
    # A ``$<profile>`` re-home this binding recorded; ``_binding`` re-checks the bot still allows it.
    candidate.profile_mention = provenance.get('profile_mention') is True
    adapter, home, runtime_home, expected = _binding(runner, candidate, provenance.get('transport_profile'))
    if provenance != expected:
        raise AuthorityRefusal('profile_mismatch')
    source.delivered_via_upstream_relay = candidate.delivered_via_upstream_relay
    source.profile_mention = candidate.profile_mention  # a restored turn keeps its profile label
    source._transport_adapter_ref = weakref.ref(adapter)
    # Re-pin the identity ingress resolved: the drained turn's route records the receiving bot from it
    # (``SessionEntry.transport_profile``), so after a restart its session still answers through that bot.
    from gateway.session_identity import canonical_identity
    canonical_identity(source, runner=runner, adapter=adapter, transport_profile=provenance.get('transport_profile'))
    source._authorization_profile_home = home
    return runtime_home


async def reauthorize_roles(runner, source, provenance):
    """A role flag requests a connector check; it never supplies permission. Returns
    ``(fresh_roles, consulted)``: whether the flag stands, and whether the connector was asked."""
    if not source.role_authorized:
        return False, False
    if provenance is None or source.delivered_via_upstream_relay:
        raise AuthorityRefusal('invalid_params')
    restore_provenance(runner, source, provenance)
    adapter = runner._adapter_for_source(source)
    if runner._is_user_authorized_for_source(source, allow_adapter_delegation=False):
        return True, False  # Direct allowlist/pairing remains an independent grant.
    check = getattr(type(adapter), 'reauthorize_native_roles', None)
    if check is None:
        raise AuthorityRefusal('permission_denied')
    from gateway.profile_scope_prefetch import prepared_profile_runtime_scope
    async with prepared_profile_runtime_scope(Path(provenance['transport_home'])):
        allowed = await check(adapter, source)
    # A registry/profile/credential change during SDK I/O cannot borrow its result.
    restore_provenance(runner, source, provenance)
    if runner._adapter_for_source(source) is not adapter:
        raise AuthorityRefusal('not_found')
    if allowed is not True:
        raise AuthorityRefusal('permission_denied')
    return True, True


def callback_runner():
    context = _callback.get()
    return context[0] if context else None

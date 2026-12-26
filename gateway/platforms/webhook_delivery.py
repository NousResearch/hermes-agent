"""Validated webhook destinations live in the owner's admitted input, not a TTL cache."""
from copy import deepcopy
import hashlib
import json

from persistence.core.errors import AuthorityRefusal


def validate_bot_chat_route(route):
    """Bot Chat is canonical local addressing; mode conflicts stay with their owners."""
    from gateway.webhooks.target import is_bot_chat, target_home, target_profile
    validate_bot_chat_address(route)
    target = route.get('deliver')
    if is_bot_chat(target) and target_profile(target) is not None:
        target_home(target, None)


def validate_bot_chat_address(route):
    """Validate trusted address syntax without acquiring a new recipient incarnation."""
    from gateway.webhooks.target import is_bot_chat, target_profile
    if not is_bot_chat(route.get('deliver')):
        return
    target_profile(route['deliver'])
    if route.get('deliver_extra'):
        raise ValueError('bot-chat does not support deliver_extra')


def route_digest(adapter, chat_id):
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    adapter._reload_dynamic_routes()
    try:
        route_name = _WebhookDeliveryIdentity.route_from_chat_id(chat_id)
    except (ValueError, TypeError, IndexError):
        raise AuthorityRefusal('not_found') from None
    route = adapter._routes.get(route_name)
    if route is None:
        raise AuthorityRefusal('not_found')
    try:
        # Current route authorization must not depend on a recipient still existing.
        # New preparations acquire a pin separately; retries enforce their retained pin.
        validate_bot_chat_address(route)
    except ValueError:
        raise AuthorityRefusal('invalid_params') from None
    return hashlib.sha256(json.dumps(route, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_destination(delivery):
    from gateway.platforms.webhook import _is_known_platform, _REPO_RE
    if (not isinstance(delivery, dict)
            or not {'deliver', 'deliver_extra'} <= set(delivery)
            or set(delivery) - {'deliver', 'deliver_extra', 'profile', 'mirror', 'route'}
            or (delivery.get('profile') is not None and not isinstance(delivery['profile'], str))
            or not isinstance(delivery.get('mirror', False), bool)
            or (delivery.get('route') is not None and not isinstance(delivery['route'], str))):
        raise AuthorityRefusal('invalid_params')
    target, extra = delivery['deliver'], delivery['deliver_extra']
    if not isinstance(target, str) or not isinstance(extra, dict):
        raise AuthorityRefusal('invalid_params')
    from gateway.webhooks.target import is_bot_chat, target_profile
    if is_bot_chat(target):
        try:
            target_profile(target)
        except ValueError:
            raise AuthorityRefusal('invalid_params') from None
        if extra or not delivery.get('route'):
            raise AuthorityRefusal('invalid_params')
        return {key: deepcopy(delivery[key]) for key in ('deliver', 'deliver_extra', 'profile', 'route')
                if key in delivery and delivery[key] is not None}
    if target == 'github_comment':
        repo, number = extra.get('repo'), extra.get('pr_number')
        if not isinstance(repo, str) or not _REPO_RE.fullmatch(repo) or not str(number).isdigit() or int(number) <= 0:
            raise AuthorityRefusal('invalid_params')
    elif target != 'log' and not _is_known_platform(target):
        raise AuthorityRefusal('invalid_params')
    # Configuration extras may contain credentials or whole rendered payloads.
    # Persist only fields the selected sender actually consumes.
    fields = {'log': (), 'github_comment': ('repo', 'pr_number')}.get(
        target, ('chat_id', 'message_thread_id', 'thread_id'))
    result = {'deliver': target, 'deliver_extra': deepcopy({key: extra[key] for key in fields if key in extra})}
    # Omit the unbound defaults to preserve pre-profile receipt fingerprints.
    if delivery.get('profile'):
        result['profile'] = delivery['profile']
    # Route opt-in (``mirror_to_session: true``): the delivered text is mirrored into the target chat's
    # session; the destination row carries it so a replayed delivery mirrors exactly like the first.
    if delivery.get('mirror') is True:
        result['mirror'] = True
        if delivery.get('route'):
            result['route'] = delivery['route']  # the mirror's label only
    return result


def snapshot_destination(adapter, delivery):
    from gateway.config import Platform

    result = validate_destination(delivery)
    from gateway.webhooks.target import is_bot_chat
    if result['deliver'] not in {'log', 'github_comment'} and not is_bot_chat(result['deliver']) and not result['deliver_extra'].get('chat_id'):
        profile = result.get('profile')
        try:
            platform = Platform(result['deliver'])
        except ValueError:
            # A platform that left core, plugin not loaded: the route stays loaded (``is_known_platform``), and
            # the refusal names the install so the retryable 503 is not the operator's only clue. The command
            # leads: the detail's length bound (a 64-char profile id) may cut only the trailing text.
            from hermes_cli.left_core_migration import platform_install_command
            command = platform_install_command(result['deliver'])
            raise AuthorityRefusal('not_found', field='deliver', detail=(
                f"run `{command}`: the '{result['deliver']}' platform moved out of core into a plugin"
                if command else None)) from None
        with adapter._profile_scope(profile):
            home = adapter._delivery_config(profile).get_home_channel(platform)
        if home is None:
            raise AuthorityRefusal('not_found')
        result['deliver_extra']['chat_id'] = home.chat_id
    return result


def retained_destination(adapter, chat_id):
    """Readback also checks today's connector and authorization; retained data is not a grant."""
    from gateway.session_envelope import restore_native, _validate_native
    runner = adapter.gateway_runner or getattr(adapter._message_handler, '__self__', None)
    from gateway.platforms.api_server_store import authority_store
    from gateway.session_authorities import active_authority, all_authorities, serving_authorities
    if not all_authorities(runner):
        return validate_destination(adapter._delivery_info.get(chat_id))
    # The reply leg runs in the routed profile's scope; that ledger holds the destination. A
    # delivery id is unique per route, so an unscoped caller may search every served ledger (a
    # parked profile's retained store is not served: reading it could fail every other profile's).
    scoped = active_authority(runner)
    candidates = [scoped] if scoped is not None else serving_authorities(runner)
    # Only the signed ingress admission carries the destination; later automation rows
    # (process/watch completions) on the same chat share its source but never compete.
    payloads = [payload for authority in candidates
                for payload in authority_store(authority).admissions.webhook_ingress_payloads(chat_id=chat_id)]
    if len(payloads) != 1:
        raise AuthorityRefusal('not_found')
    payload = payloads[0]
    envelope = payload['native_text_v1']
    event = restore_native(payload, runner)
    _validate_native(runner, event, envelope.get('provenance'))
    if runner._adapter_for_source(event.source) is not adapter:
        raise AuthorityRefusal('permission_denied')
    if envelope.get('webhook_route') != route_digest(adapter, chat_id):
        raise AuthorityRefusal('admission_conflict')
    return validate_destination(envelope.get('webhook_delivery'))

"""Fresh local routes owned by the authenticated gateway, not by a viewer.

Source and supported launch settings are frozen per route, never process env.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import SessionSource
from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL, SessionRef
from gateway.session_live_listing import running_turn_started_at
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


class LocalSessionAdapter(BasePlatformAdapter):
    """Delivery stays in the canonical event stream; no second local transport."""

    # ``send`` acknowledges without delivering: its result is no evidence that anyone saw a prompt
    # (``session_pending_controls`` logs whether an attached app took it).
    ACKS_WITHOUT_DELIVERY = True

    def __init__(self, authority):
        super().__init__(PlatformConfig(enabled=True), Platform.LOCAL)
        self.authority = authority
        # Built outside ``_create_adapter``: without its runner a push wake skips the authority FIFO
        # and falls to a message handler this adapter never has (``deliver_wake``).
        self.gateway_runner = getattr(authority, 'runner', None)
        self.sources = {}
        self.policies = {}

    @staticmethod
    def _source_key(source):
        # A conversation its chat moved past keeps the chat's id, which every other one of that chat
        # shares: its own key names it (gateway/session_detached.py).
        from gateway.session_detached import detached_route_of
        return detached_route_of(source) or source.chat_id

    def authorize_source(self, source):
        from gateway.session_detached import detached_route_of, detached_session_id
        saved = self.sources.get(self._source_key(source))
        if saved is None:
            return False
        original, identity = saved
        route = detached_route_of(source)
        live = self.authority.sessions.get(detached_session_id(route) if route is not None else source.chat_id)
        return (source is original and self._identity(source) == identity
                and live is not None and live.source is source)

    @staticmethod
    def _identity(source):
        return source.platform, source.chat_id, source.user_id, source.profile, source.chat_type

    def register_source(self, source):
        self.sources[self._source_key(source)] = source, self._identity(source)

    def kept_source(self, source):
        """The object this route was admitted with when *source* is that same source: a closed
        conversation retired from memory comes back with it, so the results its background work
        still holds pass ``authorize_source`` (an identity check)."""
        saved = self.sources.get(self._source_key(source))
        return saved[0] if saved is not None and saved[0].to_dict() == source.to_dict() else source

    def forget(self, source, route):
        """A deleted conversation's admission source, frozen policy and post-delivery slot (a local
        route names one conversation; a detached copy keeps only its own key, its chat's stays)."""
        key = self._source_key(source)
        if self.sources.get(key, (None,))[0] is source:
            del self.sources[key]
        if key == source.chat_id and source.platform == Platform.LOCAL:
            self.policies.pop(key, None)
            self._post_delivery_callbacks.pop(route, None)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        self.sources.clear()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        # TurnRunner already publishes model/tool deltas and settlement exactly once.
        return SendResult(success=True, message_id=uuid.uuid4().hex)

    async def edit_message(self, chat_id, message_id, content, *, finalize=False):
        return SendResult(success=True, message_id=message_id)

    async def _record_delivery_obligation(self, *args, **kwargs):
        # No platform ACK to lose: viewers replay the durable transcript. A ledger row would only
        # park a raw copy of the reply in state.db that no redelivery can ever use.
        return None

    async def send_typing(self, chat_id, metadata=None):
        return None

    async def get_chat_info(self, chat_id):
        return {'id': chat_id, 'type': 'dm'}

    async def send_exec_approval(self, **kwargs):
        # The existing callback owns registration in PendingControls. An ACK here
        # selects that rendering path without a plaintext fallback or a second waiter.
        return SendResult(success=True, message_id=uuid.uuid4().hex)

    async def send_clarify(self, chat_id, question, choices, clarify_id, session_key, metadata=None):
        error = self._unanswerable_clarify(chat_id)
        if error is not None:
            # Acknowledging this question would park the turn on an answer nobody can submit.
            # A structured decline releases the wait at once and skips the plain-text re-ask
            # (an ordinary failure would fall back to a send() that ACKs, and the turn would
            # wait the whole clarify timeout).
            from gateway.relay.egress import EGRESS_DECLINE_CODE
            return SendResult(success=False, error=error, error_kind='forbidden',
                              raw_response={'success': False, 'code': EGRESS_DECLINE_CODE, 'error': error})
        # Local sessions keep the base prompt: a choice question also captures typed text.
        return await super().send_clarify(chat_id, question, choices, clarify_id, session_key, metadata)

    def _unanswerable_clarify(self, chat_id):
        """Why no one can answer a question asked in this chat now, or None to ask it.

        Hosted rooms (controls expose approvals only) and forwarded A2A conversations (the
        author is a remote peer with no prompt surface) never have an answering viewer. Any
        other chat can be answered by an attached viewer holding ``session:respond``; with none
        attached, a producer turn (Bot Chat DM, plugin/heartbeat injection) declines, while a
        viewer's own turn keeps waiting so its author can re-attach and answer."""
        policy = self.policies.get(chat_id)
        if policy is None:
            return None
        from gateway.session_a2a import is_forward_policy
        if policy.source == 'bot_room':
            return 'Clarification is unavailable in hosted rooms'
        if is_forward_policy(policy):
            return 'Clarification is unavailable to a forwarded peer'
        live = self.authority.sessions.get(chat_id)
        if live is None:
            return None
        with live.event_stream.lock:
            if any('session:respond' in member.capabilities for member in live.subscribers.values()):
                return None
        started = next((row for row in authority_persistence(self.authority).admissions.list(session_id=chat_id)
                        if row.status == 'started'), None)
        if started is not None and 'local_automation_v1' in started.payload:
            return 'Clarification is unavailable: no viewer can answer this chat'
        return None


def forget_live_session(authority, session_id, live):
    """What the local adapter and the authority keyed by a deleted live session."""
    authority.launch_sources.pop(session_id, None)
    if live.source is None or live.source.platform != Platform.LOCAL:
        return
    from gateway.session_local_recovery import local_adapter_map
    local = local_adapter_map(authority).get(Platform.LOCAL)
    if local is not None:
        local.forget(live.source, live.route)


def authorize_local_source(runner, source):
    """None for legacy/nonlocal routes and history mounts; registered local adapters fail closed."""
    if source is None or source.platform != Platform.LOCAL:
        return None
    # A forged profile must not miss this adapter and fall into a messaging
    # allow-all policy. Local source identity is owned by this authority alone.
    from gateway.session_authorities import all_authorities
    owners = all_authorities(runner)
    adapter = runner._adapters_for_profile(source.profile).get(Platform.LOCAL)
    if not isinstance(adapter, LocalSessionAdapter):
        # A LOCAL source naming a profile this runtime does not serve must fail closed rather
        # than fall into a messaging allow-all policy; legacy runners (no authority) stay None.
        return False if owners else None
    # The adapter's authority must be one THIS runtime owns (the launch authority or a served
    # secondary's), never a stale/foreign object that happens to carry a LOCAL adapter.
    if not any(adapter.authority is owner for owner in owners):
        return False
    return adapter.authorize_source(source)


_PLATFORM_LABELS = {'api_server': 'api'}


class OwnedElsewhereRefusal(AuthorityRefusal):
    """A write on a session another surface owns. ``platform`` is the messaging app's bare token, so a
    client can say it in its user's language; never the chat's name or id. None for a non-chat session."""

    def __init__(self, source, shown):
        from gateway.config import PLATFORMS_WITHOUT_MESSAGING_INGRESS
        super().__init__('unsupported_command', field='session_source',
                         detail=_nonlocal_owner_detail(source, shown))
        platform = getattr(getattr(source, 'platform', None), 'value', None)
        self.platform = None if platform in PLATFORMS_WITHOUT_MESSAGING_INGRESS else platform


def _nonlocal_owner_detail(source, shown):
    """Where a refused write actually runs: a messaging chat, or a non-chat session."""
    from gateway.config import PLATFORMS_WITHOUT_MESSAGING_INGRESS
    platform = getattr(getattr(source, 'platform', None), 'value', None)
    label = _PLATFORM_LABELS.get(platform, platform)
    if platform and platform not in PLATFORMS_WITHOUT_MESSAGING_INGRESS:
        where = f'the {label} chat that owns this session'
    elif label:
        where = f'the {label} session'
    else:
        where = 'the session that owns this conversation'
    return f'{shown} runs in {where}, not from this viewer'


def refuse_unless_local_command(runner, source, *, command='', label=None):
    """Refuse a write on a nonlocal route, or fail closed when the source is not local.

    ``authorize_local_source`` answers True for this runtime's local sessions, False for a
    LOCAL source naming a profile this runtime does not serve, and None for messaging and
    other nonlocal routes. A missing source, or a LOCAL source on a runtime with no
    authorities, fails closed. Callers admit reviewed reads before reaching this helper.
    """
    verdict = authorize_local_source(runner, source)
    if verdict is True:
        return
    if (verdict is False or source is None
            or getattr(source, 'platform', None) == Platform.LOCAL):
        raise AuthorityRefusal('permission_denied')
    if label:
        shown = label
    elif (command := (command or '').strip()):
        shown = command if command.split()[0].startswith('/') else f'/{command}'
    else:
        shown = 'This command'
    raise OwnedElsewhereRefusal(source, shown)


def _bypass_policy(params, *, private_secrets, client_local=False):
    """Frozen snapshot for --safe-mode / --ignore-user-config: code defaults plus the explicit
    launch options. The profile's config.yaml/.env never shape or block the session, however malformed,
    and are not opened, except that a URL typed without a provider looks for a stored key that is at
    home there; there is no default model to inherit, so one must be explicit."""
    import copy
    from gateway.session_policy import build_policy
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    if not params.get('model'):
        raise AuthorityRefusal('invalid_params', field='model',
                               detail='a bypass launch has no profile to inherit a model from')
    defaults = copy.deepcopy(DEFAULT_CONFIG)
    if not isinstance(defaults.get('model'), dict):  # code default is the empty string
        defaults['model'] = {}
    # Whose key a typed URL gets is decided as for any launch, over this chat's own (empty) config: unmarked, its
    # worker found no key for the URL and looked for a provider itself, so the chat went to some other vendor.
    from gateway.session_local_route import typed_url_route
    from gateway.session_policy import TYPED_ENDPOINT, _without_auto_pick
    provider = None
    if params.get('base_url') and 'provider' not in _without_auto_pick(params):
        with profile_env_scope():
            mark, provider = typed_url_route(params, defaults)
        defaults |= {TYPED_ENDPOINT: mark} if mark else {}
    return build_policy(params, defaults, private_secrets=private_secrets, profile_terminal=False,
                        client_local=client_local, inferred_provider=provider)


def load_profile_config(home=None):
    """The profile's effective config.yaml for a NEW session's policy, ``${VAR}`` refs expanded against
    the profile's CURRENT ``.env`` (the source tool env refreshes from), not the env this daemon
    started with: a single-profile owner binds no secret scope and never reloads ``.env`` for local
    turns. A bound scope (a served profile's owner scope) already is that source and is kept; a miss
    on the launch profile still falls to the process env (systemd / ``op run`` injection)."""
    from pathlib import Path
    from gateway.run import _load_gateway_config
    with profile_env_scope(home):
        return _load_gateway_config(*(() if home is None else (Path(home) / 'config.yaml',)))


@contextmanager
def profile_env_scope(home=None):
    """Bind the profile's current ``.env`` (see ``load_profile_config``) unless a scope is bound."""
    from pathlib import Path
    from agent.secret_scope import build_profile_secret_scope, current_secret_scope, reset_secret_scope, set_secret_scope
    from gateway.run import _gateway_config_home
    if current_secret_scope() is not None:
        yield
        return
    home = Path(home) if home is not None else _gateway_config_home()  # default: the active gateway home
    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(token)


def project_plugins_warning(policy):
    """The plain notice for a session whose client opted into project plugins (its forwarded
    ``HERMES_ENABLE_PROJECT_PLUGINS``) in a folder that has some: the gateway never loads them."""
    from pathlib import Path
    from utils import is_truthy_value
    # The client's folder is a path on this host only for a client the gateway proved local.
    env = policy.client_env() if policy is not None and not policy.client_env_remote else None
    folder = Path(policy.cwd) / '.hermes' / 'plugins' if env else None
    if not env or not is_truthy_value(env.get('HERMES_ENABLE_PROJECT_PLUGINS')) or not folder.is_dir():
        return None
    try:
        if not any(folder.iterdir()):
            return None
    except OSError:  # an unlistable folder skips the optional notice, never the session
        return None
    return (f'project plugins in {folder} are not loaded: the gateway that runs Hermes sessions does not '
            'load ./.hermes/plugins, so HERMES_ENABLE_PROJECT_PLUGINS has no effect here.')


def create_local_session(authority, actor, params, *, trusted_policy=None, trusted_secrets=None, skills_prompt=None,
                         client_local=False):
    """Stage, commit and publish a local session inline (synchronous callers)."""
    from gateway.session_local_recovery import restore_local_session
    staged = stage_local_session(authority, actor, params, trusted_policy=trusted_policy,
                                 trusted_secrets=trusted_secrets, skills_prompt=skills_prompt,
                                 client_local=client_local)
    if isinstance(staged, dict):
        commit_local_session(authority_persistence(authority), epoch=authority.epoch, receipt=staged)
        staged = restore_local_session(authority, staged['session_id'])
    return staged


def commit_local_session(store, *, epoch, receipt, owner=None):
    """Reserve the row, route and immutable policy of a staged creation *receipt* together on *store*, before
    publication. A staged receipt's ``on_create`` (owner memory, never stored) reads before the write, is held
    before the row is visible, so no reader lazy-loads around it, and stays only when this write created the
    session: an exact retry, a refused or a losing attempt withdraws its own snapshot. *owner* is the owner rule a
    legacy adoption's arm reads the old row by."""
    from gateway.session_policy import created_surface
    from persistence.authority.bindings import NewSessionBinding
    on_create = getattr(receipt, 'on_create', None)
    if on_create is not None:
        on_create.read()  # its file read: in the caller's thread, outside the write transaction
    binding = NewSessionBinding(
        profile_id=receipt['profile_id'], principal_id=receipt['principal_id'], request_id=receipt['request_id'],
        session_id=receipt['session_id'], route=receipt['route'], entry=receipt['entry'], policy=receipt['policy'],
        created_source=created_surface(receipt['policy']['source']), legacy_session_id=receipt.get('legacy_session_id'),
        lineage=tuple(receipt['lineage']) if 'lineage' in receipt else None)
    if on_create is not None:
        on_create.hold()
    try:
        reserved = store.bindings.reserve(epoch=epoch, binding=binding,
                                          client_request=getattr(receipt, 'client_request', None), owner=owner)
    except BaseException:
        if on_create is not None:
            on_create.withdraw()  # only this attempt's own snapshot, never another winner's
        raise
    if on_create is not None and reserved.created:
        on_create.publish()
    elif on_create is not None:
        on_create.withdraw()


def staged_creation_follows(authority, actor, request_id):
    """Whether a retry of *request_id* may ask to follow the profile.

    True when nothing is staged under that identity, or the staged request already follows.
    False only when an older build committed the session without ``follow_profile_config`` and
    stopped before its title. The next attempt reuses the identity, and a different request is
    refused for good. The retry then carries the frozen request.
    """
    if not isinstance(request_id, str) or not request_id:
        return True
    from persistence.authority.bindings import local_session_id
    store = authority_persistence(authority)
    sid = local_session_id(authority.profile_id, actor.subject, request_id)
    if store.sessions.get(sid) is None:
        return True
    try:
        request = json.loads(store.bindings.receipt(sid).policy['request_json'])
    except (KeyError, TypeError, ValueError, AuthorityRefusal):
        return True
    return isinstance(request, dict) and request.get('follow_profile_config') is True


def staged_creation_source(authority, actor, request_id, default):
    """The creation label a retry of *request_id* must carry: the one already staged under that
    identity (an older build committed the session and stopped before its title), else *default*.
    A different label would be a different request, refused for good."""
    from persistence.authority.bindings import local_session_id
    store = authority_persistence(authority)
    sid = local_session_id(authority.profile_id, actor.subject, request_id)
    if store.sessions.get(sid) is None:
        return default
    try:
        request = json.loads(store.bindings.receipt(sid).policy['request_json'])
    except (KeyError, TypeError, ValueError, AuthorityRefusal):
        return default
    source = request.get('source', 'cli') if isinstance(request, dict) else default
    return source if isinstance(source, str) else default


@dataclass(frozen=True)
class PreparedRetry:
    """An exact retry's session, read in a worker (``_begin_staging(publish=False)``). The caller's owner
    loop publishes it (``publish_local_session``) in its own step: publication writes the authority's
    memory and the route."""
    sid: str
    prepared: tuple


def _retry_session(authority, sid, publish):
    """The session an exact retry resolved, by id. ``publish=False``: ``PreparedRetry`` instead, so the
    caller's owner loop publishes it after its await; the receipt's compression catch-up is left due
    (``_CatchUpPending``) for that caller to commit in a worker."""
    from gateway.session_local_recovery import prepare_local_session, restore_local_session
    if not publish:
        return PreparedRetry(sid, prepare_local_session(authority, sid, catch_up=False))
    return restore_local_session(authority, sid)


async def stage_client_session(authority, actor, params, **launch):
    """``stage_local_session`` for the RPC: the reads (the profile's config, the store) and the editor's
    MCP servers run in a worker thread. They take minutes when slow, and a loop held that long stalls every
    chat until its watchdog exits the gateway. ``finish(policy)`` fills the authority's in-memory tables
    and runs here, and so does an exact retry's publication: its receipt is read in the worker, and a
    compression catch-up that receipt has due is committed in a tracked worker before it is read again."""
    from gateway.session_local_adoption import adopt_before_restore
    from gateway.session_local_mcp import PRIVATE_KEY, attach_editor_mcp, rebind_editor_mcp
    from gateway.session_local_recovery import _CatchUpPending, prepare_local_session, publish_local_session
    try:
        begun = await asyncio.to_thread(_begin_staging, authority, actor, params, publish=False, **launch)
    except _CatchUpPending:
        from persistence.authority.bindings import local_session_id
        sid = local_session_id(authority.profile_id, actor.subject, params['request_id'])
        await adopt_before_restore(authority, sid)
        again = await asyncio.to_thread(prepare_local_session, authority, sid, catch_up=False)
        return publish_local_session(authority, sid, again)
    if isinstance(begun, PreparedRetry):
        return publish_local_session(authority, begun.sid, begun.prepared)
    sid, policy, private_secrets, finish = begun
    if servers := private_secrets.pop(PRIVATE_KEY, None):
        policy, _ = await asyncio.to_thread(rebind_editor_mcp, authority, sid, policy, servers)
        authority._require_admission_open()  # a stop or a profile's retirement may have begun meanwhile
        attach_editor_mcp(authority, policy, servers)
    return finish(policy)


def stage_local_session(authority, actor, params, **launch):
    """Everything before the creation commit: the existing session's ref on an exact retry, else the
    receipt ``commit_local_session`` writes (the async RPC commits it off the owner loop). Starting an
    editor's MCP servers blocks here (``stage_client_session`` does not)."""
    begun = _begin_staging(authority, actor, params, **launch)
    if isinstance(begun, SessionRef):
        return begun
    _sid, policy, _private_secrets, finish = begun
    return finish(policy)


def _begin_staging(authority, actor, params, *, trusted_policy=None, trusted_secrets=None, skills_prompt=None,
                   client_local=False, desktop_local=False, publish=True):
    """The existing session's ref on an exact retry, else ``(sid, policy, private_secrets, finish)`` where
    ``finish(policy)`` is the receipt.
    ``publish``: publish the session an exact retry resolved here. ``False`` (a caller staging in a worker)
    returns it as ``PreparedRetry`` instead, so the owner loop publishes it after the await.
    ``client_local``: the gateway's own proof that the client is on this host (its connection redeemed a
    ticket minted over the private control socket), never a value the client sends. ``desktop_local``:
    that client is also the Desktop app (``process_identity.local_desktop_client``); a Desktop chat
    records it so its turns run as work for the local Desktop (``session_policy.local_desktop_turn``)."""
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:create' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from gateway.session_policy import build_policy, BYPASS_FIELDS, FOLLOW_ADOPTED, LOCAL_DESKTOP_CHAT
    from gateway.run import _resolve_gateway_model
    from dataclasses import replace
    private_secrets = dict(trusted_secrets or {})
    client_key = params.get('api_key')  # the client's own; an alias's key is the owner's expansion
    if trusted_policy is not None:
        policy = trusted_policy
    elif any(params.get(name) is True for name in BYPASS_FIELDS):
        policy = _bypass_policy(params, private_secrets=private_secrets, client_local=client_local)
    else:
        from gateway.session_local_route import launch_default_model, launch_marks, resolve_launch_route
        raw_model, sent = params.get('model'), params
        with profile_env_scope():  # an alias's ``key_env`` / ``${VAR}`` key reads the same .env
            config = load_profile_config()
            params = resolve_launch_route(params, config)
            marks, inferred = launch_marks(sent, params, config)
        # A client's session.create is the one caller whose named folder may select the coding posture.
        policy = build_policy(params, config, private_secrets=private_secrets, workspace_posture=True,
                              client_local=client_local, inferred_provider=inferred)
        if params is not sent:  # resolved, even to a model of the alias's own name
            # Owner-stamped provenance (not create fields): a remote client cannot re-resolve the typed
            # `-m` alias against its own home, so resume and an exact retry compare a repeat against the
            # name, and ``route_derived`` names the fields the route (not the client) filled.
            import json
            derived = sorted(key for key in ('provider', 'base_url') if key in params and key not in sent)
            policy = replace(policy, request_json=json.dumps(
                {**json.loads(policy.request_json), 'model_requested': raw_model, 'route_derived': derived},
                sort_keys=True))
        marks |= {LOCAL_DESKTOP_CHAT: True} if desktop_local and policy.source == 'gui' else {}
        if policy.model is None:
            from hermes_cli.anon_auth import GUEST_MODEL
            # Owner-filled like the profile default, so the client's request (and its exact retry) stays as sent.
            entry_model = launch_default_model(params, config, policy)
            policy = replace(policy, model=entry_model or _resolve_gateway_model(policy.config()) or None)
            if not entry_model and policy.model == GUEST_MODEL:
                # Follows its profile until it leaves the trial, once (``leave_trial``).
                marks[FOLLOW_ADOPTED] = True
        if marks:
            import json
            policy = replace(policy, config_json=json.dumps({**json.loads(policy.config_json), **marks}))
    request_id = params.get('request_id', uuid.uuid4().hex)
    if not isinstance(request_id, str) or not request_id or len(request_id) > 256:
        raise AuthorityRefusal('invalid_params', field='request_id',
                               detail='must be a non-empty string of at most 256 characters')
    from persistence.authority.bindings import local_session_id
    authority._require_admission_open()
    sid = local_session_id(authority.profile_id, actor.subject, request_id)
    from gateway.session_policy import restore_policy, launch_key
    store = authority_persistence(authority)
    if store.sessions.get(sid) is not None:
        saved = store.bindings.receipt(sid)
        original = restore_policy(saved.policy)
        from session_rules.local_create import refused_retry_detail, same_create_retry
        if not same_create_retry(saved.policy, policy.request_json, params):
            # The client's only clue, and what the gateway's refusal log carries (#167404).
            raise AuthorityRefusal('invalid_params', field='request_id',
                                   detail=refused_retry_detail(saved.policy, policy.request_json, params))
        import hmac
        import json
        if 'model_requested' in json.loads(original.request_json):
            # An owner-resolved alias: its key came from the profile (a `.env` rotation is not a changed
            # request) and the client sent none, so one it sends now is a different request.
            if client_key is not None:
                raise AuthorityRefusal('admission_conflict')
        elif original.credential_ref is not None or params.get('api_key') is not None:
            key = launch_key(authority, original)
            if key is None or not hmac.compare_digest(key, params.get('api_key') or ''):
                raise AuthorityRefusal('admission_conflict')
        return _retry_session(authority, sid, publish)
    if params.get('project_id'):
        from hermes_cli.projects_db import is_active_project_id
        if not is_active_project_id(store.scope.profile_dir, params['project_id']):
            raise AuthorityRefusal('invalid_project', field='project_id',
                                   detail=f"unknown or archived project: {params['project_id']}")
    from gateway.session_policy import launch_skills
    if launch_skills(params) and skills_prompt is None:
        # `-s` is rendered off-loop by the RPC handler (render_launch_skills); a caller that
        # skipped it must not mint a session silently missing its preload.
        raise AuthorityRefusal('invalid_params', field='skills',
                               detail='the caller must render -s skills before minting the session')
    policy = replace(policy, skills_prompt=skills_prompt)
    if warning := project_plugins_warning(policy):
        logger.warning('session %s: %s', sid, warning)
    finish = partial(_finish_staging, authority, actor, params, sid, request_id, private_secrets, client_key)
    return sid, policy, private_secrets, finish


def _finish_staging(authority, actor, params, sid, request_id, private_secrets, client_key, policy):
    """The receipt of a new session whose *policy* is settled. Fills the authority's in-memory tables: loop only."""
    from dataclasses import asdict
    from gateway.session import SessionEntry
    from gateway.session_lifecycle import _now
    from gateway.session_policy import bind_launch_key
    client_request = {k: params[k] for k in ('client_env',) if k in params}
    policy = bind_launch_key(authority, sid, policy, params.get("api_key"), config_secrets=private_secrets,
                             owner_key=client_key is None,  # an overlapping exact retry takes the held one
                             client_request=client_request)
    from gateway.session_local_recovery import local_source
    source = local_source(authority, sid, actor.subject)
    route = authority.runner.session_store._generate_session_key(source)
    # Same clock as every other routing entry: the recovery sweeps compare against a
    # naive cutoff, and one aware entry aborts the whole iteration.
    now = _now()
    entry = SessionEntry(route, sid, now, now, origin=source, platform=Platform.LOCAL)
    # Prefill is read now, at creation (main's CLI: at startup), and held only if this attempt commits.
    from gateway.session_worker_construct import stage_session_prefill
    staged = stage_session_prefill(authority, policy, {
        'profile_id': authority.profile_id, 'principal_id': actor.subject, 'request_id': request_id,
        'session_id': sid, 'route': route, 'entry': entry.to_dict(), 'policy': asdict(policy)})
    # Owner memory, never stored: an overlapping create's commit judges this request's own map by the
    # winner's committed rules, as a sequential retry is.
    staged.client_request = client_request
    return staged


def publish_local_policy(authority, session_id, *, evict=True):
    from gateway.session_policy import restore_policy
    live = authority.sessions[session_id]
    from gateway.session_local_recovery import local_adapter_map
    adapter = local_adapter_map(authority)[Platform.LOCAL]
    adapter.policies[live.source.chat_id] = restore_policy(authority_persistence(authority).bindings.receipt(session_id).policy)
    if evict:
        authority.runner._evict_cached_agent(live.route)


def _lazy_model(authority, policy):
    """The model a not-yet-built session will run: with no provider pinned, the free tier's agent
    build pins ``nous/welcome`` even for a bare launch model (``pin_model_for_route``)."""
    if policy is None:
        return None
    from hermes_cli.runtime_provider import nous_welcome_selected, uses_local_endpoint
    config, model = policy.effective(authority, secrets=False)
    route = config.get('model') or {}
    provider = str(route.get('provider') or '').strip().lower()
    if json.loads(policy.request_json).get('base_url') or uses_local_endpoint(route) or provider not in {'', 'auto', 'nous'}:
        return model
    from gateway.session_authorities import owner_scope
    from hermes_cli.anon_auth import GUEST_MODEL
    with owner_scope(authority):
        welcome = nous_welcome_selected(model, auto=provider != 'nous')
        return GUEST_MODEL if welcome else model


def _resolved_provider_identity(provider, requested_provider, base_url, model, *, config=None):
    name = str(provider or '').strip()
    if not name or name.lower() == 'auto':
        return ''
    if name.lower() != 'custom':
        return name
    from hermes_cli.runtime_provider_custom import session_provider_identity
    return session_provider_identity(name, requested_provider, base_url, model, config=config)


def _session_provider(authority, agent, policy):
    from gateway.session_authorities import owner_scope
    scope = owner_scope(authority) if authority is not None and hasattr(authority, 'profile_id') else nullcontext()
    if agent is not None:
        from agent.voice_turn_route import next_turn_view
        view = next_turn_view(agent)
        config = policy.config(authority, secrets=False) if policy is not None and authority is not None else None
        with scope:
            return _resolved_provider_identity(
                getattr(view, 'provider', None), getattr(view, 'requested_provider', None),
                getattr(view, 'base_url', None), getattr(view, 'model', None), config=config,
            )
    if policy is None:
        return ''
    effective, next_model = policy.effective(authority, secrets=False)
    route = effective.get('model') or {}
    with scope:
        return _resolved_provider_identity(
            route.get('provider'), None, route.get('base_url'), next_model, config=effective,
        )


def publish_local_session_info(authority, ref, payload=None, *, live=None):
    # Stamp idle session.info at publish time rather than inside local_session_info so
    # CanonicalSnapshotInfo (extra='forbid') stays valid on session.create/resume.
    target = authority.sessions[ref.session_id] if live is None else live
    handle_fn = getattr(authority, '_handle', None)
    stream = target.event_stream
    read_then_lock = getattr(stream, 'read_then_lock', None)
    if callable(handle_fn) and callable(read_then_lock):
        from gateway.session_events import Overtaken

        def read_snapshot():
            frame = dict(local_session_info(authority, ref) if payload is None else payload)
            return frame, handle_fn(ref)

        def publish(snapshot):
            frame, handle = snapshot
            frame.setdefault('execution_generation', handle.execution_generation)
            frame.setdefault('revision', handle.revision)
            return stream.publish(ref.session_id, frame, event_type='session.info')

        try:
            return read_then_lock(read_snapshot, publish)
        except Overtaken:
            # Already-committed caller mutations (e.g. service_tier_config) must not fail, and we
            # must never emit an unfenced stale revision: schedule a coalesced fresh publish instead.
            import logging
            logging.getLogger(__name__).warning(
                'publish_local_session_info overtaken by durable frames for %s; scheduling fresh publish',
                ref.session_id)
            schedule_retry = getattr(authority, '_schedule_pending_retry', None)
            if callable(schedule_retry):
                schedule_retry(target, ref, include_local_info=True)
            return None
    info = dict(local_session_info(authority, ref) if payload is None else payload)
    if callable(handle_fn):
        handle = handle_fn(ref)  # reads storage: before stream.lock (persistence.core.io_guard)
        info.setdefault('execution_generation', handle.execution_generation)
        info.setdefault('revision', handle.revision)
    lock = getattr(stream, 'lock', None)
    with lock if lock is not None else nullcontext():
        return stream.publish(ref.session_id, info, event_type='session.info')


def _resolve_session_effort_fields(
    authority, live, agent, policy, *, model=None, reasoning_override=None, tier_override=None,
):
    """Route-resolved effort/tier fields shared by ``local_session_info`` and ``service_tier_fast``.

    Handles cold messaging chats via ``messaging_route_info``, warm agents via
    ``next_turn_view`` (yielding to ``policy.effective`` when ``follows_profile`` is set and an
    explicit ``tier_override`` is evaluated), and lazy LOCAL policies via ``policy.effective``.
    """
    if (agent is None and policy is None and live.source is not None
            and live.source.platform != Platform.LOCAL):
        if getattr(authority.runner, '_channel_override_for', None) is None:
            return {}
        from gateway.session_messaging_picks import messaging_route_info
        return messaging_route_info(authority.runner, live)
    use_agent = agent is not None and not (tier_override is not None and policy is not None and policy.follows_profile)
    if use_agent:
        from agent.voice_turn_route import next_turn_view
        view = next_turn_view(agent)
        config = None if tier_override is not None else getattr(view, 'reasoning_config', None)
        tier = (tier_override if tier_override is not None else getattr(view, 'service_tier', None)) or ''
        resolved_model = model or getattr(agent, 'model', None)
        provider = getattr(view, 'provider', None)
        base_url = getattr(view, 'base_url', None)
        api_mode = getattr(view, 'api_mode', None)
    elif policy is not None:
        from agent.fast_mode import parse_service_tier
        from hermes_constants import resolve_reasoning_config
        effective, next_model = policy.effective(authority, secrets=False)
        route = effective.get('model') or {}
        config = (None if tier_override is not None
                  else reasoning_override if reasoning_override is not None
                  else resolve_reasoning_config(effective, next_model or ''))
        tier = (tier_override if tier_override is not None
                else parse_service_tier((effective.get('agent') or {}).get('service_tier')) or '')
        resolved_model = model or next_model
        provider, base_url, api_mode = route.get('provider'), route.get('base_url'), route.get('api_mode')
    else:
        return {}
    if tier_override is not None and not resolved_model:
        return {}
    return effort_fields(config, tier, resolved_model, provider, base_url, api_mode)


def effort_fields(config, tier, model, provider, base_url, api_mode=None):
    """Session-info ``reasoning_effort`` / ``_wire`` / ``service_tier`` / ``fast`` for one resolved route."""
    from agent.fast_mode import STATIC_TIERS
    from agent.reasoning_effort import session_effort_wire
    from hermes_cli.models import resolve_fast_mode_overrides
    tier = tier or ''
    effort = ''
    if isinstance(config, dict):
        effort = 'none' if config.get('enabled') is False else str(config.get('effort') or '')
    wire = session_effort_wire(effort, provider, model, api_mode, base_url)
    try:
        fast = tier in STATIC_TIERS and resolve_fast_mode_overrides(
            model, provider=provider or None, base_url=base_url or None, tier=tier) is not None
    except Exception:  # health: allow BLE001 -- main's _fast_tier_applies gate: unknown means not Fast
        fast = False
    return {'reasoning_effort': effort, 'reasoning_effort_wire': wire, 'service_tier': tier, 'fast': fast}


def service_tier_fast(authority, ref, tier: str) -> bool:
    """Whether ``tier`` activates fast mode on ``ref``'s effective route."""
    from agent.fast_mode import STATIC_TIERS
    if tier not in STATIC_TIERS:
        return False
    from gateway.session_policy import policy_for_source
    live = authority.sessions[ref.session_id]
    has_agent_lookup = (getattr(authority.runner, '_resident_agent_for', None) is not None
                        or getattr(authority.runner, '_cached_agent_for', None) is not None)
    agent = authority.agent(ref) if has_agent_lookup else None
    policy = policy_for_source(authority.runner, live.source)
    return bool(_resolve_session_effort_fields(authority, live, agent, policy, tier_override=tier).get('fast'))


def local_session_info(authority, ref):
    live = authority.sessions[ref.session_id]
    agent = authority.agent(ref)
    from gateway.session_authorities import served_profile_name
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, live.source)
    if live.source is None:  # a history mount: what its stored row says
        source = authority_persistence(authority).sessions.get(ref.session_id).source
    else:
        source = policy.source if policy else live.source.platform.value
    from agent.voice_turn_route import next_turn_view
    info = {'source': source,
            'model': (getattr(next_turn_view(agent), 'model', policy.current_model(authority) if policy else None) if agent is not None
                      else _lazy_model(authority, policy)),
            'provider': _session_provider(authority, agent, policy),
            'lazy': agent is None,
            'profile_id': authority.profile_id, 'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL,
            # Main's TUI labels a named profile's composer (``alpha ❯``) from this field.
            'profile_name': served_profile_name(authority.profile_id),
            **({'cwd': policy.cwd} if policy else {}),
            # The backend this session's frozen terminal policy runs on, not the gateway's own: clients
            # gate host workspace features (Files, Git) on ``local``.
            **({'terminal_backend': str(json.loads(policy.terminal_json).get('TERMINAL_ENV') or '').strip().lower()
                or 'local'} if policy else {}),
            # An ACP session's edit approval policy: every attached surface reads the same one.
            **({'edit_approval_policy': policy.edit_approval_policy} if policy and policy.source == 'acp' else {})}
    peek = getattr(authority.runner, '_peek_session_state', None)
    state = peek(live.route) if peek is not None else None
    override = state.conversation.reasoning_override if state is not None else None  # a typed /reasoning
    info.update(_resolve_session_effort_fields(
        authority, live, agent, policy, model=info['model'], reasoning_override=override,
    ))
    from gateway.session_state import SERVICE_TIER_UNSET
    pin = state.conversation.service_tier_override if state is not None else SERVICE_TIER_UNSET
    if pin is not SERVICE_TIER_UNSET:  # a session /fast is the next turn's tier, over the agent's or policy's
        info.update(service_tier=pin or '', fast=service_tier_fast(authority, ref, pin or ''))
    if policy:
        # The creation request the route was frozen with (secrets already extracted), so a
        # resuming client can tell "same flags again" from a real override attempt.
        info['launch_request'] = json.loads(policy.request_json)
        from gateway.session_client import policy_client
        if (client := policy_client(policy)) is not None:  # only a client that named itself
            info['client'] = client
        from agent.session_client_env import NOT_LOCAL_WARNING
        # Session-start notices main's TUI already renders as ``config_warning``.
        notices = [project_plugins_warning(policy), NOT_LOCAL_WARNING if policy.client_env_remote else None]
        from hermes_cli.anon_auth import GUEST_MODEL
        requested = info['launch_request'].get('model')
        if info['lazy'] and info['model'] == GUEST_MODEL and requested and requested != GUEST_MODEL:
            from agent.i18n import t
            info['provider'] = 'nous'
            notices.append(t('cli.startup.switching_to_fallback', reason=requested, provider='nous', model=GUEST_MODEL))
        if warning := ' '.join(filter(None, notices)):
            info['config_warning'] = warning
    if live.local_pick is not None:  # messages wait for this model: the composer must not show the previous one
        from hermes_cli.providers import LLAMACPP_PROVIDER_ID
        picked = live.local_pick[0]
        if picked['model'] != 'reset':
            info.update(model=picked['model'], provider=LLAMACPP_PROVIDER_ID)
    info.update(_classic_cli_fields(authority, ref, live, agent, policy))
    # The owning profile's approvals.mode: a profile setting every chat of the profile shows, and the
    # field a re-publish carries when the mode changes (``session_approval_mode``).
    from gateway.session_approval_mode import profile_approval_mode
    info['approval_mode'] = profile_approval_mode(authority)
    if not info.get('provider'):  # unknown (an auto route before its agent builds): '' clears a viewer's
        info.pop('provider', None)
    return info


def _classic_cli_fields(authority, ref, live, agent, policy):
    """What main's HermesCLI read off itself for /status, the status bar and the exit summary: the
    stored title, archived flag, and times, the session's yolo, api_mode, the loaded tool count and a
    masked credential hint (never the key). Lazy sessions report what is known without building an
    agent. ``archived`` is a JSON boolean (``bool(row.get("archived"))``), never SQLite ``1``:
    Desktop's hidden Bot Chat probe uses ``archived === true``."""
    import contextlib
    stored_id, store = ref.session_id, authority_persistence(authority)
    with contextlib.suppress(Exception):
        stored_id = store.bindings.receipt(ref.session_id).entry['session_id'] or stored_id
    row = None
    with contextlib.suppress(Exception):
        row = store.sessions.get(stored_id)
    from gateway.session_approval_mode import session_yolo
    yolo = session_yolo(authority.runner, live.route, policy)
    api_mode = getattr(agent, 'api_mode', None) if agent is not None else None
    if api_mode is None and policy is not None:
        with contextlib.suppress(Exception):
            api_mode = (policy.effective(authority, secrets=False)[0].get('model') or {}).get('api_mode')
    hint = None
    if agent is not None and getattr(agent, 'api_key', None):
        from agent.redact import mask_secret
        hint = mask_secret(str(agent.api_key))
    tools = getattr(agent, 'tools', None) if agent is not None else None
    started = row.started_at if row is not None else None
    return {'title': row.title if row is not None else None, 'started_at': started,
            'last_active_at': (row.last_activity_at if row is not None else None) or started,
            'turn_started_at': running_turn_started_at(authority._pending_rows(ref)), 'yolo': yolo,
            'archived': bool(row.archived) if row is not None else False,
            'api_mode': api_mode or None, 'tool_count': len(tools) if isinstance(tools, list) else None,
            'credential_hint': hint}

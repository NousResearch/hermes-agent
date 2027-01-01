"""Prepared native controls retain their identity across ambiguous RPC replies."""
import json
import uuid
from hermes_cli.gateway_client import COMPRESS_RPC_TIMEOUT, GatewayClientError


# The owner's definitive answers to a ``session.mutate``: it committed nothing and never will for
# this tuple, so the retained identity is dropped and the surface shows the refusal as the answer.
DEFINITIVE_REFUSALS = frozenset({'invalid_params', 'revision_conflict', 'stale_generation', 'session_busy',
                                 'unknown_execution', 'permission_denied', 'model_resolution_failed',
                                 'provider_reauth_required', 'nothing_to_compress', 'unsupported_compress_options',
                                 'compression_failed'})


class PreparedMutations:
    def __init__(self, timeouts=None):
        """``timeouts``: operation -> answer budget (seconds) where this surface's default is too short."""
        self.pending = {}
        self.latest_pick = {}  # (session, setting) -> the newest (operation, payload) that writes it
        # A compression answers after its summary + commit; the default budget would report
        # a timeout while the owner (which shields the mutation) still commits it.
        self.timeouts = {'compress': COMPRESS_RPC_TIMEOUT, **(timeouts or {})}

    async def apply(self, client, session_id, operation, payload, *, confirm=None):
        """``_apply_once``, plus a value pick's retry at fresh fences.

        A model or reasoning pick refused because another write moved the session between its fence
        read and its write (``revision_conflict`` / ``stale_generation``) wrote nothing, and setting the
        same value again is harmless, unlike a CAS edit of shared metadata: re-read the fences and send
        it again, as Desktop and the gateway's own setting commands do. An editor sending its model and
        effort back to back otherwise had the first one refused every time. A pick the user has since replaced
        (low, then high) keeps its refusal, or it would land over the newer one."""
        # Only here, not per attempt: a retry must not drop what a newer control has pending since.
        self.retire(session_id, keep=_key(session_id, operation, payload))
        pick = (operation, payload)
        slots = [(session_id, setting) for setting in _VALUE_PICKS
                 if setting == operation or operation in _VALUE_PICKS and setting in payload]
        self.latest_pick.update(dict.fromkeys(slots, pick))
        for attempt in range(_FENCE_ATTEMPTS):
            try:
                return await self._apply_once(client, session_id, operation, payload, confirm=confirm)
            except GatewayClientError as exc:
                if (operation not in _VALUE_PICKS or str(exc) not in _FENCE_REFUSALS
                        or attempt == _FENCE_ATTEMPTS - 1 or any(self.latest_pick[slot] != pick for slot in slots)):
                    raise

    async def _apply_once(self, client, session_id, operation, payload, *, confirm=None):
        """The owner's answer for this prepared mutation (retained across ambiguous replies).

        A guarded model target answers ``status: confirmation_required`` and writes nothing.
        ``confirm`` (``async (refusal) -> bool``) is the surface's prompt: yes re-sends the same
        retained mutation once with ``payload.confirm`` = the owner's token (under the original
        key, so an ambiguous reply to the confirmed send retries that exact request); no answers
        ``status: cancelled``. Without a prompt (non-interactive) the refusal is an error, and a
        confirmed send refused again (another switch or a turn landed first) is never re-asked.

        ``payload`` may be a function of the snapshot the CAS tuple is read from (a rewind names
        its target row from that same transcript); returning None means "nothing to do" and is
        answered ``status: nothing``. A derived payload is keyed by operation alone, so a lost-reply
        retry re-presents the original target instead of re-deriving one from an already-rewound
        transcript. Metadata edits (``rename``) carry no generation fence, as on Ink/Desktop."""
        key = _key(session_id, operation, payload)
        if key not in self.pending:
            snapshot = await client.rpc('session.resume', session_id=session_id)
            body = payload(snapshot) if callable(payload) else json.loads(key[2])
            if body is None:
                return {'status': 'nothing', 'session_id': session_id, 'operation': operation}
            fence = {} if operation in _METADATA else {'expected_generation': snapshot['execution_generation']}
            self.pending[key] = {'params': dict(session_id=session_id, operation=operation, payload=body,
                request_id=uuid.uuid4().hex, expected_revision=snapshot['revision'], **fence)}
        entry = self.pending[key]
        while 'result' not in entry:
            try:
                budget = {'_timeout': self.timeouts[operation]} if operation in self.timeouts else {}
                entry['result'] = await client.rpc('session.mutate', **budget, **entry['params'])
            except GatewayClientError as exc:
                # A disconnect is not a definitive authority refusal. Preserve
                # the tuple; never refresh its preconditions behind the user.
                if str(exc) in DEFINITIVE_REFUSALS:
                    self._forget(key, entry)
                raise
            refusal = entry['result']
            if refusal.get('status') != 'confirmation_required':
                break
            # The owner wrote nothing (no receipt): the same tuple may be re-sent with the token.
            del entry['result']
            if confirm is None or 'confirm' in entry['params']['payload']:
                self._forget(key, entry)
                raise GatewayClientError(model_refusal_text(refusal, confirmed=confirm is not None))
            try:
                accepted = await confirm(refusal)
            except BaseException:
                self._forget(key, entry)
                raise
            if not accepted:
                self._forget(key, entry)
                return {'status': 'cancelled', 'session_id': session_id, 'operation': operation}
            entry['params'] = {**entry['params'], 'request_id': uuid.uuid4().hex,
                               'payload': {**entry['params']['payload'], 'confirm': refusal['confirm']}}
        return entry['result']

    def _forget(self, key, entry):
        """Drop *entry* unless another control on this session already retired or replaced it: an
        editor's model and effort picks overlap on one ``PreparedMutations``."""
        if self.pending.get(key) is entry:
            del self.pending[key]

    def acknowledge(self, session_id, operation, payload):
        self.pending.pop(_key(session_id, operation, payload), None)

    def retire(self, session_id, *, keep=None):
        """Only a session's very next control may be the retry of an ambiguous one: any other verb
        on the session (a different control, a prompt) retires its retained identities, so a later
        deliberate repeat is new work instead of replaying a stale receipt."""
        for key in [key for key in self.pending if key[0] == session_id and key != keep]:
            del self.pending[key]


_METADATA = frozenset({'rename'})
# Picks whose retry re-applies the same value (Desktop ``retryableFence``); the attempt budget is the
# gateway setting commands' (``gateway/session_setting_commands.py``).
_VALUE_PICKS = frozenset({'model', 'reasoning'})
_FENCE_REFUSALS = frozenset({'revision_conflict', 'stale_generation'})
_FENCE_ATTEMPTS = 3


def _key(session_id, operation, payload):
    return (session_id, operation, None if callable(payload) else json.dumps(payload, sort_keys=True))


def model_refusal_text(refusal, *, confirmed=False):
    """Why a guarded model target was not applied (the owner's guard text first)."""
    reason = ('the session changed before the confirmation landed; run /model again.' if confirmed else
              'this target needs a confirmation; run /model in an interactive session to confirm it.')
    return f"{refusal['confirm_message']}\n\nModel not switched: {reason}"


def confirmation_title(refusal):
    """The one prompt title for the owner's guard warnings (as ``combined_selection_warning``)."""
    warnings = refusal.get('warnings') or []
    return warnings[0]['title'] if len(warnings) == 1 else 'Model Selection Warning'


def compress_payload(arg):
    """Structured ``session.mutate(compress)`` payload from the raw ``/compress`` arguments.

    The shared parser is the one every native surface uses, so ``--preview`` stays a read-only
    flag and ``here [N]`` a boundary instead of becoming a focus topic; ``--aggressive`` has no
    canonical implementation and is refused before anything reaches the authority.
    """
    from agent.compaction.modes.manual import AGGRESSIVE_UNSUPPORTED, parse_compress_args
    request = parse_compress_args(arg)
    if request.aggressive:
        raise GatewayClientError(AGGRESSIVE_UNSUPPORTED)
    payload = {}
    if request.focus_topic:
        payload['focus'] = request.focus_topic
    if request.preview:
        payload['preview'] = True
    if request.partial:
        payload.update(partial=True, keep_last=request.keep_last)
    return payload


def slash_mutation(command, arg):
    name = command.lstrip('/')
    if name == 'model':
        from hermes_cli.model_switch import parse_model_flags_detailed
        parsed = parse_model_flags_detailed(arg)
        if parsed.is_global or parsed.is_once or parsed.force_refresh or not parsed.model_input:
            raise GatewayClientError('unsupported_model_options')
        return name, {'model': parsed.model_input, **(
            {'provider': parsed.explicit_provider} if parsed.explicit_provider else {})}
    if name == 'compress':
        return name, compress_payload(arg)
    if name != 'branch':
        raise GatewayClientError('unsupported_command')
    return name, {'title': arg} if arg else {}

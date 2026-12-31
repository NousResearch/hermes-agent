"""Turn- and dispatch-owned projections of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.
"""
from collections.abc import Awaitable, Callable
from copy import deepcopy
import time
from typing import TYPE_CHECKING

from gateway.session_contract import SUBSCRIPTION_REQUIRED, SessionActor
from gateway.session_prompt_hooks import PromptTable
from persistence.core.errors import AuthorityRefusal
from approval.gate import ack_gateway_approval, list_gateway_approvals, observe_gateway_settle, resolve_gateway_approval
from tools.connectors.effects import redact_effect


if TYPE_CHECKING:
    from gateway.session_authority import LiveSession


def _stamps(created_at, deadline_at):
    """A prompt with a deadline carries when it opened and when it ends; one with none carries neither."""
    return {} if deadline_at is None else {'created_at': created_at, 'deadline_at': deadline_at}


def _remaining(prompt):
    """*prompt* with the seconds left before its original deadline, as of this snapshot."""
    if prompt.get('deadline_at') is not None:
        prompt['remaining_s'] = max(0.0, prompt['deadline_at'] - time.time())
    return prompt


class PendingControls:
    def __init__(self, events):
        self.events = events
        self.dispatch_stamps = {}  # The frame stamp belongs to the request, not the turn now executing.
        self.pending = PromptTable()  # a prompt leaving it is settled for observers
        self.remote_responders = {}
        self.restored = {}  # prompt id -> generation of the restored questions an attach showed

    def settle_restored(self, session_id, generation, prompt_id=None):
        """Viewers drop restored question *prompt_id*, or each one shown for *generation* (its turn resolved)."""
        with self.events.lock:
            # A Discard can already have settled the question while its answer was being admitted.
            if prompt_id is not None and self.restored.get(prompt_id) != generation:
                return
            settled = [prompt_id] if prompt_id is not None else [
                key for key, owner in self.restored.items() if owner == generation]
            for key in settled:
                self.restored.pop(key, None)
                self.events.publish(session_id, {'prompt_id': key, 'execution_generation': generation},
                                    event_type='clarify.settled')

    def register(self, session_id, route, generation, data, *, timeout_s=None, created_at=None, deadline_at=None,
                 dispatch=None):
        """Publish one approval prompt; returns a copy of what viewers were sent. ``created_at`` and
        ``deadline_at`` (``gateway/session_prompt_restore.py``) let a reconnecting viewer count down from
        the original deadline."""
        from approval.schedule_card import is_optional_card
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt_id = data['request_id']
            choices = ['once', 'deny']
            if data.get('allow_session', True) and not data.get('smart_denied', False):
                choices.append('session')
            if data.get('allow_permanent', True) and not data.get('smart_denied', False):
                choices.append('always')
            prompt = {'kind': 'approval', 'prompt_id': prompt_id,
                      'execution_generation': generation,
                      'command': _redact_approval_command(data.get('command', '')),
                      'description': _redact_approval_command(data.get('description', '')),
                      'choices': choices}
            if data.get('title'):  # a consent question that is not a shell command names itself
                prompt['title'] = _redact_approval_command(data['title'])
            if data.get('kind') and data['kind'] != 'command':
                prompt['approval_kind'] = data['kind']
            if data.get('jobs'):  # a batched schedule card: one row per job, answered with ``include``
                prompt['jobs'] = [{'index': int(job['index']), 'name': _redact_approval_command(str(job['name'])),
                                   'summary': _redact_approval_command(str(job['summary']))} for job in data['jobs']]
            if isinstance(data.get('runs_on'), str):  # the machine the command runs on (approval/gate.py)
                prompt['runs_on'] = data['runs_on']
                if isinstance(data.get('boundary'), dict):  # approval/boundary.py facts for that machine
                    prompt['boundary'] = deepcopy(data['boundary'])
            if data.get('why'):
                prompt['why'] = _redact_approval_command(data['why'])
            if (effect := redact_effect(data.get('effect'))) is not None:
                prompt['effect'] = effect
            if data.get('file_diff'):  # a file write's change, redacted where it was built (files/guards.py)
                prompt['file_diff'] = deepcopy(data['file_diff'])
            if 'edit' in data:
                prompt['edit'] = deepcopy(data['edit'])
                if data.get('edit_changes'):
                    prompt['edit_changes'] = deepcopy(data['edit_changes'])
                prompt['choices'] = ['once', 'deny']
            if timeout_s is not None:
                prompt['timeout_s'] = timeout_s
            if dispatch is not None:
                lease, epoch = dispatch

                def settled(_reason: str) -> None:
                    with self.events.lock:
                        self._settle(session_id, prompt_id)

                if not observe_gateway_settle(route, prompt_id, settled, owner=lease):
                    raise AuthorityRefusal('stale_generation')
                self.dispatch_stamps[prompt_id] = {'execution': {'authority_epoch': epoch, 'execution_generation': generation}}
                prompt['lifetime'] = 'dispatch'
                # Its lease and deadline live in this owner only, not the turn's restart ledger.
                if created_at is None and deadline_at is None and isinstance(timeout_s, (int, float)) and timeout_s > 0:
                    created_at = time.time()
                    deadline_at = created_at + timeout_s
            prompt.update(_stamps(created_at, deadline_at))
            # A worker's frame says ``optional`` itself; an older worker's is read by the grant its card offers.
            if is_optional_card(data) or data.get('optional') or (data.get('kind') == 'schedule' and 'session' in prompt['choices']):
                prompt['optional'] = True
            self.pending[prompt_id] = (route, prompt)
            self.events.publish(session_id, prompt, event_type='approval.request', **self.dispatch_stamps.get(prompt_id, {}))
            return deepcopy(prompt)

    def _settle(self, session_id, prompt_id):
        entry = self.pending.pop(prompt_id, None)
        if entry is not None:
            prompt = entry[1]
            self.remote_responders.pop(prompt_id, None)
            stamp = {k: prompt[k] for k in ('prompt_id', 'execution_generation', 'lifetime') if k in prompt}
            self.events.publish(session_id, stamp, event_type=prompt['kind'] + '.settled',
                                **self.dispatch_stamps.pop(prompt_id, {}))

    def register_clarify(self, session_id, generation, entry, *, timeout_s=None, created_at=None, deadline_at=None):
        """Publish one clarify prompt; returns a copy of what viewers were sent (stamps as ``register``)."""
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt = {"kind": "clarify", "prompt_id": entry.clarify_id,
                      "execution_generation": generation,
                      "question": _redact_approval_command(entry.question),
                      "choices": [_redact_approval_command(c) for c in entry.choices or []],
                      "multi_select": entry.multi_select}
            if timeout_s is not None:
                prompt["timeout_s"] = timeout_s
            prompt.update(_stamps(created_at, deadline_at))
            self.pending[entry.clarify_id] = (entry, prompt)
            self.events.publish(session_id, prompt, event_type="clarify.request")
            return deepcopy(prompt)

    def renew_clarify(self, prompt_id):
        """Someone is filling in a card for *prompt_id*: its wait starts over (``clarify_gateway.renew``).
        Returns the new deadline, or None when nothing moved. A managed worker's question waits in its own
        process and keeps its deadline."""
        from approval.clarify_gateway import renew
        with self.events.lock:
            entry, prompt = self.pending.get(prompt_id, (None, None))
            if prompt is None or prompt['kind'] != 'clarify' or prompt_id in self.remote_responders:
                return None
            deadline_at = renew(entry)
            if deadline_at is not None and 'deadline_at' in prompt:
                prompt['deadline_at'] = deadline_at
            return deadline_at

    def waiting_kinds(self):
        """Kinds still holding the session's turn (not its background children), without pruning or publishing (the
        teammate-wait strip polls this from another bot's chat; ``snapshot`` stays the viewer's)."""
        with self.events.lock:
            return sorted({prompt['kind'] for prompt_id, (route, prompt) in self.pending.items()
                           if prompt.get('lifetime') != 'dispatch'
                           if prompt_id in self.remote_responders or (
                               not route.event.is_set() if prompt['kind'] == 'clarify' else
                               any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))})

    def has_dispatch_approval(self) -> bool:
        with self.events.lock:
            return any(ack_gateway_approval(route, prompt_id) for prompt_id, (route, prompt) in self.pending.items()
                       if prompt.get('lifetime') == 'dispatch')

    def snapshot(self, session_id, generation):
        with self.events.lock:
            for prompt_id, (route, prompt) in list(self.pending.items()):
                active = (prompt_id in self.remote_responders or
                          (not route.event.is_set() if prompt['kind'] == 'clarify' else
                           any(p['request_id'] == prompt_id for p in list_gateway_approvals(route))))
                if not active or (prompt.get('lifetime') != 'dispatch' and prompt['execution_generation'] != generation):
                    self._settle(session_id, prompt_id)
            return tuple(_remaining(deepcopy(prompt)) for _, prompt in self.pending.values())

    def respond(self, session_id, generation, prompt_id, response, *, kind="approval"):
        with self.events.lock:
            self.snapshot(session_id, generation)
            entry = self.pending.get(prompt_id)
            if entry is None:
                return {'status': 'already_resolved', 'prompt_id': prompt_id}
            route, prompt = entry
            if prompt['kind'] != kind:
                raise AuthorityRefusal('invalid_params')
            if prompt_id in self.remote_responders:
                include = _include(prompt, response) if kind == 'approval' else None
                if include is not None:
                    response = {'choice': response['choice']}
                field = 'answer' if kind == 'clarify' else 'choice'
                if (not isinstance(response, dict) or set(response) != {field}
                        or not isinstance(response[field], str) or len(response[field]) > 16384
                        or (kind == 'approval' and response[field] not in prompt['choices'])):
                    raise AuthorityRefusal('invalid_params')
                self.remote_responders[prompt_id](kind, prompt_id, response[field],
                                                  **({'include': include} if include is not None else {}))
                del self.remote_responders[prompt_id]
                del self.pending[prompt_id]
                self.events.publish(session_id, {'prompt_id': prompt_id, 'execution_generation': generation},
                                    event_type=kind + '.settled')
                return {'status': 'resolved', 'prompt_id': prompt_id}
            if kind == 'clarify':
                from approval.clarify_gateway import SKIPPED, resolve_gateway_clarify
                if (not isinstance(response, dict) or set(response) != {'answer'}
                        or not isinstance(response['answer'], str)):
                    raise AuthorityRefusal('invalid_params')
                # An empty answer is the documented skip; the waiter reads a bare "" as a timeout.
                resolved = resolve_gateway_clarify(prompt_id, response['answer'] if response['answer'].strip() else SKIPPED)
                self.snapshot(session_id, generation)
                return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
            return self._answer_approval(session_id, route, prompt, response)

    async def respond_for_viewer(
        self, session_id: str, live: "LiveSession", actor: SessionActor, generation: int,
        prompt_id: str, response: dict, kind: str, answer_turn: Callable[[], Awaitable[dict]],
    ) -> dict:
        """Only a registered dispatch prompt can be answered outside the running turn."""
        with self.events.lock:
            if actor not in live.subscribers.values():
                raise AuthorityRefusal('permission_denied', **SUBSCRIPTION_REQUIRED)
            if type(generation) is not int:
                raise AuthorityRefusal('stale_generation')
            entry = self.pending.get(prompt_id) if isinstance(prompt_id, str) else None
            if entry is not None and entry[1].get('lifetime') == 'dispatch':
                route, prompt = entry
                if route != live.route or prompt['execution_generation'] != generation:
                    raise AuthorityRefusal('stale_generation')
                if prompt['kind'] != kind:
                    raise AuthorityRefusal('invalid_params')
                if prompt.get('deadline_at') is not None and time.time() >= prompt['deadline_at']:
                    raise AuthorityRefusal('stale_generation', field='deadline_at')
                return self._answer_approval(session_id, route, prompt, response)
        return await answer_turn()

    def _answer_approval(self, session_id, route, prompt, response):
        include = _include(prompt, response)
        if (not isinstance(response, dict) or set(response) - {'include'} != {'choice'}
                or response['choice'] not in prompt['choices']):
            raise AuthorityRefusal('invalid_params')
        # Lease revocation and exact-ID resolution share the approval lock.
        prompt_id = prompt['prompt_id']
        resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id, include=include)
        if prompt.get('lifetime') == 'dispatch':
            self._settle(session_id, prompt_id)
        else:
            self.snapshot(session_id, prompt['execution_generation'])
        return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}


def _include(prompt, response):
    """The 1-based jobs a batched schedule card's answer keeps, or None for a card without jobs (or a
    deny). Only a prompt that lists ``jobs`` takes one, and every index must be one of its rows. An
    allow of a card that lists jobs must name them: one without ``include`` is refused, never read as
    "save every job" (a client that dropped the selection would otherwise save what the user left out)."""
    if not isinstance(response, dict) or 'include' not in response:
        if prompt.get('jobs') and isinstance(response, dict) and response.get('choice') != 'deny':
            raise AuthorityRefusal('invalid_params')
        return None
    include, indices = response['include'], {job['index'] for job in prompt.get('jobs') or ()}
    if (not indices or set(response) != {'choice', 'include'} or not isinstance(include, list) or not include
            or any(type(i) is not int or i not in indices for i in include)):
        raise AuthorityRefusal('invalid_params')
    return sorted(set(include))

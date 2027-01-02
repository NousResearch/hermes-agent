"""Generation-bound projection/control of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.
"""
from copy import deepcopy
import logging
import time

from gateway.session_prompt_hooks import PromptTable
from persistence.core.errors import AuthorityRefusal
from approval.gate import list_gateway_approvals, observe_gateway_settle, resolve_gateway_approval
from tools.connectors.effects import redact_effect

logger = logging.getLogger(__name__)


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
                 apps_only=False):
        """Publish one approval prompt; returns a copy of what viewers were sent. ``created_at`` and
        ``deadline_at`` (``gateway/session_prompt_restore.py``) let a reconnecting viewer count down from
        the original deadline. *apps_only*: a local chat, whose prompt shows nowhere but in attached apps."""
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
            prompt.update(_stamps(created_at, deadline_at))
            # A worker's frame says ``optional`` itself; an older worker's is read by the grant its card offers.
            if is_optional_card(data) or data.get('optional') or (data.get('kind') == 'schedule' and 'session' in prompt['choices']):
                prompt['optional'] = True
            self.pending[prompt_id] = (route, prompt)
            taken = self.events.publish(session_id, prompt, event_type='approval.request')
            # An answer on another surface (Discord/Slack button, typed /approve) resolves the
            # gate entry without calling snapshot, so observe the settle to withdraw this card.
            # observe, not register: the card's own timeout notice owns the single settle slot.
            observe_gateway_settle(route, prompt_id,
                                   lambda reason: self.snapshot(session_id, generation))
            if apps_only:  # the only delivery record such a chat has: no platform acknowledges its prompt
                logger.log(logging.INFO if taken else logging.WARNING,
                           'Approval prompt %s (request_id=%s, session=%s)',
                           'sent to an attached app' if taken else
                           'reached no attached app and waits for one to open this chat', prompt_id, session_id)
            return deepcopy(prompt)

    def close(self, session_id, prompt_id, reason=None):
        """The wait behind *prompt_id* ended: every viewer drops its card now, so an expired one cannot
        stay in front of the next request. *reason* (``RequestCancelReason``) lets a viewer say it timed
        out; a managed worker that sends none is judged by the prompt's deadline, if it has one."""
        with self.events.lock:
            self.remote_responders.pop(prompt_id, None)
            _route, prompt = self.pending.pop(prompt_id, (None, None))
            if prompt is None:  # its answer or a snapshot already settled it
                return
            if reason is None and prompt.get('deadline_at') is not None and time.time() >= prompt['deadline_at']:
                reason = 'timeout'
            self.events.publish(session_id, {
                'prompt_id': prompt_id, 'execution_generation': prompt['execution_generation'],
                **({'reason': reason} if reason else {})}, event_type=prompt['kind'] + '.settled')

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
        """Kinds of the prompts still parked on the user, without pruning or publishing (the
        teammate-wait strip polls this from another bot's chat; ``snapshot`` stays the viewer's)."""
        with self.events.lock:
            return sorted({prompt['kind'] for prompt_id, (route, prompt) in self.pending.items()
                           if prompt_id in self.remote_responders or (
                               not route.event.is_set() if prompt['kind'] == 'clarify' else
                               any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))})

    def snapshot(self, session_id, generation):
        with self.events.lock:
            for prompt_id, (route, prompt) in list(self.pending.items()):
                active = (prompt_id in self.remote_responders or
                          (not route.event.is_set() if prompt['kind'] == 'clarify' else
                           any(p['request_id'] == prompt_id for p in list_gateway_approvals(route))))
                if prompt['execution_generation'] != generation or not active:
                    del self.pending[prompt_id]
                    self.remote_responders.pop(prompt_id, None)
                    self.events.publish(session_id, {'prompt_id': prompt_id,
                        'execution_generation': prompt['execution_generation']}, event_type=prompt['kind'] + '.settled')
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
            include = _include(prompt, response) if kind == 'approval' else None
            if include is not None:
                response = {'choice': response['choice']}
            if prompt_id in self.remote_responders:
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
            if not isinstance(response, dict) or set(response) != {'choice'} or response['choice'] not in prompt['choices']:
                raise AuthorityRefusal('invalid_params')
            # The tools lock arbitrates native taps versus attached responders;
            # an exact request ID can never consume the next FIFO approval.
            resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id, include=include)
            self.snapshot(session_id, generation)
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

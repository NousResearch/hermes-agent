"""Generation-bound projection/control of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.
"""
from copy import deepcopy
from functools import partial

from gateway.session_prompt_hooks import PromptTable
from persistence.core.errors import AuthorityRefusal
from approval.gate import list_gateway_approvals, resolve_gateway_approval

# What only the local user's own native client sees of a project-scope offer (EDGE-022).
_PROJECT_FIELDS = ('project_root', 'allow_project')


def shared_view(prompt):
    """*prompt* as every viewer may see it: no project folder and no ``project`` choice."""
    if not any(k in prompt for k in _PROJECT_FIELDS) and 'project' not in (prompt.get('choices') or ()):
        return prompt
    view = {k: v for k, v in prompt.items() if k not in _PROJECT_FIELDS}
    view['choices'] = [c for c in prompt.get('choices') or () if c != 'project']
    return view


def project_scope_viewer(authority, actor):
    """The one viewer a project offer is shown to and answered from: an operator socket opened with this
    host's native ticket (local TUI/Desktop), never a browser, a dashboard-relayed login or a grant."""
    if 'session:operator' not in getattr(actor, 'capabilities', ()):
        return False
    identity = getattr(authority.events.get(actor.transport_id), 'auth_identity', None) or {}
    return identity.get('native_bootstrap') is True and identity.get('relayed_login') is not True


def project_scope_transport(authority, live, transport):
    """Whether *transport* belongs to a subscriber of *live* that ``project_scope_viewer`` accepts."""
    return any(authority.events.get(member.transport_id) is transport and project_scope_viewer(authority, member)
               for member in tuple(live.subscribers.values()))


def refuse_project_answer(authority, actor, kind, response):
    """A project-lifetime grant is answered only from the client ``project_scope_viewer`` accepts."""
    if (kind == 'approval' and isinstance(response, dict) and response.get('choice') == 'project'
            and not project_scope_viewer(authority, actor)):
        raise AuthorityRefusal('permission_denied')


class PendingControls:
    def __init__(self, events):
        self.events = events
        self.pending = PromptTable()  # a prompt leaving it is settled for observers
        self.remote_responders = {}

    def register(self, session_id, route, generation, data, *, timeout_s=None):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt_id = data['request_id']
            choices = ['once', 'deny']
            if data.get('allow_session', True) and not data.get('smart_denied', False):
                choices.append('session')
            if data.get('allow_permanent', True) and not data.get('smart_denied', False):
                choices.append('always')
            root = data.get('project_root')
            # Only an explicit gate offer naming its folder (the gate offers it to native viewers only).
            project = (data.get('allow_project') is True and isinstance(root, str) and bool(root)
                       and 'session' in choices and 'edit' not in data)
            if project:
                choices.insert(choices.index('session') + 1, 'project')
            prompt = {'kind': 'approval', 'prompt_id': prompt_id,
                      'execution_generation': generation,
                      'command': _redact_approval_command(data.get('command', '')),
                      'description': _redact_approval_command(data.get('description', '')),
                      'choices': choices}
            if project:
                prompt['project_root'] = root
            if 'edit' in data:
                prompt['edit'] = deepcopy(data['edit'])
                prompt['choices'] = ['once', 'deny']
            if timeout_s is not None:
                prompt['timeout_s'] = timeout_s
            self.pending[prompt_id] = (route, prompt)
            # Replay, observers and other viewers get the shared view; the native viewer the offer.
            self.events.publish(session_id, shared_view(prompt), event_type='approval.request',
                                **({'private': prompt} if project else {}))

    def register_clarify(self, session_id, generation, entry, *, timeout_s=None):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt = {"kind": "clarify", "prompt_id": entry.clarify_id,
                      "execution_generation": generation,
                      "question": _redact_approval_command(entry.question),
                      "choices": [_redact_approval_command(c) for c in entry.choices or []],
                      "multi_select": entry.multi_select}
            if timeout_s is not None:
                prompt["timeout_s"] = timeout_s
            self.pending[entry.clarify_id] = (entry, prompt)
            self.events.publish(session_id, prompt, event_type="clarify.request")

    def waiting_kinds(self):
        """Kinds of the prompts still parked on the user, without pruning or publishing (the
        teammate-wait strip polls this from another bot's chat; ``snapshot`` stays the viewer's)."""
        with self.events.lock:
            return sorted({prompt['kind'] for prompt_id, (route, prompt) in self.pending.items()
                           if prompt_id in self.remote_responders or (
                               not route.event.is_set() if prompt['kind'] == 'clarify' else
                               any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))})

    def joined(self, authority, live, session_id, actor, handle):
        """A viewer's attach: later offers reach eligible live peers; its snapshot of *handle*'s running turn."""
        self.events.private_viewer = partial(project_scope_transport, authority, live)
        generation = handle.execution_generation if handle.execution_state == 'running' else None
        return self.snapshot(session_id, generation, full=project_scope_viewer(authority, actor))

    def snapshot(self, session_id, generation, *, full=False):
        """The open prompts; the shared view unless *full* (the caller checked ``project_scope_viewer``)."""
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
            return tuple(deepcopy(prompt if full else shared_view(prompt)) for _, prompt in self.pending.values())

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
                field = 'answer' if kind == 'clarify' else 'choice'
                if (not isinstance(response, dict) or set(response) != {field}
                        or not isinstance(response[field], str) or len(response[field]) > 16384
                        or (kind == 'approval' and response[field] not in prompt['choices'])):
                    raise AuthorityRefusal('invalid_params')
                self.remote_responders[prompt_id](kind, prompt_id, response[field])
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
            resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id)
            self.snapshot(session_id, generation)
            return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}

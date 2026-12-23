"""Project a waiting clarify prompt into the legacy ``pending_clarify`` map.

``session.resume`` reports a waiting question only in the canonical ``prompts`` array
(``{kind, prompt_id, execution_generation, question, choices, multi_select}``, published by
``gateway/session_pending_controls.py::register_clarify``). Older clients — Hermes Mobile — never
read that array: they restore a question card from a top-level ``pending_clarify`` map and take the
id from ``clarify_id`` / ``request_id``. A clarify asked while such a client was detached (socket
dropped, app backgrounded, chat opened again) therefore stayed invisible, and the turn waited out
``clarify_timeout`` with nothing on screen to answer.

The projection is computed from the live controls snapshot on every resume, so a prompt that was
answered or retired simply disappears from the reply. The answer still travels through the
canonical ``clarify.respond`` verb; the fence is the pending prompt's own generation.
"""


def pending_clarify_payload(prompts, session_id):
    """The first waiting clarify in the legacy shape, or ``None`` when nothing is waiting.

    Approvals are never folded in: they restore from their own ``pending_approval`` key and are
    answered by a different verb.
    """
    for prompt in prompts or ():
        if not isinstance(prompt, dict) or prompt.get('kind') != 'clarify':
            continue
        prompt_id = prompt.get('prompt_id')
        if not isinstance(prompt_id, str) or not prompt_id:
            continue
        payload = {
            'clarify_id': prompt_id,
            'request_id': prompt_id,
            'session_id': session_id,
            'question': prompt.get('question') or '',
            'choices': [c for c in prompt.get('choices') or () if isinstance(c, str)],
            'multi_select': bool(prompt.get('multi_select')),
            'execution_generation': prompt.get('execution_generation'),
        }
        if prompt.get('timeout_s') is not None:
            payload['timeout_s'] = prompt['timeout_s']
        return payload
    return None

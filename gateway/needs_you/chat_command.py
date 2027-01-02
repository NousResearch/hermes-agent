"""``/inbox``: the waiting list in a chat, and answering from it.

In the app, the TUI and the CLI the caller is this machine's owner and sees every chat of the profile. On a
messaging platform other chats show only in a private chat with a configured admin, the boundary
``/agents --all`` and cross-chat ``/resume`` use; anyone else sees what their own chat waits for. Each
answer is then checked against the item's own rule for who may give it, as a tap on its card is.
"""
from __future__ import annotations

import asyncio
import time

from agent.i18n import t
from gateway.config import Platform
from gateway.needs_you import answers
from gateway.needs_you.listing import APPROVAL, ROW_TEXT_CAP, Item, items
from persistence.core.errors import AuthorityRefusal

_LIST_CAP = 15
_CAPABILITIES = frozenset({'session:operator', 'session:read', 'session:submit', 'session:respond', 'session:approve',
                           'session:control'})


def _age(since: float) -> str:
    from terminal_backends.process_registry import format_uptime_short
    return format_uptime_short(max(0, int(time.time() - since))) if since else '?'


def _clip(text: str) -> str:
    text = ' '.join(text.split())
    return text if len(text) <= ROW_TEXT_CAP else text[:ROW_TEXT_CAP - 1] + '…'


def item_lines(item: Item) -> list[str]:
    """One item as the CLI and the chats print it."""
    head = t('gateway.inbox.row', id=item.id, kind=t(f'gateway.inbox.kind.{item.kind}'),
             asker=item.asker or t('gateway.inbox.untitled'), age=_age(item.since))
    # What can be allowed from here is shown as it is, line breaks included.
    whole = item.kind == APPROVAL and not item.see_chat
    lines = [head]
    for text in filter(None, (item.text, item.detail)):
        lines += ['  ' + line for line in (text.splitlines() if whole else [_clip(text)])]
    if item.see_chat:
        lines.append('  ' + t('gateway.inbox.see_chat'))
    numbered = item.choices if item.kind != 'question' else [f'{n}. {c}' for n, c in enumerate(item.choices, 1)]
    if numbered:
        lines.append('  ' + t('gateway.inbox.choices', choices=' · '.join(numbered)))
    return [*lines, '  ' + t(f'gateway.inbox.blocks.{item.blocks}', count=item.held)]


def render(listed: list[Item], command: str = '/inbox') -> str:
    if not listed:
        return t('gateway.inbox.empty')
    lines = [t('gateway.inbox.header', count=len(listed))]
    for item in listed[:_LIST_CAP]:
        lines += ['', *item_lines(item)]
    if len(listed) > _LIST_CAP:
        lines += ['', t('gateway.agents.more', count=len(listed) - _LIST_CAP)]
    return '\n'.join([*lines, '', t('gateway.inbox.how', command=command)])


def outcome_text(result: dict) -> str:
    status = result['status']
    if status == answers.INVALID:
        choices = result.get('choices') or []
        return t('gateway.inbox.invalid', choices=' · '.join(choices)) if choices else t('gateway.inbox.how', command='/inbox')
    return t(f'gateway.inbox.{status}', answer=_clip(str(result.get('answer') or '')))


def _caller(runner, source):
    """``(sees every chat, its own session id)``."""
    from gateway.session_authorities import active_authority
    from gateway.slash_access import is_private_chat
    if source.platform == Platform.LOCAL:
        return True, None
    if is_private_chat(source) and runner._resume_caller_is_admin(source):
        return True, None
    own = runner.session_store.peek_session_id(runner._session_key_for_source(source))
    return False, active_authority(runner).logical_owner(own) if own else None


def _refusal_rule(runner, source, own, everything):
    from gateway.approval_actor import _authority_refusal, approval_commands, refusal_text
    from gateway.slash_access import policy_for_runner_source

    def check(item: Item, value: str | None) -> None:
        if not everything and item.session_id != own:
            raise answers.NotYours(t('gateway.inbox.gone'))
        if source.platform == Platform.LOCAL:
            return
        commands = approval_commands(value) if item.kind == APPROVAL else ()
        # An item that records nobody is an admin's to answer; elsewhere a missing authority lets anyone.
        refused = _authority_refusal(item.authority or {'approvers': []}, source.user_id, policy_for_runner_source(runner, source),
                                     None, commands)
        if refused is not None:
            raise answers.NotYours(refusal_text(refused))
    return check


async def reply(runner, event) -> str:
    from gateway.owner_identity import host_owner_subject
    from gateway.session_authorities import active_authority
    from gateway.session_contract import SessionActor
    source, authority = event.source, active_authority(runner)
    everything, own = _caller(runner, source)
    verb, _, rest = (event.get_command_args() or '').strip().partition(' ')
    if not verb:
        listed = await asyncio.to_thread(items, authority)
        text = render([item for item in listed if everything or (own and item.session_id == own)])
        return text if everything else text + '\n\n' + t('gateway.inbox.this_chat_only')
    item_id, _, answer = rest.strip().partition(' ')
    if verb not in ('answer', 'dismiss') or not item_id or (verb == 'answer' and not answer.strip()):
        return t('gateway.inbox.how', command='/inbox')
    # What this caller may reach is decided by ``check``, per item, before anything is done.
    actor = SessionActor(host_owner_subject(), authority.profile_id, _CAPABILITIES, 'inbox-command')
    check = _refusal_rule(runner, source, own, everything)
    try:
        result = (await answers.answer(authority, actor, item_id, answer, refusal=check) if verb == 'answer'
                  else await answers.dismiss(authority, actor, item_id, refusal=check))
    except answers.NotYours as refused:
        return str(refused)
    except AuthorityRefusal as refused:
        return t('gateway.inbox.failed', reason=refused.reason)
    return outcome_text(result)

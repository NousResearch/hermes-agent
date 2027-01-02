"""Bound local slash commands; prompt directives use the client's durable submit.

Desktop and Ink both submit ``skill``/``send`` results with their own input ID.
Executing those here would double-submit and bypass their retry identity.
"""
import asyncio
from contextlib import contextmanager, nullcontext
import logging
import os
from pathlib import Path
import shlex
import time

from agent.i18n_styles import capture_styles
from gateway.session_cron_commands import cron_read
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


# Reviewed gateway handlers only: listing a command is not permission to run it. Each read was
# run through its real handler against a local session (apps/docs/content/en/developer-guide/
# gateway-command-parity.md); a handler that reads messaging-only state or writes config is not here.
_READ_COMMANDS = frozenset({'help', 'status', 'context', 'version', 'whoami',
                            'usage', 'insights', 'profile', 'diff', 'memory', 'kanban', 'billing',
                            'suggestions', 'bundles', 'skills'})
# Reads that need the session's own workspace, which only a local session binds.
_NONLOCAL_UNREADABLE = frozenset({'diff'})
# Session commands refused on a viewer (they run where the session's turns run): on a
# messaging-owned session the refusal names the chat that can run them.
# Write verbs of a reviewed read that its registry entry names only in ``args_hint``.
_UNLISTED_WRITE_VERBS = {'usage': ('reset',)}
# Reads a viewer runs on a messaging-owned session against the route's existing entry.
_ROUTE_ENTRY_READS = frozenset({'status', 'context', 'usage'})
_OWNING_CHAT_COMMANDS = frozenset({'new', 'stop', 'compress', 'retry', 'undo', 'model', 'branch',
                                   'queue', 'steer', 'resume', 'voice', 'rollback', 'bg', 'btw',
                                   'discard', 'save', 'agents'})
_CONTROL_COMMANDS = frozenset({'title'})
# Authoring/workflow commands whose messaging handler (``_command_handler_table``) runs as-is for a
# local session: goal/loop/heartbeat state on the session's row, the review/refine forks of its
# cached agent, the /debug summary upload, /blueprint's job creation, /pause's global estop sentinel. A turn the handler would have
# pushed onto the adapter FIFO comes back as a ``send`` directive (gateway/session_command_sink.py).
_HANDLER_CONTROLS = frozenset({'goal', 'loop', 'review', 'refine', 'debug', 'curator',
                               'login', 'autoprune', 'pause'})
# Idle-path commands the messaging gateway answers by rewriting the turn (``_hm_cmd_<name>``,
# gateway/run_inbound.py): the rewritten text is returned as the client's ``send`` directive.
_PROMPT_COMMANDS = frozenset({'plan', 'learn', 'init', 'moa', 'blueprint'})
# Per-session settings: the messaging handler itself, made session-correct for a local session
# (gateway/session_setting_commands.py). Admission-fenced like any control.
_SETTING_COMMANDS = frozenset({'reasoning', 'voice', 'approvals', 'footer', 'busy', 'verbose',
                               'yolo', 'fast', 'personality'})
# Typed `/approve` / `/deny`: the messaging handler resolves THIS session's waiting approval (its
# route is the session key), the same waiter `approval.respond` answers by prompt id.
_APPROVAL_COMMANDS = frozenset({'approve', 'deny'})
# Reports with no messaging handler: the classic CLI's own text, built by the owner for this
# session (gateway/session_info_reads.py).
_INFO_READS = frozenset({'toolsets', 'platforms'})
# The classic CLI's own handler, run by the owner (gateway/session_cron_commands.py): the profile's cron store
# belongs to the gateway whose ticker fires its jobs, so no client writes it. Bare ``/cron`` and ``list``
# read; every other form (add/edit/pause/resume/run/remove) is a control that writes the store. A write runs
# only on a connection that is not attached to the session: the classic CLI's command socket
# (GatewayConnection.call_until), which waits with no deadline. A viewer's own connection (Ink, Desktop, ACP
# send /cron there) answers its reads, prompts and interrupts one request at a time with a deadline, and a
# /cron run lasts as long as its job, so it keeps main's refusal whichever surface created the session.
_OWNER_COMMANDS = frozenset({'cron'})
# Commands that move the session's goal/loop state (a saved heartbeat answers to /loop too): every viewer's cards repaint after them.
_AUTOMATION_COMMANDS = frozenset({'goal', 'loop'})
# Answers whose formatting a viewer draws: their styled runs go out beside the text (agent/i18n_styles.py).
_STYLED_COMMANDS = frozenset({'usage', 'status', 'title', 'personality'})

# Kanban verbs that only read the board. ``create`` would also subscribe the LOCAL chat to
# messaging notifications, and every other verb mutates the board.
_KANBAN_READS = frozenset({'', 'help', '--help', '-h', '?', 'list', 'ls', 'show', 'stats', 'assignees',
                           'context', 'runs', 'log', 'diagnostics', 'diag'})


def _split(arg):
    """``arg`` as a shlex-splitting handler parses it: an unclosed quote can't run there either, so it is
    refused by name (before ``pre_command`` fires) instead of failing as an internal error."""
    try:
        return shlex.split(arg) if arg.strip() else []
    except ValueError as exc:
        raise AuthorityRefusal('invalid_params', field='arg', detail=str(exc)) from None


def _first_token(arg):
    """/kanban's verb as its handler parses it (shlex, hermes_cli/kanban.py ``run_slash``)."""
    tokens = iter(_split(arg))
    for token in tokens:
        if token == '--board':
            next(tokens, None)
        elif not token.startswith('--board='):
            return token.lower()
    return ''


def _first_word(arg):
    """The first whitespace-separated word, as main's CLI and the messaging /memory and /skills
    handlers split it: a quote later in the line belongs to the argument (`/memory pending it's`)."""
    words = arg.split(None, 1)
    return words[0].lower() if words else ''


# The read-only argument forms of a read command whose other subcommands write: ``/usage reset``
# redeems a credit, ``/suggestions accept|catalog`` schedules cron jobs delivering to this
# (non-messaging) chat. The review queues read like main's CLI: only the first word counts.
_READ_ARGUMENTS = {
    'skills': lambda arg: _first_word(arg) in {'', 'pending', 'diff'},
    'usage': lambda arg: not arg.strip(),
    'memory': lambda arg: _first_word(arg) in {'', 'pending'},
    'suggestions': lambda arg: not arg.strip(),
    'kanban': lambda arg: _first_token(arg) in _KANBAN_READS,
}


# The write forms of a command whose reads are above: the messaging handler's own review verbs,
# applied for this session's profile (`/memory` and `/skills` approve|reject their staged queues;
# `approval` updates their config.yaml switch, as main's CLI wrote it).
_CONTROL_ARGUMENTS = {
    # `/model --runtime` is a setting (the codex runtime); every other /model form stays the client's picker.
    'model': lambda arg: _first_word(arg) == '--runtime',
    'skills': lambda arg: _first_word(arg) in {'approve', 'apply', 'reject', 'deny', 'drop', 'approval', 'mode'},
    'memory': lambda arg: _first_word(arg) in {'approve', 'apply', 'reject', 'deny', 'drop', 'approval', 'mode'},
}


# The setting forms a local session cannot deliver: `/voice tts` asks the owner to voice every reply,
# and a local session's audio plays only in its client. Read like the handler reads it (no shlex): an
# unbalanced quote in any other `/voice` argument still reaches the handler.
_REFUSED_ARGUMENTS = {
    'voice': lambda arg: arg.strip().lower() == 'tts',
    'platforms': lambda arg: _first_word(arg) in {'pause', 'resume'},  # a running gateway's adapter, from a chat
}


# What to use instead, for the client-local commands a shared-gateway session cannot run: they act
# on the host's profiles, state snapshots, terminal or git checkout, which the gateway may not share
# with the client. Rides the ``unsupported_command`` refusal as ``data.detail`` (the reason stays the
# same, so shipped clients keep working); Ink and Desktop print it under the refusal.
REFUSAL_HINTS = {
    'backup export': 'Run `hermes profile export [name] -o <file>` in a terminal.',
    'backup import': 'Run `hermes profile import <archive> [--name <name>]` in a terminal.',
    'backup snapshot': 'Run `hermes backup --quick` in a terminal (restore: `hermes --cli`, then /backup snapshot restore).',
    'backup': 'Run `hermes backup --quick` or `hermes profile export|import` in a terminal.',
    'platforms pause': 'Send `/platforms pause <name>` from a messaging chat: it acts on the running gateway.',
    'platforms resume': 'Send `/platforms resume <name>` from a messaging chat: it acts on the running gateway.',
    'suggestions': 'Accept, dismiss, or add suggestions from a messaging chat (Telegram, Discord, Slack, ...) '
                   'or the classic CLI (`hermes --cli`): accepted jobs deliver to that chat.',
    'handoff': 'Hand off from the classic CLI: `hermes --cli --resume <session>`, then /handoff <platform>.',
    'pet hatch': 'Generate a pet from the classic CLI (`hermes --cli`, then /pet hatch), or use /pet to pick one.',
    'worktree': 'Start in a fresh worktree with `hermes -w`, or use the classic CLI (`hermes --cli`).',
    'palette': 'Type / to search commands (the composer completes and filters them).',
    'new': 'Start a new conversation with `session.mutate` (operation `reset`).',
    'branch': 'Branch the conversation with `session.mutate` (operation `branch`).',
}

# Commands that move a local conversation onto another session row. Typed as a turn
# (``prompt.submit``) they run inside their own admission, and the move refuses a session with a
# running admission (``require_not_executing``) only after the handler has already stopped the
# agent and its background work.
ROUTE_MOVING_COMMANDS = frozenset({'new', 'branch'})


def _executing_admission():
    from gateway.session_ingress import executing_admission
    return executing_admission.get()


def local_admission_refusal(canonical, source):
    """What to use instead when *canonical* (as the turn resolved it) is a route-moving command
    running inside a LOCAL session's own admission, else None."""
    from gateway.config import Platform
    if (canonical in ROUTE_MOVING_COMMANDS and _executing_admission()
            and getattr(source, 'platform', None) == Platform.LOCAL):
        return REFUSAL_HINTS[canonical]
    return None


def suggestions_prompt_reply(event) -> str:
    """A gateway turn's ``/suggestions`` (``prompt.submit``): the shipped command with the event's
    own origin, so an accepted schedule answers here. A local session offers only its bare read
    whichever way the command arrives — ``command_verdict`` fences ``slash.exec`` and
    ``command.dispatch`` before they reach it; the prompt path is fenced here."""
    from gateway.config import Platform
    from gateway.run import _command_origin_for_source
    from hermes_cli.suggestions_cmd import handle_suggestions_command
    args = (event.get_command_args() or "").strip()
    if event.source.platform == Platform.LOCAL and args:
        return REFUSAL_HINTS['suggestions']
    return handle_suggestions_command(
        args, origin=_command_origin_for_source(event.source),
        surface="local" if event.source.platform == Platform.LOCAL else "gateway")


def drop_local_confirm(session_key):
    """Forget a local chat's slash-confirm once another turn runs in it (a background result included):
    ``/undo`` acts on the newest exchange, which is no longer the one the prompt was about."""
    from approval.slash_confirm import clear
    if _executing_admission():
        clear(session_key)


async def local_confirm_reply(runner, event, session_key):
    """A LOCAL turn's answer to the slash-confirm the turn before it raised, else None. Only the next
    submit answers, and only one sent after the prompt went up: a later "yes" is meant for the agent, and
    one already queued was typed before anybody saw the question. Any other turn drops the prompt."""
    from agent.stream_diag import TURN_TRACE
    from approval.slash_confirm import get_pending
    pending = get_pending(session_key)
    if not pending:
        return None
    trace, reply = TURN_TRACE.get(), None
    # ``admitted``: the trace the submit itself started, not one begun when the row was claimed.
    submitted = time.time() - (time.monotonic() - trace.t0) if trace and "admitted" in trace.marks else 0.0
    if submitted > pending["created_at"] and event.allow_gateway_control and not getattr(event, "_fifo_only", False):
        reply = await runner._hm_slash_confirm_reply(event, session_key)
    if reply is None:
        drop_local_confirm(session_key)
    return reply


def refusal_hint(canonical, definition):
    """``data.detail`` for an ``unsupported_command`` refusal: the client-local hint above, else for a
    messaging-only registry command where it does run (not "not available yet")."""
    if canonical in REFUSAL_HINTS:
        return REFUSAL_HINTS[canonical]
    if definition is not None and definition.gateway_only:
        return f'/{canonical} only runs in a messaging chat (Telegram, Discord, Slack, ...).'
    return None


def command_verdict(name, arg=''):
    """``read`` / ``control`` / ``refused`` for a canonical registry command on a local session."""
    if _REFUSED_ARGUMENTS.get(name, lambda _a: False)(arg):
        return 'refused'
    if name in _OWNER_COMMANDS:
        return 'read' if cron_read(_split(arg)) is not None else 'control'  # main's /cron handler shlex-splits
    if (name in _CONTROL_COMMANDS or name in _HANDLER_CONTROLS or name in _PROMPT_COMMANDS
            or name in _SETTING_COMMANDS or name in _APPROVAL_COMMANDS
            or _CONTROL_ARGUMENTS.get(name, lambda _a: False)(arg)):
        return 'control'
    if name in _INFO_READS or (name in _READ_COMMANDS and _READ_ARGUMENTS.get(name, lambda _arg: True)(arg)):
        return 'read'
    return 'refused'


# Commands whose handler runs an agent on the command's own text inside ``slash.exec`` (not a ``send``
# the client submits): only these take ``attachments``, and their result always says whether that agent
# took what the command carried (``attachments_used``: its files, or its expanded ``@`` references).
# /review hands images to the reviewer natively; /refine's fork takes images, audio and video natively (it
# has no tools to inspect them) and reads other files as path notes. /loop keeps them for its runs. A client that cannot see what a quick
# alias resolves to sends its files anyway: any other command refuses them before anything runs.
_ATTACHMENT_COMMANDS = frozenset({'review', 'refine', 'loop'})


def _parse(params, dispatch):
    allowed = {'session_id', 'profile', 'name', 'arg'} if dispatch else {'session_id', 'profile', 'command', 'ask_owner',
                                                                       'attachments'}
    if (set(params) - allowed or any(not isinstance(v, str) for k, v in params.items() if k != 'attachments')):
        raise AuthorityRefusal('invalid_params')
    text = params.get('name', '') if dispatch else params.get('command', '')
    parts = text.strip().lstrip('/').split(None, 1)
    if not parts or (dispatch and len(parts) != 1):
        raise AuthorityRefusal('invalid_params')
    return parts[0], params.get('arg', '') if dispatch else (parts[1] if len(parts) > 1 else '')


def _resolve_alias(name, arg):
    from gateway.run import _load_gateway_config
    from hermes_cli.commands import registered_command_key, resolve_command, retired_command
    quick = _load_gateway_config().get('quick_commands') or {}
    seen = set()
    # Each hop is checked before it is followed: a retired name ends the chain (no quick alias may
    # claim it) so the caller answers its notice, even inside a cycle. A hop names the registered
    # spelling, exact first, so `report_now` never runs a sibling `report-now`.
    while (resolve_command(name) is None and retired_command(name) is None
           and (key := registered_command_key(quick, name)) is not None):
        name = key
        if name in seen:
            raise AuthorityRefusal('invalid_params')
        seen.add(name)
        entry = quick[name]
        if not isinstance(entry, dict) or entry.get('type') not in {'alias', 'exec'}:
            raise AuthorityRefusal('unsupported_command')
        if entry['type'] == 'exec':
            return name, arg
        target = entry.get('target')
        if not isinstance(target, str) or not target.strip():
            raise AuthorityRefusal('invalid_params')
        parts = target.strip().lstrip('/').split(None, 1)
        name = parts[0]
        arg = ' '.join(p for p in (*parts[1:], arg) if p)
    return name, arg


def _runner_command(name):
    """``('exec', shell)`` for a ``type: exec`` quick command, ``('plugin', registered)`` for a plugin
    slash command, else None (read in the owning profile's scope). The exact registered name wins over
    Telegram's ``_`` -> ``-`` form, as main's CLI looked it up: ``foo_bar`` is its own command."""
    from gateway.run import _load_gateway_config
    from hermes_cli.commands import registered_command_key
    from hermes_cli.plugins import registered_plugin_command
    quick = _load_gateway_config().get('quick_commands') or {}
    entry = quick.get(registered_command_key(quick, name))
    if isinstance(entry, dict) and entry.get('type') == 'exec':
        return 'exec', str(entry.get('command') or '')
    registered = registered_plugin_command(name)
    return ('plugin', registered) if registered else None


_UNKNOWN_FOLDER = ("Hermes does not know this chat's folder, or it is gone, so the command did not run: "
                   "run it in a new chat started in the right folder.")


async def _handed_off_folder(authority, ref, runner_command):
    """The folder a viewer's ``type: exec`` quick command runs in on a chat started on this machine that a
    messaging app continues (``/handoff``, ``/resume``), else None. The viewer typed it here, so it runs as in
    any other chat of theirs: the app's admin list is for people writing in the app, whose commands still meet
    it (``run_inbound_hooks``). Everything that acts on the conversation stays with the chat that owns it.

    ``''`` when that folder is gone or not known. The take-over retired the policy that named it, and only the
    Desktop and the TUI record the same folder on the row: the CLI's row names the folder it was launched from
    (the repo root for ``-w``), or none after ``/new``."""
    from gateway.session_persistence import authority_persistence
    from session_rules.surfaces import HOME_SURFACES
    if runner_command is None or runner_command[0] != 'exec':
        return None
    row = await authority_persistence(authority).aio.sessions.get(authority.physical_target(ref))
    if row is None or row.created_source not in HOME_SURFACES:
        return None
    folder = row.cwd if row.created_source != 'cli' and row.cwd and os.path.isabs(row.cwd) else ''
    return folder if folder and await asyncio.to_thread(os.path.isdir, folder) else ''


async def _run_runner_command(runner, live, name, arg, kind, shell, handed_off=None):
    """The messaging gateway's own quick-command / plugin-command dispatch for this session
    (``run_inbound_hooks``): the operator's slash access policy, the 30 s sanitized-env exec with
    redacted output, the plugin handler under this session's env scope. *handed_off*: ``_handed_off_folder``."""
    from agent.i18n import t
    from gateway.platforms.base import MessageEvent
    if kind == 'exec':
        if not shell:
            return t('gateway.quick_command.no_command', command=name)
        cwd = handed_off
        if cwd is None:
            refused = runner._check_slash_access(live.source, name.lower())  # the allowlist is stored lowercase
            if refused:
                return refused
            from gateway.session_policy import policy_for_source
            policy = policy_for_source(runner, live.source)
            cwd = getattr(policy, 'cwd', None) or None
        if cwd is None or not await asyncio.to_thread(os.path.isdir, cwd):
            # Never fall back to the gateway's own folder: a relative command would act there.
            raise AuthorityRefusal('cwd_unavailable')
        return await runner._hm_run_exec_quick_command(name, shell, cwd=cwd)
    # Plugin-only: the runner's quick commands are the launch profile's under multiplex, and this
    # session's own were already resolved above in its profile (``_resolve_alias``/``_runner_command``),
    # so is the registered name (``shell``) the handler is looked up by.
    from hermes_cli.plugins import get_plugin_command_handler
    handler = get_plugin_command_handler(shell)
    if handler is None:
        raise AuthorityRefusal('unsupported_command')
    event = MessageEvent(text='/' + name + (' ' + arg if arg else ''), source=live.source)
    # The session's own entry, so HERMES_SESSION_ID is bound as on its turns: a background job
    # the handler starts records this session as its parent.
    entry = await asyncio.to_thread(runner.session_store.lookup_by_session_key, live.route)
    try:
        # The argument as typed, like main's CLI: no messaging dash repair.
        return await runner._hm_run_plugin_handler(handler, event, live.source, entry, args=arg)
    except Exception as e:  # main's CLI printed it; messaging (run_inbound_hooks) still only logs it
        logger.warning("Plugin command dispatch failed: %s", e, exc_info=True)
        return t('cli.plugin.command_error', error=str(e) or type(e).__name__)


def _skill_directive(name, arg, route, *, explicit=True):
    """A local session's ``/skill`` (its plugin skills included, as on main's interactive surfaces),
    stacked ``/skill-a /skill-b do X`` too: built here, so no client loads plugins to resolve one.
    Bare slash fallbacks pass ``explicit=False`` so colliding skills stay unreachable unless invoked
    explicitly via ``/skill <target>`` (or a direct ``_skill_directive`` call)."""
    from agent.i18n import t
    from agent.skill_commands import (
        build_skill_invocation_message, build_stacked_skill_invocation_message,
        get_explicit_skill_commands, get_interactive_skill_commands,
        resolve_slash_key, revoked_command_notice, split_stacked_skill_commands,
    )
    from session_rules.turns import describe_skill_invocation
    if not explicit and name.strip().lstrip('/').lower() == 'skill':
        stripped = arg.strip()
        if not stripped:
            raise AuthorityRefusal('unsupported_command')
        target, *rest = stripped.split(None, 1)
        name, arg = target.lstrip('/'), (rest[0] if rest else '')
        explicit = True
    skills = get_explicit_skill_commands() if explicit else get_interactive_skill_commands()
    key = resolve_slash_key(name, skills)
    if key is None:
        if notice := revoked_command_notice(name):  # typed, or what a quick alias points at
            return {'type': 'exec', 'output': notice}
        raise AuthorityRefusal('unsupported_command')
    extra, instruction = split_stacked_skill_commands(arg, interactive=True)
    stacked = (build_stacked_skill_invocation_message([key, *extra], instruction, task_id=route,
                                                      include_colliding=explicit, commands=skills)
               if extra else None)
    message = (stacked[0] if stacked
               else build_skill_invocation_message(key, arg, task_id=route,
                                                   include_colliding=explicit, commands=skills))
    if not message:
        if notice := revoked_command_notice(name):
            return {'type': 'exec', 'output': notice}
        raise AuthorityRefusal('command_unavailable')
    missing = stacked[2] if stacked else []
    return {'type': 'skill', 'name': ', '.join(stacked[1]) if stacked else skills[key]['name'], 'message': message,
            'display': describe_skill_invocation(message, separator=' '),
            **({'notice': t('cli.skills.skipped_missing', names=', '.join(missing))} if missing else {})}


async def _tui_read(authority, actor, ref, name, arg, before):
    """Main's TUI sidecar text for a TUI session's /status or /context read, else None;
    ``before`` (its ``pre_command``) runs once the read is accepted."""
    from gateway.session_local import authorize_local_source
    from gateway.session_policy import policy_for_source
    from gateway.session_tui_reads import run_tui_read, tui_read
    live = authority.sessions[ref.session_id]
    if authorize_local_source(authority.runner, live.source) is not True:
        return None
    policy = policy_for_source(authority.runner, live.source)
    render = tui_read(policy, name, arg)
    if render is None:
        return None
    authority.authorize(actor, ref, 'session:read')
    await before()
    return await run_tui_read(authority, ref, live, policy, render, arg)


# Messaging's running-agent escape hatches (hooks.md ``pre_command``: ``/stop``, approval controls):
# while a turn runs no plugin observer sits in front of them. Every other command that runs fires.
_ESCAPE_HATCHES = frozenset({'stop'}) | _APPROVAL_COMMANDS
_PRE_COMMAND_PENDING = 32  # one session's queued deliveries; past it a delivery is dropped (logged)
_PRE_COMMAND_TAILS = {}  # (profile, session id) -> (that session's last queued delivery, pending count)


async def _on_own_thread(fn):
    """``fn()`` on a daemon thread of its own (under the caller's contextvars), awaited on the loop: never
    the loop's shared executor, and no shared worker a callback waiting out its bound
    (``plugins.hook_callback_timeout``, enforced by the hook dispatcher: abandoned worker, suppression,
    cap) holds from another session. One session runs one delivery at a time, so this is at most one
    thread per session with a delivery in flight."""
    from agent.memory_provider import spawn_context_thread
    loop = asyncio.get_running_loop()
    done = loop.create_future()

    def settle():
        if not done.done():  # else the delivery was cancelled
            done.set_result(None)

    def run():
        try:
            fn()
        except Exception:  # fire_pre_command_hook never raises: anything here is a bug, never the caller's
            logger.exception('pre_command delivery failed')
        finally:
            try:
                loop.call_soon_threadsafe(settle)
            except RuntimeError:  # the loop closed (gateway shutdown): nobody awaits it any more
                pass
    try:
        spawn_context_thread(run, name='hermes-pre-command').start()
    except RuntimeError as exc:  # no thread available: this delivery is skipped, as the dispatcher skips
        logger.warning('pre_command delivery skipped: %s', exc)
        return
    await done


def _pre_command(authority, ref, canonical, alias, arg):
    """Queue main's ``pre_command`` observer for a recognized command typed in a local session, fired
    here for every surface (classic CLI, Ink, Desktop), so no client loads plugin code to fire it; the
    delivery task, or None when not fired. One session's deliveries fire in arrival order; the hook
    dispatcher bounds each callback, and one still running for this session (hung) is skipped for its
    later commands, never run out of order, while other sessions' deliveries go on. ``surface`` and
    ``platform`` keep main's ``cli`` on every local surface (Ink and Desktop fired it through the CLI
    slash worker). During a turn every command that still runs fires, as main's CLI did, except the
    escape hatches."""
    from gateway.run import _profile_runtime_scope
    from gateway.session_local import authorize_local_source
    live = authority.sessions[ref.session_id]
    if ((canonical in _ESCAPE_HATCHES and authority._handle(ref).execution_state != 'idle')
            or authorize_local_source(authority.runner, live.source) is not True):
        return None
    home, key = Path(authority.profile_id), (authority.profile_id, ref.session_id)
    previous, pending = _PRE_COMMAND_TAILS.get(key, (None, 0))
    if previous is not None and previous.get_loop() is not asyncio.get_running_loop():
        previous, pending = None, 0  # a retired loop's delivery (an in-process restart) never resolves on this one
    if pending >= _PRE_COMMAND_PENDING:
        logger.warning('pre_command for /%s dropped: %d deliveries already queued for this session', canonical, pending)
        return None

    def fire():  # bound to the session it fires for: a key-less inject_message from the hook lands there
        from gateway.session_context import scoped_session_key
        from hermes_cli.plugins import fire_pre_command_hook
        with _profile_runtime_scope(home), scoped_session_key(live.route):
            fire_pre_command_hook(surface='cli', command=canonical, alias_used=alias, args_raw=arg,
                                  session_key=ref.session_id, platform='cli')

    async def deliver():
        if previous is not None:
            await asyncio.wait({previous})
        await _on_own_thread(fire)

    def settle(done):
        tail, count = _PRE_COMMAND_TAILS.get(key, (None, 0))
        if tail is done:
            _PRE_COMMAND_TAILS.pop(key)
        elif count:
            _PRE_COMMAND_TAILS[key] = (tail, count - 1)

    task = asyncio.ensure_future(deliver())
    _PRE_COMMAND_TAILS[key] = (task, pending + 1)
    task.add_done_callback(settle)
    return task


async def _pre_command_before(authority, ref, canonical, alias, arg):
    """``pre_command`` before the gateway runs the command itself (``slash.exec``/``command.dispatch``)."""
    task = _pre_command(authority, ref, canonical, alias, arg)
    if task is not None:
        await asyncio.wait({task})


async def observe_command(connection, ref, params):
    """``command.observe``: a recognized command the classic CLI or Ink runs itself on this session.
    ``pre_command`` fires here, in the session's profile, after the reply: the client never waits on a
    plugin and never loads one. Plain data only (the command name as typed and its arguments)."""
    from hermes_cli.commands import resolve_command
    from hermes_cli.profiles import profile_matches_home
    authority, actor = connection.authority, connection.actor
    authority.authorize(actor, ref, 'session:read')
    name, arg = _parse(params, True)
    if params.get('profile') and not profile_matches_home(params['profile'], Path(authority.profile_id)):
        raise AuthorityRefusal('profile_mismatch')
    definition = resolve_command(name)
    if definition is None:
        raise AuthorityRefusal('unsupported_command')
    return {'queued': _pre_command(authority, ref, definition.name, name.lower(), arg) is not None}


@contextmanager
def _accepting(before):
    """``before`` as the busy dispatcher's acceptance hook: a mid-run variant that refuses its arguments
    (``/goal <new text>``) never reaches it, so a refused command fires no ``pre_command``."""
    from gateway.run_busy import BUSY_ACCEPTED
    token = BUSY_ACCEPTED.set(before)
    try:
        yield
    finally:
        BUSY_ACCEPTED.reset(token)


@contextmanager
def _session_workspace(runner, source):
    """The session's frozen terminal policy (``TERMINAL_CWD`` = its launch cwd), so ``/diff``
    reads the caller's checkout instead of the gateway process's configured directory."""
    import json
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from gateway.session_policy import policy_for_source, route_scope
    from agent.runtime_scope import bind_terminal_policy
    from terminal_backends.terminal_scope import reset_terminal_scope
    policy = policy_for_source(runner, source)
    if policy is None:
        yield
        return
    from gateway.session_authorities import active_authority
    cwd_token = set_session_cwd(policy.cwd)
    owner = getattr(active_authority(runner), 'profile_id', None)
    terminal_token = bind_terminal_policy(json.loads(policy.terminal_json), profile_home=owner)
    try:
        with route_scope(policy):
            yield
    finally:
        reset_terminal_scope(terminal_token)
        reset_session_cwd(cwd_token)


def _refuse_unsupported(connection, ref, verdict, canonical, arg, definition):
    """Raise ``unsupported_command`` (with what to use instead) for a command this session cannot run."""
    if verdict == 'refused' or (verdict == 'control' and canonical in _OWNER_COMMANDS
                                and ref.session_id in connection.subscriptions):
        raise AuthorityRefusal('unsupported_command', detail=REFUSAL_HINTS.get(
            f'{canonical} {_first_word(arg)}') or refusal_hint(canonical, definition))


def _read_command_write_form(canonical, arg, verdict):
    """A write subcommand of a command whose bare form is a reviewed read (``/usage reset``)."""
    return verdict == 'refused' and canonical in _READ_COMMANDS and bool(arg.strip())


def _interactive_skill(name):
    """The interactive skill key for *name*, else None. Unknown names stay unknown."""
    from agent.skill_commands import get_interactive_skill_commands, resolve_slash_key
    return resolve_slash_key(name, get_interactive_skill_commands())


def _owning_chat_skill(home, name):
    """The owning chat's interactive skill key for *name*, else None: its profile's skills and the
    trusted project skills of the workspace its turns run in (that profile's terminal.cwd), as the
    chat itself resolves them. Filesystem work: run off the event loop, with the profile's scope
    entered and left on the same worker thread."""
    from gateway.run import _profile_runtime_scope
    with _profile_runtime_scope(home):
        return _interactive_skill(name)


async def _admit_command_source(connection, ref, live, verdict, canonical, arg, definition, runner_command, handed_off):
    """Authorize the session source, then refuse unsupported or nonlocal writes; True for this
    runtime's local session, None for an admitted read on a nonlocal one.

    Wrong-profile LOCAL fails closed first. History mounts stay read-only. Globally refused
    and unknown commands keep their own hints. A real write or interactive skill on a
    messaging-owned session names the owning chat; a write form names only its subcommand.
    """
    from gateway.config import PLATFORMS_WITHOUT_MESSAGING_INGRESS, Platform
    from gateway.session_history_mount import is_history_mount, read_only
    from gateway.session_local import authorize_local_source, refuse_unless_local_command
    local = authorize_local_source(connection.authority.runner, live.source)
    if local is False:
        raise AuthorityRefusal('permission_denied')
    if is_history_mount(live):
        raise read_only()  # no policy or agent to run even a read command against
    if local is True:  # this runtime's own local session: main's admission, unchanged
        _refuse_unsupported(connection, ref, verdict, canonical, arg, definition)
        return True
    if live.source is None or live.source.platform == Platform.LOCAL:
        raise AuthorityRefusal('permission_denied')
    if handed_off == '':
        raise AuthorityRefusal('unsupported_command', field='cwd', detail=_UNKNOWN_FOLDER)
    if handed_off is not None:
        return None
    write_form = _read_command_write_form(canonical, arg, verdict)
    chat_owned = (canonical in _OWNING_CHAT_COMMANDS
                  and live.source.platform.value not in PLATFORMS_WITHOUT_MESSAGING_INGRESS)
    if verdict == 'refused' and not write_form and not chat_owned:
        _refuse_unsupported(connection, ref, verdict, canonical, arg, definition)
    if local is None and definition is None and runner_command is None:
        skill = await asyncio.to_thread(_owning_chat_skill, Path(connection.authority.profile_id), canonical)
        if skill is None:
            raise AuthorityRefusal('unsupported_command')
        refuse_unless_local_command(connection.authority.runner, live.source, command=skill)
    # /diff reads the session's checkout, and a nonlocal session binds none: the gateway's own
    # TERMINAL_CWD would answer with another repository's diff.
    if local is None and (verdict != 'read' or canonical in _NONLOCAL_UNREADABLE) and (
            write_form or verdict == 'control' or definition is not None or runner_command is not None):
        refuse_unless_local_command(
            connection.authority.runner, live.source,
            command=_nonlocal_command_label(canonical, arg, write_form, definition))
    return None


async def _viewer_route_entry(runner, live):
    """The messaging route's existing entry for a viewer's read, never created, reset or touched."""
    entry = await runner.async_session_store.lookup_by_session_key(live.route)
    if entry is None:
        raise AuthorityRefusal('not_found', field='session_id')
    return entry


def _nonlocal_command_label(canonical, arg, write_form, definition):
    """Name a refused write by its command, plus its subcommand only when that is one of the
    command's registered verbs: the user's own text (an email, a token) never reaches the
    refusal detail or the log lines that carry it."""
    if not write_form:
        return canonical
    word = _first_word(arg).lower()
    verbs = {*(getattr(definition, 'subcommands', None) or ()), *_UNLISTED_WRITE_VERBS.get(canonical, ())}
    return f'{canonical} {word}' if word in verbs else canonical


def _notice_only(name):
    """The rename line for a retired name (no quick alias may claim it), else None."""
    from hermes_cli.commands import retired_command_notice
    return retired_command_notice(name)


def _command_event(source, typed, files):
    from gateway.platforms.base import MessageEvent
    from gateway.platforms.event import MessageType
    from gateway.session_identity import replace_source
    if source.is_bot:
        source = replace_source(source, is_bot=False)  # the viewer asks, not the bot that wrote last
    if not files:
        return MessageEvent(text=typed, source=source)
    return MessageEvent(text=typed, source=source, message_type=MessageType.DOCUMENT,
                        media_urls=[path for path, _mime in files], media_types=[mime for _path, mime in files])


async def _command_files(authority, params, canonical, registered):
    """``slash.exec attachments`` (``prompt.submit``'s ``[{path, mime}]``: image/audio/video staged
    uploads) -> ``[(path, mime)]`` of immutable retained copies, captured under ``prompt.submit``'s
    own validation (``session_ingress_media.admit_attachments``, as ``/steer`` does) so no later change to
    a staging file reaches the agent. Only for a command in ``_ATTACHMENT_COMMANDS``; refused for any
    other command, so a named file is never dropped silently. Never the session's staged queue.
    Non-media files ride the command text as ``@file:`` refs; an empty list (a client whose files are all
    such refs) asks the same question — does the resolved command take files — and carries none."""
    if params.get('attachments') is None:
        return []
    if not registered or canonical not in _ATTACHMENT_COMMANDS:
        raise AuthorityRefusal('invalid_params', field='attachments',
                               detail=f'/{canonical} does not take attachments')
    if params['attachments'] == []:
        return []
    from gateway.session_busy_controls import steer_attachments
    paths, mimes = await steer_attachments(authority, params['attachments'])
    return list(zip(paths, mimes))


def _ask_owner(params):
    """The viewer's ``slash.exec ask_owner`` token, echoed on its command's clarify requests (``owner``)."""
    owner = params.get('ask_owner')
    return owner if isinstance(owner, str) and owner else None


async def execute_command(connection, ref, params, *, dispatch=False):
    authority, actor = connection.authority, connection.actor
    authority.authorize(actor, ref, 'session:read')
    name, arg = _parse(params, dispatch)
    from hermes_cli.commands import resolve_command
    from hermes_cli.profiles import profile_matches_home
    home = Path(authority.profile_id)
    if params.get('profile') and not profile_matches_home(params['profile'], home):
        raise AuthorityRefusal('profile_mismatch')

    from gateway.run import _profile_runtime_scope
    def resolve():
        with _profile_runtime_scope(home):
            return _resolve_alias(name, arg)
    name, arg = await asyncio.to_thread(resolve)
    if (notice := _notice_only(name)) is not None:  # the typed name, or the hop the chain stopped at
        return {'type': 'exec', 'output': notice}
    definition = resolve_command(name)
    canonical = definition.name if definition else name
    verdict = command_verdict(canonical, arg) if definition else None

    fired = []

    async def before():  # pre_command, once, for a recognized command that is about to run
        if not fired:
            fired.append(canonical)
            await _pre_command_before(authority, ref, canonical, name.lower(), arg)
    if definition is not None and (tui := await _tui_read(authority, actor, ref, canonical, arg, before)) is not None:
        return tui
    runner_command = None
    if definition is None:
        def lookup():
            with _profile_runtime_scope(home):
                return _runner_command(name)
        runner_command = await asyncio.to_thread(lookup)
    capability = ('session:read' if verdict == 'read' else
                  'session:approve' if canonical in _APPROVAL_COMMANDS else
                  'session:control' if definition or runner_command else 'session:submit')
    authority.authorize(actor, ref, capability)
    live = authority.sessions[ref.session_id]
    with _profile_runtime_scope(home):
        handed_off = await _handed_off_folder(authority, ref, runner_command)
    local = await _admit_command_source(connection, ref, live, verdict, canonical, arg, definition, runner_command, handed_off)
    pinned = await _viewer_route_entry(authority.runner, live) if (
        local is None and canonical in _ROUTE_ENTRY_READS) else None
    if capability != 'session:read':
        authority._require_admission_open()
    # Checked before ``pre_command`` fires: a refused attachment runs nothing.
    files = await _command_files(authority, params, canonical, definition is not None)
    if definition is not None and (canonical in _INFO_READS or canonical in _OWNER_COMMANDS
                                   or authority._handle(ref).execution_state == 'idle'):
        await before()  # mid-run the busy dispatcher fires it once it accepts the command (``BUSY_ACCEPTED``)
    if runner_command is not None:
        from gateway.plugin_command_choice import viewer_choices
        with (_profile_runtime_scope(home), _session_workspace(authority.runner, live.source),
              viewer_choices(live, ref.session_id, _ask_owner(params))):
            output = await _run_runner_command(
                authority.runner, live, name, arg, *runner_command, handed_off=None if local else handed_off)
        return {'type': 'exec', 'output': _text(output)}
    if definition is None:
        def build():  # in the session's folder: its trusted project skills, as its catalog lists them
            with _profile_runtime_scope(home), _session_workspace(authority.runner, live.source):
                return _skill_directive(name, arg, live.route, explicit=False)
        return await asyncio.to_thread(build)

    if canonical in _INFO_READS:
        from gateway.session_info_reads import run_info_read
        return await run_info_read(authority, live, canonical)
    if canonical in _OWNER_COMMANDS:
        from gateway.session_cron_commands import run_cron
        return await run_cron(authority, arg)

    from gateway.session_command_sink import capture
    typed = '/' + canonical + (' ' + arg if arg else '')
    event = _command_event(live.source, typed, files)
    runner = authority.runner
    prompt = None
    # Use the registry's existing busy contract, not a local approximation.
    from gateway.session_info_reads import pinned_session_entry
    with (_profile_runtime_scope(home), _session_workspace(runner, live.source), capture() as sink,
          _accepting(before), pinned_session_entry(pinned),
          capture_styles() if canonical in _STYLED_COMMANDS else nullcontext() as styles):
        if authority._handle(ref).execution_state != 'idle':
            output = await runner._dispatch_busy_slash_command(event, definition, live.route, live.source)
        elif canonical in _PROMPT_COMMANDS:
            await before()  # a no-op unless the turn ended since the check above
            handled, output = await getattr(runner, '_hm_cmd_' + canonical.replace('-', '_'))(
                event, live.source, live.route)
            if not handled:
                prompt = event.text
        else:
            await before()
            if canonical == 'reasoning':
                from gateway.run_config_loaders import GatewayConfigLoadersMixin
                from gateway.session_setting_commands import commit_reasoning_command
                await commit_reasoning_command(authority, actor, ref,
                                               *GatewayConfigLoadersMixin._parse_reasoning_command_args(arg))
            handler = runner._command_handler_table((canonical,))[canonical]
            output = await handler(event)
    if canonical in _APPROVAL_COMMANDS:
        # Settle the answered prompt for every viewer now (`approval.settled`), as approval.respond does.
        handle = authority._handle(ref)
        live.controls.snapshot(ref.session_id, handle.execution_generation
                               if handle.execution_state == 'running' else None)
    if canonical in _AUTOMATION_COMMANDS:
        from gateway.session_control_actions import publish
        publish(authority, ref.session_id)
    prompt = prompt if prompt is not None else sink.prompt
    if prompt:
        # The client submits the turn with its own durable input id; the gateway never does.
        notice = '\n'.join(filter(None, [*sink.notices, str(output or '')]))
        return {'type': 'send', 'message': prompt, 'display': sink.display or typed,
                **({'goal_resume': sink.goal_resume} if sink.goal_resume else {}),
                **({'notice': notice} if notice else {})}
    asked = canonical in _ATTACHMENT_COMMANDS and (canonical != 'loop' or params.get('attachments') is not None)
    used = {'attachments_used': sink.attachments_used} if asked else {}
    text = '\n'.join(filter(None, [*sink.notices, _text(output)]))
    if styles is None:
        return {'type': 'exec', 'output': text, **used}
    return {'type': 'exec', 'output': styles.plain(text), 'segments': styles.segments(text)}


def _text(output):
    """A handler reply as text: ``/blueprint``'s result object carries it in ``.text``."""
    return str(getattr(output, 'text', output) or '')

"""Prepare the policy-only session edits: session-scope reasoning and the workspace (Move to project).

Both rewrite the frozen LocalSessionPolicy the next turn runs under, re-bound like a model switch
(policy identity covers config/cwd, so its config-secret reference is re-fingerprinted).
"""
import asyncio
import json
from dataclasses import asdict, replace

from persistence.core.errors import AuthorityRefusal


def _rebind(authority, prepared, old, policy, **extra):
    from gateway.session_policy import bind_launch_key, launch_key
    from gateway.session_policy_credentials import recover_config_secrets
    secrets = recover_config_secrets(authority, old) if old.config_secret_ref else {}
    policy = bind_launch_key(authority, prepared['snapshot']['receipt']['session_id'], policy,
                             launch_key(authority, old), config_secrets=secrets)
    return dict(prepared, policy=asdict(policy), **extra)


async def prepare_reasoning(authority, live, payload, prepared):
    """``/reasoning <level>`` for this session: the level ``build_policy`` freezes at creation. ``None``
    (``/reasoning reset``) gives the level back to the profile."""
    from gateway.session_policy import pin_reasoning_effort, profile_config, restore_policy, unpin_reasoning
    old = restore_policy(prepared['snapshot']['receipt']['policy'])
    from hermes_cli.reasoning_persistent import is_persistent
    if is_persistent(payload['effort']):
        # Persistent is GPT-6.3 Astra's alone: measured on the route the session runs now.
        from gateway.session_mutation_model import _current_route, refuse_persistent
        _config, current = await asyncio.to_thread(_current_route, authority, live, old)
        refuse_persistent(payload['effort'], current.provider, current.model, current.base_url,
                          current.api_mode, 'payload.effort')
    frozen = old.config()
    if payload['effort'] is not None:
        pin_reasoning_effort(frozen, payload['effort'], session=True)
    else:
        # A bypass launch never reads the profile: its reset is the built-in default.
        profile = {} if old.ignore_user_config else await asyncio.to_thread(profile_config, authority)
        unpin_reasoning(frozen, profile)
    return _rebind(authority, prepared, old, replace(old, config_json=json.dumps(frozen)))


def workspace_terminal(policy, cwd, profile_home, *, elsewhere=False):
    """A group folder names a host directory. An isolated member terminal keeps its own cwd, and so does
    one that runs *elsewhere* (a plugin backend this host's folders do not exist for)."""
    from gateway.session_policy import terminal_uses_host_cwd
    from terminal_backends.terminal_scope import build_profile_terminal_scope
    terminal = json.loads(policy.terminal_json)
    if terminal_uses_host_cwd(terminal) or (policy.source != 'bot_room' and not elsewhere):
        terminal['TERMINAL_CWD'] = cwd
    elif terminal.get('TERMINAL_CWD') == policy.cwd:
        # Older moves copied the host path into the sandbox. Restore only its directory,
        # leaving the rest of the frozen backend (including its credentials) untouched.
        defaults = build_profile_terminal_scope(profile_home)
        terminal.pop('TERMINAL_CWD', None)
        if (defaults.get('TERMINAL_ENV') == terminal.get('TERMINAL_ENV')
                and not terminal_uses_host_cwd(defaults) and defaults.get('TERMINAL_CWD')):
            terminal['TERMINAL_CWD'] = defaults['TERMINAL_CWD']
    return terminal


def host_folder_refusal(authority, terminal):
    """Why *terminal* (a policy's terminal settings) cannot work in a folder of this host, or None. Off-loop:
    it may be the first to load the profile's plugins, so it waits for the external secrets a plugin's
    ``register()`` can need. A load that failed without them is not retried."""
    from gateway.session_authorities import owner_scope
    from terminal_backends.config import _BUILTIN_BACKENDS
    from terminal_backends.plugin_host import folder_pick_refusal
    backend = str(terminal.get('TERMINAL_ENV') or 'local').strip().lower()
    if backend in _BUILTIN_BACKENDS:
        return None
    with owner_scope(authority, hydrate_secrets=True):
        return folder_pick_refusal(backend)


async def prepare_workspace(authority, live, payload, prepared):
    """Move the session and any terminal that uses its host workspace. A session whose terminal runs
    elsewhere is refused, unless its own folder is gone: no turn starts without one, so it gets the new
    folder on this host while the terminal keeps its own."""
    import os
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import restore_policy, workspace_ready
    from hermes_constants import translate_cwd_for_wsl_backend
    from tui_gateway import git_probe
    old = restore_policy(prepared['snapshot']['receipt']['policy'])

    def probe():
        # Off-loop: a stat and up to three `git` spawns.
        # A room member's isolated terminal is never handed the group folder: nothing to refuse.
        refusal = None if old.source == 'bot_room' else host_folder_refusal(authority, json.loads(old.terminal_json))
        if refusal and workspace_ready(old):
            # The field tells this refusal from a bad folder: an ACP editor keeps the chat where it is.
            raise AuthorityRefusal('invalid_params', field='terminal.backend', detail=refusal)
        cwd = os.path.abspath(os.path.expanduser(translate_cwd_for_wsl_backend(payload['cwd'])))
        if not os.path.isdir(cwd):
            raise AuthorityRefusal('invalid_params')
        terminal = workspace_terminal(old, cwd, authority_persistence(authority).scope.profile_dir,
                                      elsewhere=refusal is not None)
        return cwd, git_probe.branch(cwd), git_probe.common_repo_root(cwd), terminal
    cwd, branch, root, terminal = await asyncio.to_thread(probe)
    policy = replace(old, cwd=cwd, terminal_json=json.dumps(terminal))
    return _rebind(authority, prepared, old, policy, git={'branch': branch, 'root': root})


async def apply_pending_workspace(authority, ref, live):
    """Commit the folder a ``desktop_project`` call moved the chat to while its turn ran, as the user's
    Move to project (``workspace``) on the owning principal's behalf. The drain calls this at the turn
    boundary, under the claim gate and mutation lock, beside ``apply_pending_reasoning``."""
    import logging
    import uuid
    from gateway.session_mutations import write_mutation
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import MUTATION_GUARD_REFUSALS
    cwd, live.pending_workspace = live.pending_workspace, None
    if cwd is None:
        return
    store = authority_persistence(authority)
    try:
        owner = await asyncio.to_thread(store.bindings.receipt, ref.session_id)
        row = await asyncio.to_thread(store.sessions.get, ref.session_id)
        params = {'session_id': ref.session_id, 'request_id': 'project-tool-move:' + uuid.uuid4().hex,
                  'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
                  'operation': 'workspace', 'payload': {'cwd': cwd}}
        await write_mutation(authority, ref, params, None, principal_id=owner.principal_id)
    except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
        if getattr(exc, 'reason', 'session_busy') in ('session_busy', 'unknown_execution'):
            live.pending_workspace = live.pending_workspace or cwd  # a worker still runs: the next boundary
        else:
            logging.getLogger(__name__).warning('Project move of %s not committed: %s', ref.session_id, exc.reason)
    except Exception:  # health: allow BLE001 -- before the claim: escaping would kill or wedge the drain
        logging.getLogger(__name__).exception('Project move of %s failed to commit', ref.session_id)


async def prepare_edit_policy(authority, live, payload, prepared):
    """Main's ACP modes (Default / Accept Edits / Don't Ask) as the session's frozen edit approval
    policy. Only an ACP session's edits ask an editor; selecting the current policy writes nothing."""
    from gateway.session_policy import restore_policy
    old = restore_policy(prepared['snapshot']['receipt']['policy'])
    if old.source != 'acp':
        raise AuthorityRefusal('invalid_params', field='payload.policy',
                               detail='only an ACP session has an editor edit approval policy')
    if old.edit_approval_policy == payload['policy']:
        return {'status': 'noop', 'edit_approval_policy': old.edit_approval_policy}
    return _rebind(authority, prepared, old, replace(old, edit_approval_policy=payload['policy']))


PREPARE = {'reasoning': prepare_reasoning, 'workspace': prepare_workspace, 'edit_policy': prepare_edit_policy}

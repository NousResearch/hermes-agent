"""``apps.routine.*``: a kept app's host-rendered button bound to one of the owner's existing routines.

Served by the authority only, never the legacy sidecar: who is asking comes from the connection's
server-minted grant, the same local-operator rule ``session.prune`` uses (a native ticket from this
host's private control socket holding ``session:operator``), never from anything the client sends.
A shared viewer, a browser or remote grant, a worker and a hosted-room guest are all refused before
any read. The contract's closed key set (``tui_gateway/contracts/kept_apps.py``) is the parameter
validation: a run names the app, the approved button and a request id, nothing else. The pins and
the run itself live in ``hermes_cli/kept_apps.py``.
"""
import asyncio
from functools import partial

from persistence.core.errors import AuthorityRefusal


def handlers(connection):
    return {name: partial(_call, connection, body) for name, body in _BODIES.items()}


def _require_owner(connection):
    actor = connection.actor
    if not connection.native_owner or 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied', detail='only the owner on this machine runs routines')
    if actor.profile_id != connection.authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')


async def _call(connection, body, ref, params):
    _require_owner(connection)
    from hermes_cli import kept_apps
    agent = str(connection.authority.profile_id)
    try:
        # The dispatch already entered this owner's home; the worker thread copies that context.
        return await asyncio.to_thread(body, kept_apps, params, agent)
    except kept_apps.AppNotFound as exc:
        raise AuthorityRefusal('not_found', field='id') from exc
    except kept_apps.RoutineRefused as exc:
        raise AuthorityRefusal(exc.reason, detail=str(exc)) from exc
    except ValueError as exc:
        raise AuthorityRefusal('invalid_params', detail=str(exc)) from exc
    except OSError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc


def _preview(kept_apps, params, agent):
    return kept_apps.preview_routine(params['id'], params['routine'], agent=agent)


def _bind(kept_apps, params, agent):
    return {'binding': kept_apps.bind_routine(
        params['id'], params['routine'], label=params['label'], fingerprint=params['fingerprint'],
        app_revision=params['app_revision'], agent=agent)}


def _unbind(kept_apps, params, agent):
    kept_apps.unbind_routine(params['id'], params['binding'])
    return {'ok': True}


def _list(kept_apps, params, agent):
    return {'bindings': kept_apps.list_routine_bindings(params['id'], agent=agent)}


def _run(kept_apps, params, agent):
    return {'receipt': kept_apps.run_routine(params['id'], params['binding'],
                                             request_id=params['request_id'], agent=agent)}


def _issue_bind(kept_apps, params, agent):
    return {'binding': kept_apps.bind_issue_button(
        params['id'], label=params['label'], api=params.get('api') or '', repo=params['repo'],
        app_revision=params['app_revision'], agent=agent)}


def _issue_unbind(kept_apps, params, agent):
    kept_apps.unbind_issue_button(params['id'], params['binding'])
    return {'ok': True}


def _issue_list(kept_apps, params, agent):
    return kept_apps.list_issue_buttons(params['id'], agent=agent)


def _issue_file(kept_apps, params, agent):
    return {'receipt': kept_apps.file_issue(
        params['id'], params['binding'], title=params['title'], body=params.get('body') or '',
        request_id=params['request_id'], agent=agent)}


_BODIES = {'apps.routine.preview': _preview, 'apps.routine.bind': _bind,
           'apps.routine.unbind': _unbind, 'apps.routine.list': _list, 'apps.routine.run': _run,
           'apps.issue.bind': _issue_bind, 'apps.issue.unbind': _issue_unbind,
           'apps.issue.list': _issue_list, 'apps.issue.file': _issue_file}

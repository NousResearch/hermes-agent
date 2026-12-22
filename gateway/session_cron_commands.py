"""``/cron`` on the shared gateway: the classic CLI's handler (hermes_cli/cli_cron_lines.py), run by the owner.

The profile's cron store belongs to the gateway whose ticker fires its jobs, so no client writes it. Bare
``/cron`` and ``list`` read, for every local session (main's TUI ran the same text in its slash worker). Every
other form writes the store: it runs here when the classic CLI sends it on its own command socket, and a
viewer's connection (Ink, Desktop, ACP) keeps main's refusal (gateway/session_commands.py).
"""
from __future__ import annotations

import shlex


def cron_read(tokens):
    """``'overview'`` / ``'list'`` / ``'list-all'`` for the read forms of the shlex-split ``/cron`` argument;
    None for a write."""
    if not tokens:
        return 'overview'
    if tokens[0].lower() == 'list' and set(tokens[1:]) <= {'--all', '-a'}:
        return 'list-all' if tokens[1:] else 'list'
    return None


def cron_bulk_pause(tokens) -> bool:
    """True for ``pause all`` / ``resume all`` (or ``--all``), the one ``/cron`` write a viewer's connection
    may send: the brake a user reaches for from whatever window is open. It only flips stored pause fields and
    returns at once, unlike ``run``, which waits for its job; one-job writes keep main's viewer refusal."""
    return (len(tokens) == 2 and tokens[0].lower() in {'pause', 'resume'}
            and tokens[1] in {'all', '--all'})


def _viewer_bulk_lines(arg):
    """Resolve the bare alias only in the owning profile, never on the gateway loop."""
    from hermes_cli.cli_cron_lines import _parse_cron_flags, _wants_all, pause_all_lines, resume_all_lines
    from persistence.core.errors import AuthorityRefusal

    tokens = shlex.split(arg)
    # Dispatch only the resolved bulk action, never a one-job fallback. The bulk operation
    # owns its lock so the scheduler provider is notified after that lock is released.
    if not cron_bulk_pause(tokens) or not _wants_all(tokens[0].lower(), _parse_cron_flags(tokens[1:])):
        raise AuthorityRefusal('unsupported_command', detail='Use /cron pause --all or /cron resume --all.')
    return pause_all_lines() if tokens[0].lower() == 'pause' else resume_all_lines()


async def run_cron(authority, arg, *, bulk_only=False) -> dict:
    """``/cron <arg>`` off the owner loop in the owning profile: the store is written here, never by a client."""
    from gateway.session_info_reads import owner_lines
    from hermes_cli.cli_cron_lines import cron_command_lines
    # A /cron run waits for its job, and the job's admission and execution take threads from the loop's
    # default pool (tracked_write, session_cron.execute). The wait therefore holds a thread of the runner's
    # unbounded turn pool, never one of the pool the job needs, however many runs (or Ctrl+C'd waits) pile up.
    handler = _viewer_bulk_lines if bulk_only else cron_command_lines
    return await owner_lines(authority, lambda: handler(arg),
                             getattr(authority.runner, '_run_in_executor_with_context', None))

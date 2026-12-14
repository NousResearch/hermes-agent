"""What a local chat launcher does around its client process: the command that runs this Hermes
install, and the lines printed after the client exits. Public for plugins (plugin_api.json); the
Ink launcher (``main_tui_launch.py``) uses the same functions.
"""

import os
from decimal import Decimal
from pathlib import Path

from agent.i18n import t
from agent.usage_pricing import format_cost_label


def hermes_command(args=()) -> list[str]:
    """The argv that runs this Hermes install with *args*, for a child process or a client that
    keeps it: the install's launcher file when it has one, else this interpreter with an inline
    bootstrap. It needs no extra environment (no ``PYTHONPATH``); the child serves the profile
    named by the inherited ``HERMES_HOME``. The first item is always a file a child process can
    start without a shell."""
    from hermes_cli._launchers import installation_command, runtime_command
    from hermes_cli.main import PROJECT_ROOT
    command = installation_command(PROJECT_ROOT, args)
    launcher = Path(command[0])
    if os.name != "nt" or launcher.name != "hermes":
        return command
    # Windows publishes ``hermes.exe``, or ``hermes.cmd`` when it could not make one. Neither is
    # the extensionless path, and a batch file is not startable without a shell.
    exe = launcher.with_name("hermes.exe")
    return [str(exe), *command[1:]] if exe.is_file() else runtime_command(PROJECT_ROOT, args)


# A canonical local session is keyed ``local-`` + 64 hex; main's epilogue printed 22-char stored ids.
_SHORT_RESUME_LEN = 22


def _short_resume_id(persistence, session_id: str) -> str:
    """The 22-char prefix of a canonical ``local-…`` id when it names only that session (``--resume``
    resolves a unique prefix back); every other id, or an ambiguous prefix, prints whole."""
    if not session_id.startswith("local-") or len(session_id) <= _SHORT_RESUME_LEN:
        return session_id
    short = session_id[:_SHORT_RESUME_LEN]
    from persistence.core.errors import STORE_FAILURES
    try:
        return short if persistence.sessions.resolve_id(short) == session_id else session_id
    except STORE_FAILURES:  # an unreadable store prints the whole id
        return session_id


def _branch_lineage(persistence, session) -> list:
    """*session* plus each ``/branch`` ancestor it was cut from. Main's epilogue after ``/branch`` still
    named the parent and so reported the conversation's tokens; a canonical branch child is named
    itself, and its copied history was billed on the ancestors."""
    rows, seen = [session], {session.session_id}
    while True:
        parent_id = rows[-1].model_config.get("_branched_from")
        parent = persistence.sessions.get(parent_id) if parent_id and parent_id not in seen else None
        if not parent:
            break
        seen.add(parent_id)
        rows.append(parent)
    return rows


def _print_resume_commands(command, resume_id, title, profile_flag, unsaved):
    if unsaved:
        from storage_user_copy import unsaved_exit_notice
        print(f"\n{unsaved_exit_notice(unsaved)}")
        return
    print(f"\n{t('cli.session.exit_resume_hint')}\n  {command} --resume {resume_id}{profile_flag}")
    if title:
        print(f'  {command} -c "{title}"{profile_flag}')


def _format_session_cost(rows) -> tuple[str, str]:
    """Cost line for the exit summary, summed over *rows* — the same branch lineage the
    Tokens line sums, so a ``/branch`` child reports the cost its copied history was
    billed for (its ancestors' rows).

    Each row carries what the usage rollup stamped: ``actual_cost_usd`` (settled) or
    ``estimated_cost_usd``. Rows with neither (subscription route, unpriced usage, legacy
    rows) contribute nothing, and a zero total prints no line at all — never a fabricated
    $0.00. A lineage where every priced row settled prints the settled amount; any
    estimated row in it makes the whole total an estimate.
    """
    total = 0.0
    settled = True
    for row in rows:
        raw = row.actual_cost_usd if row.actual_cost_usd is not None else row.estimated_cost_usd
        if raw is None:
            continue
        total += float(raw)
        settled = settled and row.actual_cost_usd is not None
    if total <= 0:
        return "", ""
    if settled:
        # Settled amounts carry no "~": they are not estimates. 4 dp below a cent so a
        # $0.0046 settlement never rounds to $0.00; below $0.00005 the 4-dp render would
        # read as zero, so print "$<0.0001" (mirrors format_cost_label's sub-cent guard).
        value = f"${total:.4f}" if total < 0.01 else f"${total:.2f}"
        if value == "$0.0000":
            value = "$<0.0001"
        return "Cost:", value
    return "Cost (est.):", format_cost_label(Decimal(str(total)))


def print_exit_summary(session_id: str, *, command: str, unsaved: str | None = None) -> None:
    """Print the lines a chat launcher shows after its client exits: how to resume the session
    with *command* (for example ``hermes --tui``), its id, title, message count, tokens and
    cost. Prints nothing when the profile's store has no such session or the session has no
    messages. *unsaved* (the client's latest reply was not saved; its storage cause) replaces
    the resume commands."""
    try:
        from persistence_assembly import open_persistence_reader
        from hermes_cli.config import get_hermes_home
        with open_persistence_reader(get_hermes_home()) as persistence:
            session = persistence.sessions.get(session_id)
            if not session:
                return

            title = persistence.sessions.get_title(session_id)
            resume_id = _short_resume_id(persistence, session_id)
            message_count = int(session.message_count or 0)
            if message_count == 0:
                return  # No real conversation — don't show resume info
            tokens = {k: 0 for k in ("input", "output", "cache_read", "cache_write", "reasoning")}
            lineage = _branch_lineage(persistence, session)
            for row in lineage:
                for k in tokens:
                    tokens[k] += int(getattr(row, f"{k}_tokens") or 0)
    except Exception:  # health: allow BLE001 -- the epilogue never fails the launcher
        return

    # Sessions live under the profile's HERMES_HOME — mirror cli_session_mixin::_print_exit_summary.
    from hermes_cli.profiles import get_active_profile_name
    active_profile = get_active_profile_name()
    profile_flag = "" if active_profile in ("default", "custom") else f" -p {active_profile}"
    _print_resume_commands(command, resume_id, title, profile_flag, unsaved)
    print(f"\nSession:        {resume_id}")
    if title:
        print(f"Title:          {title}")
    print(f"Messages:       {message_count}")
    print(
        "Tokens:         "
        f"{sum(tokens.values())} (in {tokens['input']}, out {tokens['output']}, "
        f"cache {tokens['cache_read'] + tokens['cache_write']}, reasoning {tokens['reasoning']})"
    )
    cost_label, cost_value = _format_session_cost(lineage)
    if cost_value:
        print(f"{cost_label:<16}{cost_value}")

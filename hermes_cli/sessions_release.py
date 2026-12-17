"""``hermes sessions release``: free a session that will never finish its turn.

★ #171456. A turn claimed and lost inside ONE epoch kept its admission row ``started``
  forever: the boot-time fence demoted only a claim from ANOTHER epoch, and the epoch only
  advances when a DIFFERENT owner takes the store. The leaked row then

    - named the dead session as in-flight work on every drain report, so a NORMAL restart
      waited for it indefinitely (a forced restart was the only way out), and
    - blocked every admission queued behind it (the FIFO refuses to claim past a ``started``
      head), so the conversation could never run again.

★ This is the three-minute disposition for that class of accident, and the operational tool
  after the automatic fix lands.

★ The CLI writes nothing: with a gateway running, the release is the OWNER's write (the same
  reason ``hermes sessions prune`` never rewrites a live store). With no gateway, there is no
  live stamp to clear, and the dead claim is settled by the store directly.

★ Fail-closed: only a session whose conversation is OVER (a deliberate boundary end) may be
  released. A live session is refused — its turn may still be running, and settling it would
  throw away a real answer.

★ Every action is audited by the owner (who, when, which session, the state before and after),
  in ``<hermes home>/logs/sessions-release.log``.
"""

from __future__ import annotations

import json
import sys


def _print_state(label, state) -> None:
    print(f"  {label}:")
    print(f"    mounted          = {state.get('mounted')}")
    print(f"    execution_generation = {state.get('execution_generation')}")
    print(f"    admission_id     = {state.get('admission_id')}")


def _release_locally(session_id: str, *, actor: str = "operator") -> int:
    """No gateway owns this home: there is no live stamp, so the dead claim is settled in the
    store directly. The owner-less path still refuses a live session."""
    # ★ The store is opened through persistence_assembly, never through the backend class
    #   (backend-imports: "persistence.sqlite is imported outside the storage layer"). The
    #   assembly owns the provider choice and the process-shared handle, so a second writer
    #   cannot appear beside the one the registry already holds.
    from persistence_assembly import open_persistence, profile_scope
    from gateway.session_release import ReleaseRefused, release_session

    scope = profile_scope()
    persistence = open_persistence(scope)
    # The handle forwards the store's API (admissions, runtime, sessions), so the release reads
    # and writes through it exactly as the owner does.
    persistence.ready()

    class _Authority:
        """The minimum an offline release needs: the store, the epoch, and no live sessions."""
        profile_id = scope.name

        def __init__(self, persistence, store):
            self._store = store
            # ★ authority_persistence() returns ``authority.persistence`` (gateway/session_persistence.py:
            #   "the storage interface handle the authority was built with") — the HANDLE, not the
            #   raw store.
            self.persistence = persistence
            # A store no owner ever took has no epoch; taking it here is what makes the
            # settle write legal (the admission fence checks the owner's epoch).
            epoch = store.runtime.current_epoch()
            self.epoch = epoch if epoch is not None else store.runtime.begin_epoch(
                instance_id="offline-release")

        @property
        def sessions(self):
            return {}

    authority = _Authority(persistence, persistence)
    try:
        result = release_session(authority, session_id, actor=actor)
    except ReleaseRefused as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    print(f"Released {session_id}")
    _print_state("before", result["before"])
    _print_state("after", result["after"])
    print(f"  stamp_cleared      = {result['stamp_cleared']}")
    print(f"  admissions_settled = {result['admissions_settled']}")
    return 0


def cmd_release(args) -> int:
    """``hermes sessions release <session-id>``."""
    session_id = args.session_id
    actor = getattr(args, "actor", None) or "operator"

    from hermes_cli.sessions_owner import live_owner
    endpoint = live_owner()
    if endpoint is None:
        return _release_locally(session_id, actor=actor)

    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.sessions_owner import owner_prune  # the same owner-RPC helper
    try:
        result = owner_prune(endpoint, session_id=session_id, actor=actor)
    except GatewayClientError as exc:
        print(f"Error: the gateway refused the release ({exc}).", file=sys.stderr)
        return 1
    print(f"Released {session_id}")
    _print_state("before", result.get("before") or {})
    _print_state("after", result.get("after") or {})
    print(f"  stamp_cleared      = {result.get('stamp_cleared')}")
    print(f"  admissions_settled = {result.get('admissions_settled')}")
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def add_release_parser(sessions_subparsers) -> None:
    from hermes_cli.subcommands._shared import add_json_flag
    parser = sessions_subparsers.add_parser(
        "release",
        help="Free a session whose turn will never finish (its claim is stuck 'started')",
        description="Clear a session's execution stamp and settle the dead claim that blocks "
            "every admission queued behind it. Only a session whose conversation is OVER (a "
            "deliberate boundary end) may be released; a live session is refused, because its "
            "turn may still be running. Every action is audited in "
            "<hermes home>/logs/sessions-release.log. With the gateway running the release is "
            "the owner's write; with none, the dead claim is settled in the store directly.")
    parser.add_argument("session_id", help="Session ID (or unique prefix) to release")
    parser.add_argument("--actor", default="operator",
                        help="Who is releasing it (recorded in the audit log)")
    add_json_flag(parser, "Also print the machine-readable result")

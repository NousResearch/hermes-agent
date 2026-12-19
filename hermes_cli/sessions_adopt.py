"""``hermes sessions adopt``: bring this profile's pre-gateway history under its gateway, as the host.

Since #106742 the profile's gateway owns its sessions. Chats written before that (main's CLI, TUI and
Desktop rows) carry no gateway receipt until one native, same-OS-user client resumes them, which
adopts them (``gateway/session_local_migration.py::adopt_legacy_session``). A Webapp browser reaches
the gateway through its dashboard mount as the login it authenticated, never natively, so it may not
make that first claim. Run this once on the host instead: it is what opening each old chat in the
native TUI or Desktop would do, and afterwards the browser continues every adopted chat through
shared operator access.
"""
from __future__ import annotations

from collections import Counter
import json
import os
import re
import sqlite3
import sys

from persistence import STORE_FAILURES

_PROGRESS_EVERY = 25

_HISTORY_BINDING_PREFIX = 'gateway.history_control.v1.'
_LOCAL_POLICY_PREFIX = 'gateway.local_policy.v1:'
_UID_SUBJECT = re.compile(r'^uid:([0-9]+)$')


def adoptable_sessions(path) -> list:
    """This store's unadopted pre-gateway local chats (session records): one compression tip each, oldest first.

    The same eligibility the owner applies on resume (``validate_legacy_row``), read-only, so the
    count a dry run reports is what an adoption run attempts. A row the owner already bound is not
    offered again, which makes a second run a no-op."""
    from gateway.session_persistence import owner_rule
    from persistence.core.errors import AuthorityRefusal
    from persistence_assembly import open_persistence_reader
    from session_rules.legacy_local import validate_legacy_row

    rule = owner_rule()
    with open_persistence_reader(path) as store:
        # Local surfaces' labels, or any label a client app chose (not a platform, automation or
        # foreign writer): validate_legacy_row judges each row; the scan keeps cron/subagent bulk out.
        scan = store.bindings.legacy_adoption_scan(rule)
        own_profile = store.sessions.store_owner()
        found, seen = [], set()
        for sid in scan.session_ids:
            tip_id = store.lineage.tip(sid)
            if tip_id in seen:
                continue
            seen.add(tip_id)
            tip = store.sessions.get(tip_id)
            if tip is None or (tip.chat_id or tip_id) in scan.marked:
                continue
            row = {'source': tip.source, 'user_id': tip.user_id, 'session_key': tip.session_key,
                   'chat_id': tip.chat_id, 'origin_json': tip.origin is not None, 'profile_name': tip.profile_name}
            try:
                # The host runs this command: judge each row for the owner the adoption resumes as, so a
                # chat a phone app stored under the dashboard login (``basic:admin``) is offered too.
                validate_legacy_row(own_profile, row, subject=rule.host_subject, rule=rule)
            except AuthorityRefusal:
                continue
            found.append(tip)
        return found


async def adopt_sessions(rows, *, report=print) -> tuple[int, Counter]:
    """Resume each row once over this host's native connection (the owner adopts it), then detach
    without ending it. ``(adopted, skipped-by-refusal)``; a row the owner refuses is skipped,
    never retried as another principal."""
    from hermes_cli.gateway_client import GatewayRPCError, connect_gateway
    from hermes_cli.web_server_boundary import _DESKTOP_ATTACHMENT_WS_MAX_BYTES

    adopted, skipped = 0, Counter()
    # The owner answers a resume with the session's whole history; a long chat outgrows the default frame.
    async with connect_gateway(max_size=_DESKTOP_ATTACHMENT_WS_MAX_BYTES) as client:
        for done, row in enumerate(rows, 1):
            try:
                snapshot = await client.rpc('session.resume', session_id=row.session_id)
            except GatewayRPCError as exc:
                skipped[_refusal(exc)] += 1
                continue
            await client.rpc('session.detach', session_id=snapshot.get('session_id') or row.session_id,
                             subscription_id=snapshot['subscription_id'])
            adopted += 1
            if done % _PROGRESS_EVERY == 0:
                report(f'  {done}/{len(rows)} …')
    return adopted, skipped


_SKIP_HINTS = {
    'launch_credentials_unavailable': 'its saved model route is gone; open it once and pick a model',
    'not_found': 'not adoptable here (another identity or profile owns it)',
}


def _refusal(exc) -> str:
    """One owner refusal as the report prints it: the reason code, then why. A field-level refusal
    (a launch directory that no longer exists) names the field and the owner's bounded detail."""
    reason, field, detail = str(exc), exc.data.get('field'), exc.data.get('detail')
    why = _SKIP_HINTS.get(reason) or (f'{field}: {detail}' if field and detail else 'refused by the gateway')
    return f'{reason} ({why})'


def _unreadable_store(exc: Exception, store: str) -> str:
    """One line for a store adopt cannot read: what is wrong and what to run. Adopt opens the store
    read-only, so it neither upgrades a store from an older release nor waits out another writer."""
    from sqlite_support import schema_not_built
    from storage_errors import is_lock_contention

    if is_lock_contention(exc):
        return f'Error: {store} is locked by another program. Close that program, then run this command again.'
    if schema_not_built(exc):
        return (f'Error: {store} is from an older Hermes and has not been upgraded ({exc}). Run '
                '`hermes sessions repair` to upgrade it (it makes a backup first), then run this command again.')
    return f'Error: could not read {store} ({exc}). Run `hermes sessions repair` to check it.'


def _from_owner_refusal(subject) -> str | None:
    """Why ``--from-owner`` may not re-own *subject*'s stamps on this host, or None when it may.

    A re-own is for the previous host's owner stamp only. On a multi-user host a ``uid:<n>`` can be
    another person, so a subject that resolves to a live local account here is refused; login and
    automation stamps are a different problem a stamp swap cannot carry between hosts."""
    from gateway.owner_identity import host_owner_subject

    match = _UID_SUBJECT.fullmatch(subject)
    if match is None:
        return (f"--from-owner re-owns a previous host's OS-user stamp (uid:<number>); '{subject}' "
                "is a login or automation stamp, which a re-own cannot carry between hosts.")
    if subject == host_owner_subject():
        return f"'{subject}' is this host's own owner subject: its stamps are already owned here."
    if os.name != 'nt':  # windows-footgun: ok — mirrors host_owner_subject's POSIX uid branch
        import pwd
        try:
            account = pwd.getpwuid(int(match.group(1))).pw_name
        except KeyError:
            return None
        return (f"'{subject}' is an existing local account on this host ({account}): those stamps "
                "would belong to another person, not to your previous self, so re-owning them is refused.")
    return None


def _reown_plan(conn, subject, new_subject):
    """What one re-own of *subject*'s stamps writes: (movable session ids, binding rewrites, rows a
    local receipt locks), read inside the caller's transaction.

    A local creation receipt's principal is hashed into its ``local-<sha256>`` session id and
    cross-checked against the row's ``user_id`` on restore, so a receipt-owner row's stamp is the
    session's identity, not a swappable ownership stamp — re-owning it alone would refuse every
    later restore. Those rows authorize a remote operator through ``session:operator`` instead
    (``session_authority.authorize``), so the swap is neither needed there nor possible.
    Admission results are history receipts addressed by admission id, never by subject: nothing
    authorizes through them, so they stay as stored."""
    receipt_owners = {key[len(_LOCAL_POLICY_PREFIX):] for (key,) in conn.execute(
        'SELECT key FROM state_meta WHERE key LIKE ?', (_LOCAL_POLICY_PREFIX + '%',))}
    rows = conn.execute('SELECT id, chat_id FROM sessions WHERE user_id=?', (subject,)).fetchall()
    movable = [row[0] for row in rows
               if row[0] not in receipt_owners and (row[1] or '') not in receipt_owners]
    rewrites = []
    for key, value in conn.execute('SELECT key, value FROM state_meta WHERE key LIKE ?',
                                   (_HISTORY_BINDING_PREFIX + '%',)):
        try:
            binding = json.loads(value)
        except ValueError:
            continue
        # Keep the binding's profile/home element; swap only the subject.
        if (isinstance(binding, list) and len(binding) == 2
                and all(isinstance(part, str) for part in binding) and binding[1] == subject):
            rewrites.append((key, json.dumps([binding[0], new_subject], separators=(',', ':'))))
    return movable, rewrites, len(rows) - len(movable)


def reown_counts(path, subject) -> Counter:
    """What ``--from-owner`` would re-write, read-only: per-kind counts, nothing written."""
    from persistence_assembly import open_persistence_reader, profile_scope

    with open_persistence_reader(path) as store:
        holder = store.sessions._store.holder()
        with holder._read_ctx() as conn:
            movable, rewrites, locked = _reown_plan(conn, subject, subject)
    return Counter(rows=len(movable), bindings=len(rewrites), receipt_locked=locked)


def reown_owner_stamps(path, subject) -> Counter:
    """Re-own every durable ownership stamp naming *subject* as this host's owner, in one
    transaction through the store's single writer (the same holder every handle on the profile
    shares, so a live gateway's writes stay serialized with this one)."""
    from gateway.owner_identity import host_owner_subject
    from persistence_assembly import open_persistence, profile_scope

    new_subject = host_owner_subject()
    with open_persistence(profile_scope(home=path.parent), eager=True) as store:
        holder = store.sessions._store.holder()

        def _do(conn):
            movable, rewrites, locked = _reown_plan(conn, subject, new_subject)
            if movable:
                conn.executemany('UPDATE sessions SET user_id=? WHERE id=?',
                                 [(new_subject, sid) for sid in movable])
            if rewrites:
                conn.executemany('UPDATE state_meta SET value=? WHERE key=?',
                                 [(value, key) for key, value in rewrites])
            return Counter(rows=len(movable), bindings=len(rewrites), receipt_locked=locked)

        return holder._execute_write(_do)


def _print_reown(counts: Counter, subject, new_subject, *, dry_run: bool) -> None:
    print(f"Re-owning stamps naming {subject} as {new_subject}:")
    print(f"  {counts['rows']} session row(s)")
    print(f"  {counts['bindings']} history binding(s)")
    if counts['receipt_locked']:
        print(f"  {counts['receipt_locked']} session row(s) left as stored: a local creation receipt "
              "owns their identity (its principal is hashed into the session id), not a swappable stamp.")
    if dry_run:
        print('Dry run: nothing was written.')


def _cmd_reown(args, path) -> int:
    from gateway.owner_identity import host_owner_subject

    for subject in args.from_owner:
        refusal = _from_owner_refusal(subject)
        if refusal is not None:
            print('Error: ' + refusal, file=sys.stderr)
            return 1
    new_subject = host_owner_subject()
    for subject in args.from_owner:
        try:
            counts = (reown_counts if args.dry_run else reown_owner_stamps)(path, subject)
        except (sqlite3.Error, *STORE_FAILURES) as exc:
            from hermes_constants import display_hermes_home
            print(_unreadable_store(exc, f'{display_hermes_home()}/state.db'), file=sys.stderr)
            return 1
        _print_reown(counts, subject, new_subject, dry_run=args.dry_run)
    return 0


def cmd_adopt(args) -> int:
    import asyncio
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_constants import display_hermes_home, get_hermes_home

    path = get_hermes_home() / 'state.db'
    if not path.exists():
        print(f'No session database at {display_hermes_home()}/state.db (nothing to adopt).')
        return 0
    if getattr(args, 'from_owner', None):
        return _cmd_reown(args, path)
    try:
        rows = adoptable_sessions(path)
    except (sqlite3.Error, *STORE_FAILURES) as exc:
        print(_unreadable_store(exc, f'{display_hermes_home()}/state.db'), file=sys.stderr)
        return 1
    if not rows:
        print('Nothing to adopt: every local chat in this profile already belongs to its gateway.')
        return 0
    counts = Counter(row.source for row in rows)
    print(f"{len(rows)} pre-gateway chat(s) to adopt ({', '.join(f'{n} {s}' for s, n in sorted(counts.items()))}).")
    if args.dry_run:
        print('Dry run: nothing was adopted.')
        return 0
    try:
        adopted, skipped = asyncio.run(adopt_sessions(rows))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else 'Gateway connection/read failed'
        print('Error: ' + message, file=sys.stderr)
        return 1
    print(f'Adopted {adopted} chat(s).')
    for refusal, count in sorted(skipped.items()):
        print(f'Skipped {count}: {refusal}.')
    return 0


def add_adopt_parser(sessions_subparsers) -> None:
    parser = sessions_subparsers.add_parser(
        'adopt', help="Bring this profile's pre-gateway chats under its gateway (run on the host)",
        description="Chats written before the gateway owned sessions become gateway sessions the first "
            "time a native client on this host opens them. This adopts them all at once, so remote "
            "clients such as the Webapp can continue them. Run it as the gateway's OS user; use "
            "`hermes -p <profile> sessions adopt` for another profile.")
    parser.add_argument('--dry-run', action='store_true', help='Only count what would be adopted')
    parser.add_argument('--from-owner', action='append', metavar='SUBJECT',
        help="Re-own the durable ownership stamps naming SUBJECT (a previous host's uid:<number>, "
            "from moving this Hermes home from another machine) as this host's owner, in one "
            "transaction, instead of adopting pre-gateway chats. Refuses a subject that is an "
            "existing local account on this host; with --dry-run it prints the counts per record "
            "kind and writes nothing. Repeatable for several previous hosts.")

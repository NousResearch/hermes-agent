"""Rekey a renamed profile's durable identity (#111926), and purge a deleted profile's (#112727).

``rename_profile`` moves ``profiles/<old>/`` to ``profiles/<new>/`` so row DATA travels with the
directory, but several identities are derived from the old name or absolute path and do not:
``agent:<old>:*`` session-key namespaces (routing index + the profile's own ``sessions`` rows),
``sessions.profile_name``, ``gateway_heartbeats.profile``, ``delivery_obligations``, the legacy
``sessions.json`` routing mirror, and checkpoint project refs/metadata/ledgers keyed by the
absolute workdir path. Left alone, routing resolves to a profile that no longer exists and
profile-local `/rollback` history disappears under the new path.

The same identity has to be *purged* when a profile is deleted — the mirror image of the rekey,
and ``delete_profile`` calls :func:`purge_profile_identity` for it.

Ownership decides who rewrites: a live multiplexer holds the routing index in memory
(``SessionStore._entries``) and writes it back periodically, so a CLI-side DB rewrite would be
clobbered on its next save — the CLI delegates the rename to the ``migrate-profile-identity``
control verb and the delete to the delete-only ``purge-profile-identity`` verb. Neither runs inside
``_unserve_profile()``: that hook fires for every name leaving the served set, and a rename's old
name leaves it exactly like a deleted one, so identity must survive it for the rekey that follows.
With no live multiplexer nothing else holds the store and the durable rewrite is safe here.
Checkpoint project state has no live in-memory owner and is rekeyed locally after the directory move.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


def migrate_profile_identity(old_name: str, new_name: str) -> bool:
    """Retry the durable identity migration of a rename that already completed.

    ``rename_profile`` runs the migration itself; this is the standalone retry behind
    ``hermes profile migrate-identity <old> <new>`` for when that attempt failed. The rename
    cannot simply be repeated — ``profiles/<old>`` is gone — and the identity to migrate is read
    from rows/metadata that still name the old profile or old absolute workdir, so only the new
    profile has to exist here.

    A live multiplexer holds the routing index in memory and therefore stays the owner of that
    portion of the migration (the CLI delegates to its control verb); checkpoint identity and,
    with no live multiplexer, session identity are durable-only and safe to rewrite here.
    Idempotent: re-running a completed migration succeeds with nothing left to rekey. Returns True
    when all applicable identity was migrated, False when any durable migration failed or a live
    gateway would not accept the routing migration.
    """
    from hermes_cli.profiles import _canon_valid, _live_default_multiplexer, _unknown_profile_error, get_profile_dir
    old_canon = _canon_valid(old_name)
    new_canon = _canon_valid(new_name)
    if "default" in (old_canon, new_canon):
        raise ValueError("Identity migration applies to named profiles only.")
    if not get_profile_dir(new_canon).is_dir():
        raise _unknown_profile_error(new_canon)
    return _migrate_profile_identity(old_canon, new_canon, _live_default_multiplexer())


def purge_profile_identity(profile: str) -> bool:
    """Purge a deleted profile's session/routing identity from the durable stores (#111926).

    The mirror of :func:`migrate_profile_identity`: a rename must rekey a profile's identity, a
    delete must purge it. ``agent:<name>:*`` routing keys, ``gateway_heartbeats.profile`` and
    ``delivery_obligations`` rows are bookkeeping for a profile that no longer exists; left behind,
    every inbound event on a chat keyed to the deleted name enters the routing index, resolves a
    profile whose directory is gone, and logs ``Profile '<name>' does not exist`` on each event.

    A live multiplexer holds that index in memory and writes it back periodically, so it owns the
    purge exactly as it owns the rename migration: the delete path asks it through the
    ``purge-profile-identity`` control verb and treats the answer as the settlement — a gateway that
    times out, predates the verb, or fails the purge is reported with a retry command instead of
    being silently assumed. With no live multiplexer nothing else holds the store and the durable
    delete happens here. Session history rows are not part of this purge — it settles identity only.
    Refuses a name that is a live profile again: the purge keys off the name alone, so a same-name
    profile created after the delete (the very case a failed settlement leaves behind) would
    otherwise have the new incarnation's routing/heartbeat identity deleted from under it. The
    delete path tombstones the directory before calling this, so the guard never blocks it; that
    tombstoned home's own store is left to the directory removal, never reopened.
    Idempotent: purging an already-purged profile succeeds. Returns False only when the identity was
    not settled — by this process or by the live gateway.
    """
    from hermes_cli.profiles import _canon_valid, _live_default_multiplexer, profile_exists
    canon = _canon_valid(profile)
    if canon == "default":
        raise ValueError("Identity purge applies to named profiles only.")
    if profile_exists(canon):
        raise ValueError(
            f"Profile '{canon}' exists; purge-identity only settles the identity of a delete that "
            "has already completed.")
    return _purge_profile_identity(canon, _live_default_multiplexer())


def _purge_profile_identity(canon: str, live_mux: bool) -> bool:
    """Purge deleted-profile identity without racing a live gateway's in-memory routing index.

    Returns True when the identity was purged — by the gateway's control verb, or by this process's
    durable delete when no gateway holds the store — and False when a live gateway did not accept
    it. Never fatal to the delete, which has already happened by this point.
    """
    if live_mux:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
        try:
            from gateway.control_socket import purge_gateway_profile_identity
            answer = purge_gateway_profile_identity(root, canon)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(answer, dict) and answer.get("ok") is True:
                return True
            reason = _control_answer_failure(answer)
            if answer is None and _gateway_accepts_profile_identity_verb(root):
                reason += (" — the gateway is running but does not implement "
                           "'purge-profile-identity' (an older process than this CLI)")
        print(
            "⚠ Profile was deleted, but the live gateway could not purge its session identity"
            f" ({reason}). Restart the gateway, then run:\n"
            f"    hermes profile purge-identity {canon}",
            file=sys.stderr)
        return False

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_default_hermes_root, named_profile_is_deleted
    from persistence_assembly import open_persistence, profile_scope, store_exists, store_location
    root = get_default_hermes_root()
    profile_home = get_profile_dir(canon)
    scopes = [profile_scope(home=root)]
    # The delete tombstones the home before this purge, and the resurrection guard refuses to
    # reopen a tombstoned home's store; its rows go with the directory, so only the root store
    # holds identity that outlives the delete.
    if not named_profile_is_deleted(profile_home):
        scopes.append(profile_scope(home=profile_home))
    purged = True
    for scope in scopes:
        if not store_exists(scope):
            continue
        store = None
        try:
            store = open_persistence(scope)
            store.profile_identity.purge_profile(canon)
        except Exception as exc:
            purged = False
            print(
                f"⚠ Profile was deleted, but identity purge failed for {store_location(scope) or scope.profile_dir}: "
                f"{_store_error_text(exc)}",
                file=sys.stderr)
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    store.close()
    return purged


def _store_error_text(exc: Exception) -> str:
    """``<class>: <message>`` for a failed identity rewrite, naming the class the store raised underneath: a
    collision is a ``ValueError``, a store failure the SQLite error the storage error chains."""
    from persistence import ProfileIdentityCollision
    from storage_user_copy import error_type_name
    name = ValueError.__name__ if isinstance(exc, ProfileIdentityCollision) else error_type_name(exc)
    return f"{name}: {exc}"


def _control_answer_failure(answer) -> str:
    """Why a control-socket answer is not a success. Keeps the raw answer when the payload carries
    no reason field, so a malformed or old-gateway response stays diagnosable instead of
    collapsing into a generic warning."""
    if isinstance(answer, dict):
        failure = answer.get("error") or answer.get("message") or answer.get("detail")
        return str(failure) if failure else repr(answer)
    if answer is not None:
        return repr(answer)
    return "no response from gateway control socket"


def _gateway_accepts_profile_identity_verb(root: Path) -> bool:
    """True when the gateway at *root* answers a verb it has always had. Distinguishes a failed
    migration verb caused by an older gateway process from one caused by no gateway at all."""
    try:
        from gateway.control_socket import identify_gateway
        return identify_gateway(root) is not None
    except Exception:
        return False


def _migrate_checkpoint_identity(old_canon: str, new_canon: str) -> bool:
    """Rekey checkpoint projects whose absolute workdirs moved with the profile directory."""
    from hermes_cli.profiles import get_profile_dir
    from agent.checkpoints.manager_profile_rename import migrate_profile_checkpoint_projects

    old_dir = get_profile_dir(old_canon)
    new_dir = get_profile_dir(new_canon)
    result = migrate_profile_checkpoint_projects(old_dir, new_dir)
    if result["migrated"]:
        print(f"✓ Checkpoint identity updated: {result['migrated']} project(s)")
    if not result["errors"]:
        return True
    print(
        "⚠ Profile was renamed, but checkpoint identity migration failed for "
        f"{result['errors']} project(s). Retry with:\n"
        f"    hermes profile migrate-identity {old_canon} {new_canon}",
        file=sys.stderr,
    )
    return False


def _migrate_kanban_board_owners(old_canon: str, new_canon: str) -> bool:
    """Re-point shared Kanban boards whose project the renamed agent owns (``project_profile``):
    the project moved with the agent's ``projects.db``, and a stale owner refuses new tasks."""
    from hermes_cli.kanban_db_boards import retarget_project_owner
    try:
        changed = retarget_project_owner(old_canon, new_canon)
    except OSError as exc:
        print(
            f"⚠ Profile was renamed, but Kanban board project owners were not updated ({exc}). Retry with:\n"
            f"    hermes profile migrate-identity {old_canon} {new_canon}",
            file=sys.stderr)
        return False
    if changed:
        print(f"✓ Kanban board project owner updated: {', '.join(changed)}")
    return True


def _migrate_profile_identity(old_canon: str, new_canon: str, live_mux: bool) -> bool:
    """Rekey renamed-profile identity without racing a live gateway's in-memory routing index.

    Returns True when every applicable identity was migrated. Session/routing identity is handled
    by the gateway's control verb when it owns the live store, otherwise by this process; checkpoint
    project identity is always durable-only. Never fatal to the rename, which has already happened
    by this point.
    """
    checkpoint_migrated = _migrate_checkpoint_identity(old_canon, new_canon)
    checkpoint_migrated = _migrate_kanban_board_owners(old_canon, new_canon) and checkpoint_migrated

    if live_mux:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
        try:
            from gateway.control_socket import migrate_gateway_profile_identity
            answer = migrate_gateway_profile_identity(root, old_canon, new_canon)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(answer, dict) and answer.get("ok") is True:
                return checkpoint_migrated
            reason = _control_answer_failure(answer)
            if answer is None and _gateway_accepts_profile_identity_verb(root):
                reason += (" — the gateway is running but does not implement "
                           "'migrate-profile-identity' (an older process than this CLI)")
        print(
            "⚠ Profile was renamed, but the live gateway could not migrate session identity"
            f" ({reason}). Restart the gateway, then run:\n"
            f"    hermes profile migrate-identity {old_canon} {new_canon}",
            file=sys.stderr)
        return False

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_default_hermes_root
    from persistence_assembly import open_persistence, profile_scope, store_exists, store_location
    root = get_default_hermes_root()
    migrated = checkpoint_migrated
    root_scope = profile_scope(home=root)
    root_routing_settled = True  # No root store leaves only the legacy mirror to migrate.
    for scope in (root_scope, profile_scope(home=get_profile_dir(new_canon))):
        if not store_exists(scope):
            continue
        store = None
        try:
            store = open_persistence(scope)
            store.profile_identity.rekey_profile(old_canon, new_canon)
        except Exception as exc:
            migrated = False
            if scope is root_scope:
                root_routing_settled = False
            print(
                f"⚠ Profile was renamed, but identity migration failed for {store_location(scope) or scope.profile_dir}: "
                f"{_store_error_text(exc)}",
                file=sys.stderr)
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    store.close()
    if root_routing_settled and not _rekey_sessions_json_mirror(root, old_canon, new_canon):
        migrated = False
    return migrated


def _rekey_sessions_json_mirror(root: Path, old_canon: str, new_canon: str) -> bool:
    """Rekey the root gateway's legacy ``sessions.json`` routing mirror on a durable rename (#157580).

    The mirror is a second routing copy: at the next gateway boot
    ``SessionStore._import_legacy_sessions_json_into`` folds every mirror key the DB lacks back into
    the live index, so a durable-only rename that rekeys ``state.db`` but not the mirror leaves
    ``agent:<old>:*`` keys to be re-imported (and warned about) on every boot. A live gateway
    needs no help here — its ``rekey_profile_routing`` save rewrites the mirror from the index.

    Only the key namespace and the entry's runtime profile (``session_key`` / ``origin.profile``)
    move; ``transport_profile`` names the receiving bot, not the runtime profile, and stays.
    ``_``-prefixed sentinels and other profiles' entries are preserved verbatim. When the mirror
    already carries the new key, the old copy is dropped — the rekeyed DB is authoritative and a
    gateway save will rewrite the mirror from it. Returns False (with a warning naming the file)
    when the mirror could not be read or written, so the rename reports the settlement as pending
    instead of a clean success.
    """
    if old_canon == new_canon:
        return True
    sessions_file = root / "sessions" / "sessions.json"
    try:
        # Only gateway.json supplies sessions_dir to GatewayConfig.from_dict. Read the
        # root layer directly: the full loader targets the caller and activates plugins.
        from gateway.config_loader import load_legacy_gateway_json

        config = load_legacy_gateway_json(root)
        if isinstance(config, dict) and "sessions_dir" in config:
            sessions_file = Path(config["sessions_dir"]) / "sessions.json"
        if not sessions_file.exists():
            return True
        data = json.loads(sessions_file.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("sessions.json root is not an object")
        from gateway.session import _session_key_namespace
        from utils import atomic_json_write

        old_ns, new_ns = f"{_session_key_namespace(old_canon)}:", f"{_session_key_namespace(new_canon)}:"
        rekeyed: dict = {}
        changed = False
        for key, value in data.items():
            if key.startswith("_") or not key.startswith(old_ns):
                rekeyed[key] = value
                continue
            changed = True
            new_key = new_ns + key[len(old_ns):]
            if new_key in rekeyed or new_key in data:
                continue  # already migrated copy wins; the DB rekey is authoritative
            if isinstance(value, dict):
                value = dict(value)
                session_key = value.get("session_key")
                if isinstance(session_key, str) and session_key.startswith(old_ns):
                    value["session_key"] = new_ns + session_key[len(old_ns):]
                origin = value.get("origin")
                if isinstance(origin, dict) and origin.get("profile") == old_canon:
                    value["origin"] = {**origin, "profile": new_canon}
            rekeyed[new_key] = value
        if changed:
            atomic_json_write(sessions_file, rekeyed, mode=0o600)
    except Exception as exc:  # health: allow BLE001 -- a mirror read/write failure reports the rename as pending, never crashes it
        print(
            f"⚠ Profile was renamed, but the sessions.json routing mirror could not be rekeyed "
            f"for {sessions_file}: {type(exc).__name__}: {exc}",
            file=sys.stderr)
        return False
    return True


def _record_profile_rename(new_dir: Path, old_canon: str) -> None:
    """Append ``old_canon`` to the renamed profile's ``previous_names`` history.
    Best-effort: never raises, so a metadata write failure cannot fail the rename.

    Only reached for a real slug change — ``rename_profile`` returns early for the
    default profile (display-name only) and refuses ``old == new`` (target exists)."""
    from hermes_cli import profiles as _profiles
    try:
        history = _profiles.read_profile_meta(new_dir).get("previous_names") or []
        if old_canon not in history:
            history = [*history, old_canon]
        _profiles.write_profile_meta(new_dir, previous_names=history)
    except Exception as exc:  # unwritable / corrupt profile.yaml — history is advisory
        _profiles.logger.debug("profile rename: could not record previous name %r in %s: %s", old_canon, new_dir, exc)

"""Coordinate one pool opener per installed owner and provider."""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.pool_open_memory import (
    ANTHROPIC,
    AUTH,
    SINGLETONS,
    Memory,
    Work,
    auth_document,
    custom_entries,
    diagnostic_copy_needed,
    env_candidates,
    env_value,
    export,
    mapping,
    merge_status,
    provider_env_inputs,
    read_config,
    read_env,
    read_pkce,
    reconcile,
    save_auth,
    typed,
)
from hermes_upgrade.routines import (
    oauth_consolidate_forks as fork_0211,
)
from hermes_upgrade.routines import (
    pool_normalize_auth_type,
    pool_normalize_priorities,
    pool_prune_borrowed_grants,
    pool_reconcile_seeds,
    pool_seed_custom,
    pool_strip_borrowed_secrets,
)

FORK_TARGETS = frozenset({"0.21.1", "0.21.2", "0.21.3", "0.21.4", "0.21.5"})

VARIANTS = (
    *fork_0211.VARIANTS,
    *pool_normalize_auth_type.VARIANTS,
    *pool_strip_borrowed_secrets.VARIANTS,
    *pool_reconcile_seeds.VARIANTS,
    *pool_seed_custom.VARIANTS,
    *pool_prune_borrowed_grants.VARIANTS,
    *pool_normalize_priorities.VARIANTS,
)


def _members(ctx: StepContext) -> Iterator[Member]:
    seen = set()
    for home in ctx.homes:
        if home.id in ctx.held:
            continue
        try:
            info = home.info(AUTH)
        except OSError:
            yield Member(home, AUTH)
            continue
        if info and info.ino is not None:
            identity = (info.dev, info.ino)
            if identity in seen:
                continue
            seen.add(identity)
        doc = auth_document(home, ctx.target)
        if doc is None:
            yield Member(home, AUTH)
            continue
        pool = mapping(doc.get("credential_pool"))
        providers = mapping(doc.get("providers"))
        cfg = read_config(home, ctx.target)
        env = read_env(home)
        ordered = dict.fromkeys(
            [
                *pool,
                *(key for key in providers if key in SINGLETONS),
                *(
                    key
                    for key, (names, _, _) in provider_env_inputs(ctx.target).items()
                    if any(env_value(env, name) for name in env_candidates(names, [], env, ctx.target))
                ),
                *custom_entries(cfg, ctx.target),
            ]
        )
        if home.is_file(ANTHROPIC):
            ordered["anthropic"] = None
        for key in ordered:
            if key and key == key.strip().lower():
                yield Member(home, f"{AUTH}#{key}")


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    if member.key != AUTH:
        yield Member(member.home, AUTH)
        provider = member.key.partition("#")[2]
        if ctx.target in FORK_TARGETS and not member.home.is_root and provider in fork_0211.SINGLE_USE:
            yield Member(ctx.root, member.key)
            yield Member(ctx.root, AUTH)
            if provider == "anthropic":
                yield Member(member.home, ANTHROPIC)
                yield Member(ctx.root, ANTHROPIC)
    elif diagnostic_copy_needed(member.home, ctx.target):
        yield Member(member.home, "auth.json.corrupt")


def _row_supported(row: object) -> bool:
    if not isinstance(row, dict):
        return False
    try:
        hash(row.get("id"))
        return not row.get("source") or isinstance(row["source"], str)
    except TypeError:
        return False


# Copied from hermes-agent v2026.9.11 hermes_cli/auth.py:767-784; changes: staged documents.
def effective_block(local: dict, root: dict | None, provider: str) -> dict | None:
    for document in (local, root):
        block = mapping(mapping(document).get("providers")).get(provider)
        if isinstance(block, dict):
            return block
    return None


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3115-3177 and
# hermes_cli/auth.py:1322-1352,1688-1752; changes: one staged save, omit lock/logging, no fallback writes.
@contextmanager
def _open(ctx: StepContext, member: Member, write: bool, machine: Machine) -> Iterator[tuple[Work, Memory]]:
    home = member.home
    provider = member.key.partition("#")[2]
    doc = auth_document(home, ctx.target)
    if doc is None:
        yield (
            Work(provider, {}, [], []),
            Memory(damage=True, diagnostic=diagnostic_copy_needed(home, ctx.target)),
        )
        return
    pool = mapping(doc.get("credential_pool"))
    raw = pool.get(provider)
    raw = raw if isinstance(raw, list) else []
    if not all(map(_row_supported, raw)):
        yield Work(provider, doc, [], []), Memory(damage=True)
        return
    root_doc = auth_document(ctx.root, ctx.target) if not home.is_root else {}
    fallback = mapping(mapping(root_doc).get("credential_pool")).get(provider) if not raw else None
    cfg = read_config(home, ctx.target)
    singleton = read_pkce(home) if provider == "anthropic" else effective_block(doc, root_doc, provider)
    work = Work(provider, doc, raw, [typed(row, provider, machine, ctx.target) for row in raw])
    memory = Memory(
        cfg,
        read_env(home),
        custom_entries(cfg, ctx.target),
        singleton if isinstance(singleton, dict) else None,
        bool(isinstance(fallback, list) and fallback),
        env_inputs=provider_env_inputs(ctx.target),
    )
    state = PassState(ctx.target, home, member.key, memory, ctx, machine)
    if ctx.target in FORK_TARGETS:
        fork = fork_0211.project(work, state)
        memory.fork = fork
        if fork is not None and not fork.damaged:
            doc = work.doc = fork.local
            pool = mapping(doc.get("credential_pool"))
            raw = work.raw_rows = fork_0211.rows(doc, provider)
            work.raw_rows = [row for row in raw if not any(row is kept for kept in fork.protected_rows)]
            work.rows = [typed(row, provider, machine, ctx.target) for row in work.raw_rows]
            memory.fallback_update_only = not raw
            memory.fallback_rows = not raw and bool(fork_0211.rows(fork.root, provider))
            if memory.fallback_update_only:
                raw = fork_0211.rows(fork.root, provider)
                if not all(map(_row_supported, raw)):
                    fork.damaged = True
                    raw = []
                work.rows = [typed(row, provider, machine, ctx.target) for row in raw]
            if fork.drop_local_singleton:
                memory.singleton = {}
            elif provider != "anthropic":
                memory.singleton = effective_block(doc, fork.root, provider)
    yield work, memory


def _save(work: Work, state: PassState[Memory], stopped: bool) -> None:
    if stopped or state.held:
        return
    ctx, home, machine, memory = state.ctx, state.home, state.machine, state.extra
    provider, doc, raw = work.provider, work.doc, work.raw_rows
    pool = mapping(doc.get("credential_pool"))
    if memory.fork is not None and not memory.fork.damaged:
        raw = fork_0211.rows(memory.fork.root if memory.fallback_update_only else doc, provider)
    if memory.fork is not None:
        fork_0211.publish(state)
    if memory.fork is not None and memory.fork.block_adopted and not memory.fallback_update_only:
        root_member = Member(ctx.root, state.key)
        with _open(ctx, root_member, True, machine) as (root_work, root_memory):
            root_state = PassState(ctx.target, ctx.root, state.key, root_memory, ctx, machine)
            if not root_memory.damage:
                root_work.dirty |= reconcile(root_work, root_state, apply=True, fingerprint_rotation=True)
                _save(root_work, root_state, False)
    if not work.dirty:
        return
    disk = {row["id"]: row for row in raw if row.get("id")}
    rows = []
    for row in sorted(work.rows, key=lambda row: row["priority"]):
        if "id" not in row:
            row["id"] = machine.new_uuid_hex()[:6]
        exported = export(row, provider, ctx.target)
        rows.append(
            exported
            if memory.fallback_update_only
            else merge_status(exported, disk.get(row["id"], {}), state)
        )
    if memory.fork is not None:
        rows.extend(memory.fork.protected_rows)
    if rows == raw:
        return
    if memory.fallback_update_only and memory.fork is not None:
        incoming = {row["id"]: row for row in rows if row.get("id")}
        merged = [
            merge_status(incoming[row["id"]], row, state) if row.get("id") in incoming else row for row in raw
        ]
        if merged == raw:
            return
        home = ctx.root
        doc = memory.fork.root
        pool = mapping(doc.get("credential_pool"))
        rows = merged
    doc["credential_pool"] = {**pool, provider: rows}
    save_auth(home, doc, state)


def _undated_forks(ctx: StepContext) -> Iterator[str]:
    if ctx.target != "0.21.1":
        return
    machine = Machine.current()
    for member in _members(ctx):
        if member.home.is_root or member.key.partition("#")[2] not in fork_0211.SINGLE_USE:
            continue
        with _open(ctx, member, False, machine) as (_, memory):
            if memory.fork is not None and memory.fork.ambiguous:
                yield member.home.id + ":" + member.key


NOTICES = {"credentials-grant-era": NoticePredicate(entries=_undated_forks)}

BINDING = Binding(_open, members=_members, writes=_writes, save=_save)

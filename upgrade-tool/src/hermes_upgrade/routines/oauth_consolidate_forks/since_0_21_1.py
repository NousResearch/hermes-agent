"""Project a 0.21.1 grant heal before opening the profile pool."""

import base64
import json

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib.writers import jsonfiles
from hermes_upgrade.passes.pool_open_memory import (
    ANTHROPIC,
    AUTH,
    Fork,
    State,
    Work,
    auth_document,
    mapping,
    persisted_status_fields,
    read_pkce,
    save_auth,
    stop_damaged,
    text,
    timestamp,
)

SINGLE_USE = frozenset({"anthropic", "openai-codex", "xai-oauth"})
TOKEN_FIELDS = ("access_token", "refresh_token", "expires_at", "expires_at_ms", "last_refresh")


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:35-47; changes: inline checks.
def oauth(row: object) -> bool:
    return isinstance(row, dict) and (
        str(row.get("auth_type") or "").strip().lower() == "oauth"
        or bool(str(row.get("refresh_token") or "").strip())
        or str(row.get("access_token") or "").startswith("sk-ant-oat")
    )


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:46-47; changes: none.
def pkce(row: dict) -> bool:
    return str(row.get("source") or "").endswith("hermes_pkce")


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_constants.py:157-167; changes: narrow parse exceptions.
def claims(token: object) -> dict:
    if not isinstance(token, str) or token.count(".") != 2:
        return {}
    part = token.split(".")[1]
    try:
        return mapping(json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))))
    except ValueError, RecursionError:
        return {}


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:150-183; changes: injected zone.
def identity(row: dict) -> str:
    for key in ("access_token", "id_token"):
        payload = claims(row.get(key))
        account = mapping(payload.get("https://api.openai.com/auth")).get("chatgpt_account_id")
        for value in (account, payload.get("sub"), payload.get("email")):
            if ident := text(value):
                return ident
    return ""


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:171-183; changes: inject local zone.
def freshness(row: dict, state: State) -> float:
    machine = state.machine
    candidates = (timestamp(row.get(key), machine) for key in ("expires_at_ms", "expires_at", "last_refresh"))
    best = max((value for value in candidates if value), default=0.0)
    return best or timestamp(claims(row.get("access_token")).get("exp"), machine) or 0.0


# 0.21.2 comparison: v2026.9.11 hermes_cli/auth_oauth_grants.py:270-292 removes account-only matches.
# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:186-221; changes: label A08 fallback.
def counterpart(row: dict, rows: list, *, strict: bool = False) -> tuple[int | None, bool]:
    indexed = [(i, root) for i, root in enumerate(rows) if oauth(root)]
    for i, root in indexed:
        if row.get("id") and root.get("id") == row["id"]:
            return i, False
    ident = "" if strict else identity(row)
    for i, root in indexed:
        if ident and identity(root) == ident:
            return i, False
    for key in ("refresh_token", "access_token"):
        for i, root in indexed:
            if text(row.get(key)) and row[key] == root.get(key):
                return i, False
    if strict:
        return None, False
    return next(((i, True) for i, root in indexed if not ident or not identity(root)), (None, False))


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:224-233; changes: compare freshness here.
def adopt(target: dict, winner: dict, state: State) -> dict:
    if not freshness(winner, state) > freshness(target, state):
        return target
    result = target.copy()
    for key in TOKEN_FIELDS:
        if winner.get(key) is None:
            result.pop(key, None)
        else:
            result[key] = winner[key]
    result.update(dict.fromkeys(persisted_status_fields(state.target)))
    return result


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:310-314; changes: return rows only.
def rows(document: dict, provider: str) -> list:
    pool = mapping(document.get("credential_pool")).get(provider)
    return pool if isinstance(pool, list) else []


# Original: compare the engine view's physical identities instead of opening host paths.
def same_file(local: HomeView, root: HomeView, path: str) -> bool:
    left, right = local.info(path), root.info(path)
    return bool(left and right and left.ino is not None and (left.dev, left.ino) == (right.dev, right.ino))


# v2026.9.11 hermes_cli/auth_oauth_grants.py:345-382 accepts row-proven lineage in the block join.
# A08 also protects undatable device blocks from the broad fallback.
# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:274-300; changes: add era gate.
def heal_block(fork: Fork, provider: str, state: State, dated: bool, lineage: bool = False) -> None:
    if provider == "anthropic":
        return
    local, root = mapping(fork.local.get("providers")), mapping(fork.root.get("providers"))
    left, right = mapping(local.get(provider)), mapping(root.get(provider))
    if not left or not right:
        return
    p = {**mapping(left.get("tokens")), "last_refresh": left.get("last_refresh")}
    r = {**mapping(right.get("tokens")), "last_refresh": right.get("last_refresh")}
    shared = any(p.get(key) and p.get(key) == r.get(key) for key in TOKEN_FIELDS[:2])
    if state.target != "0.21.1":
        if not (lineage or shared):
            return
    else:
        pi, ri = identity(p), identity(r)
        if pi and ri and pi != ri:
            return
        if not (dated or shared or (pi and pi == ri)):
            fork.ambiguous = True
            return
        # A32: two blocks with distinct material and one account identity are two sign-ins of
        # one account; v2026.9.7 G:274-300,379-387 folds them like rows (P4-06 (b)).
        fork.account_fold |= not shared and bool(pi) and pi == ri
    if freshness(p, state) > freshness(r, state):
        root[provider] = left.copy()
        fork.root_changed = fork.block_adopted = True
    del local[provider]
    fork.local_changed = True


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:237-248; changes: shared reader.
def singleton_row(home: HomeView) -> dict | None:
    payload = read_pkce(home)
    if not payload or not str(payload.get("accessToken") or "").strip():
        return None
    return {
        "access_token": payload.get("accessToken"),
        "refresh_token": payload.get("refreshToken"),
        "expires_at_ms": payload.get("expiresAt"),
    }


# Match the lock-held scan initiated at v2026.9.7 hermes_cli/auth_oauth_grants.py:461-529.
# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:324-440; changes: dry run only.
def project(
    work: Work, state: State, *, withheld: frozenset[int] = frozenset(), withheld_aux: bool = False,
) -> Fork | None:
    provider, home, root_home = work.provider, state.home, state.ctx.root
    if home.is_root or provider not in SINGLE_USE or root_home.id in state.ctx.held:
        return None
    if same_file(home, root_home, AUTH):
        return None
    root = auth_document(root_home, state.target)
    if root is None:
        return Fork(work.doc, {}, damaged=True)
    single = singleton_row(root_home) if provider == "anthropic" else None
    local_single = (
        singleton_row(home) if provider == "anthropic" and not same_file(home, root_home, ANTHROPIC) else None
    )
    return visit(
        work.doc, root, work.provider, state, single, local_single,
        withheld=withheld, withheld_aux=withheld_aux,
    )


# A32 (credentials.md, PASSES.md audit table): v2026.9.7 G:186-221 matches a row whose ID and
# token material differ from the root row's by account identity alone; that joins two sign-ins.
# Original: classify a 0.21.1 identity match as a same-account fold for the A32 report.
def _same_account_only(row: dict, root: dict) -> bool:
    if row.get("id") and root.get("id") == row["id"]:
        return False
    if any(text(row.get(key)) and row[key] == root.get(key) for key in ("refresh_token", "access_token")):
        return False
    return bool(identity(row)) and identity(row) == identity(root)


# The tag loads the document and edits the relevant provider (v2026.9.21 G:414-427,608-635); it
# never clones unrelated stored values, so neither does the projection: a deeply nested opaque
# field must not stop the heal (P4-02).
# Original: copy only the containers the in-memory visit replaces (document, pool, provider maps, row list).
def _detached(document: dict, provider: str) -> dict:
    result = dict(document)
    pool = document.get("credential_pool")
    if isinstance(pool, dict):
        result["credential_pool"] = pool = dict(pool)
        if isinstance(pool.get(provider), list):
            pool[provider] = list(pool[provider])
    if isinstance(document.get("providers"), dict):
        result["providers"] = dict(document["providers"])
    return result


# Copied from hermes-agent v2026.9.21 hermes_cli/auth_oauth_grants.py:608-635; changes: in-memory visit.
def visit(
    local: dict, root: dict, provider: str, state: State,
    single: dict | None, local_single: dict | None, *, withheld: frozenset[int] = frozenset(),
    withheld_aux: bool = False,
) -> Fork:
    if withheld_aux:
        single = local_single = None
    home, root_home = state.home, state.ctx.root
    fork = Fork(_detached(local, provider), _detached(root, provider))
    root = fork.root
    r_rows, p_rows = rows(root, provider), rows(fork.local, provider)
    initial_root_grant = any(map(oauth, r_rows))
    original_single = single
    levels = (state.ctx.evidence.level(view.id, state.key) for view in (home, root_home))
    dated = all(level is not None and index_of(level) <= index_of("0.21.0") for level in levels)
    strict = state.target != "0.21.1"
    lineage = False
    kept = []
    for slot, row in enumerate(p_rows):
        if slot in withheld or not oauth(row):
            kept.append(row)
            continue
        index, weak = counterpart(row, r_rows, strict=strict)
        if index is not None and weak and not dated:
            fork.ambiguous = True
            fork.protected_rows.append(row)
        elif index is not None:
            lineage = True
            fork.account_fold |= not strict and _same_account_only(row, r_rows[index])
            merged = adopt(r_rows[index], row, state)
            fork.root_changed |= merged is not r_rows[index]
            r_rows[index] = merged
            continue
        elif single is not None and not initial_root_grant and pkce(row):
            single = adopt(single, row, state)
            continue
        kept.append(row)
    if len(kept) != len(p_rows):
        pool = fork.local["credential_pool"]
        if kept:
            pool[provider] = kept
        else:
            del pool[provider]
        fork.local_changed = True
    if not withheld_aux:
        heal_block(fork, provider, state, dated, lineage)
    if provider == "anthropic" and local_single is not None and (single is not None or initial_root_grant):
        if single is not None:
            single = adopt(single, local_single, state)
        else:
            for i, row in enumerate(r_rows):
                if oauth(row) and pkce(row):
                    merged = adopt(row, local_single, state)
                    fork.root_changed |= merged is not row
                    r_rows[i] = merged
                    break
        fork.drop_local_singleton = True
    if single is not None and (single is not original_single or fork.root_changed):
        for i, row in enumerate(r_rows):
            if not oauth(row) or row.get("source") != "hermes_pkce":
                continue
            single = adopt(single, row, state)
            merged = adopt(row, single, state)
            fork.root_changed |= merged is not row
            r_rows[i] = merged
            break
        if single is not original_single:
            fork.singleton = {
                "accessToken": single.get("access_token"),
                "refreshToken": single.get("refresh_token"),
                "expiresAt": single.get("expires_at_ms"),
            }
    if fork.root_changed:
        root["credential_pool"] = {**mapping(root.get("credential_pool")), provider: r_rows}
    return fork


# Original: the binding projects only participating stores before testing slots.
def pending(work: Work, state: State) -> bool:
    return state.extra.fork is not None and state.extra.fork.pending


# A03 is one receipt per physical store (PC-6): the root's own open and every dependent's
# projection that stop on the same unreadable root store give the same canonical message, so
# the obligation coalesces into one (P4-04).
# Original: reject unreadable participating stores before the later slots run.
def run(work: Work, state: State) -> None:
    if state.extra.fork is not None and state.extra.fork.damaged:
        stop_damaged(state)


# Copied from hermes-agent v2026.9.7 hermes_cli/auth_oauth_grants.py:514-529; changes: overlay writes.
def publish(state: State) -> None:
    fork = state.extra.fork
    if fork is None:
        return
    if fork.drop_local_singleton:
        state.home.remove(ANTHROPIC)
    if fork.root_changed:
        save_auth(state.ctx.root, fork.root, state)
    if fork.singleton is not None:
        image = jsonfiles.anthropic(state.target, fork.singleton, platform=state.machine.platform)
        root = state.ctx.root
        if root.read_bytes(ANTHROPIC) != image.data:
            root.write_bytes(ANTHROPIC, image.data)
            if image.mode is not None:
                root.chmod(ANTHROPIC, image.mode)
    if fork.local_changed:
        save_auth(state.home, fork.local, state)

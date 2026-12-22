"""Independent, value-only model for manual rows with opaque fixture values.

G = hermes_cli/auth_oauth_grants.py; line numbers below are v2026.9.21
unless specified. No JWT claims, cache hits, aliases, typed seeds or I/O.
"""

from copy import deepcopy
from datetime import datetime
from itertools import permutations

SINGLE = ".anthropic_oauth.json"
DATES = ("last_refresh", "expires_at", "expires_at_ms")
PAIR = ("refresh_token", "access_token")
STATUS = (
    "last_status",
    "last_status_at",
    "last_error_code",
    "last_error_reason",
    "last_error_message",
    "last_error_reset_at",
)


def seconds(value):
    # agent/credential_pool.py:402-424. Only offset-aware ISO dates generated.
    if value is None or value == "":
        return 0
    try:
        number = float(value)
    except ValueError:
        try:
            return datetime.fromisoformat(value.strip()).timestamp()
        except ValueError:
            return 0
    if not isinstance(value, str) and number <= 0:
        return 0
    return number / 1000 if number > 10**12 else number


def score(row):
    # G:257-269. Fixture strings have no exp claim.
    return max(filter(bool, (seconds(row.get(field)) for field in DATES)), default=0)


def oauth(row):
    # G:36-44; no prefix-inferred fixture values.
    return row["auth_type"] == "oauth" or bool(row.get("refresh_token"))


def counterpart(rows, candidate, legacy):
    # Earliest row at the strongest rank. Without claims v2026.9.7 G:186-221
    # falls back to the first OAuth row; v2026.9.11 G:270-292 never does.
    def rank(owner):
        return next(
            (
                i
                for i, key in enumerate(("id", *PAIR))
                if candidate.get(key) and candidate[key] == owner.get(key)
            ),
            3,
        )

    strength, index = min(
        ((rank(owner), i) for i, owner in enumerate(rows) if oauth(owner)), default=(4, None)
    )
    return index if strength < 3 or legacy else None


def winner(owner, candidate, target):
    # G:130-131,297-307,404-408; hermes_cli/auth.py:897-899 (v2026.9.14:885-887).
    if score(candidate) <= score(owner):
        return owner
    fields = (*PAIR, *DATES)
    cleared: dict[str, None] = dict.fromkeys(STATUS)
    if target in ("0.21.4", "0.21.5"):
        cleared["status_cleared_at"] = None
    retained = {k: v for k, v in owner.items() if k not in fields}
    return retained | {k: candidate[k] for k in fields if candidate.get(k) is not None} | cleared


def heal(homes, name, provider, target):
    """One profile visit (G:608-635), returning a new installation."""
    state = deepcopy(homes)
    root, local = state["root"], state[name]
    owner, profile = root["auth.json"], local["auth.json"]
    rows = owner["credential_pool"].get(provider, [])
    candidates = profile["credential_pool"].get(provider, [])
    legacy = target == "0.21.1"
    remaining = []
    # Each lookup sees the preceding row's change, even in the same visit (G:441-466).
    for row in candidates:
        match = counterpart(rows, row, legacy) if oauth(row) else None
        if match is None:
            remaining.append(row)
        else:
            rows[match] = winner(rows[match], row, target)
    linked = len(remaining) != len(candidates)
    if linked:
        if remaining:
            profile["credential_pool"][provider] = remaining
        else:
            del profile["credential_pool"][provider]

    if provider == "anthropic":
        # G:478-529. No manual row is PKCE: a root row alone suffices to
        # drop the profile file but cannot receive its material.
        if SINGLE in local and (SINGLE in root or any(map(oauth, rows))):
            incoming = local.pop(SINGLE)
            if SINGLE in root and seconds(incoming["expiresAt"]) > seconds(root[SINGLE]["expiresAt"]):
                root[SINGLE] = incoming
    elif provider in owner["providers"] and provider in profile["providers"]:
        # G:347-384,468-476 vs v2026.9.7 G:288-300. Any match proves lineage.
        def flat(doc):
            block = doc["providers"][provider]
            return block["tokens"] | {"last_refresh": block.get("last_refresh")}

        old, new = flat(owner), flat(profile)
        if legacy or linked or any(new.get(k) and new[k] == old.get(k) for k in PAIR):
            block = profile["providers"].pop(provider)
            if score(new) > score(old):
                owner["providers"][provider] = block
                owner["credential_pool"][provider] = rows  # G:622-627 even on a block-only save
    return state


def outcomes(homes, provider, target):
    """All distinct terminal installations after exactly one load per home."""
    distinct = []
    for order in permutations(name for name in homes if name != "root"):
        state = homes
        for name in order:
            state = heal(state, name, provider, target)
        if state not in distinct:
            distinct.append(state)
    return distinct

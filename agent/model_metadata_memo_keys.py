"""Which credential a memoized ``/models`` catalog belongs to, in process and on disk, and which of its
entries answers a model id.

An endpoint may answer ``/models`` differently, or not at all (401/403), depending on the key, so a
catalog fetched with one credential must never answer a lookup made with another.
"""

from typing import Any, Optional

from agent.credential_persistence import fingerprint_secret_value

_MINTED = "minted:"
_SOURCE = "source:"


def endpoint_memo_key(normalized: str, api_key: object) -> tuple[str, str]:
    """In-process memo key: the URL plus a fingerprint of the credential's identity.

    A string key is fingerprinted. A token source (key_cmd) is never minted for this (that would mint
    on every cache hit): one with a stable ``cache_identity`` is keyed by a fingerprint of it, so two
    workspaces' sources get two slots; any other callable gets a slot by object identity, never the
    keyless one, where a keyless 401 memoized as {} would answer it without a request.
    """
    if api_key is None or isinstance(api_key, str):
        return normalized, fingerprint_secret_value(api_key) or ""
    identity = getattr(api_key, "cache_identity", None)
    if isinstance(identity, str) and identity:
        return normalized, f"{_SOURCE}{fingerprint_secret_value(identity)}"
    return normalized, f"{_MINTED}{id(api_key):x}"


def endpoint_disk_slot(memo_key: tuple[str, str]) -> Optional[str]:
    """Disk memo key: keyless probes keep the bare URL, keyed ones get their own entry.

    ``None`` for a token source without a stable identity: its in-process identity means nothing in
    another process, and one shared slot would answer every other source's lookup with its catalog.
    """
    normalized, slot = memo_key
    if not slot:
        return normalized
    return None if slot.startswith(_MINTED) else f"{normalized} [{slot}]"


def match_catalog_model(model: str, catalog: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The *catalog* entry for a non-empty *model* id: same name ignoring case, else a substring match.

    The first substring hit decides, except that a shorter name never stands in for a longer one:
    ``~moonshotai/kimi-k3-pro`` is ``kimi-k3-pro``, also when ``kimi-k3`` is listed first (#87431).
    """
    wanted = model.lower()
    entries: dict[str, dict[str, Any]] = {}
    for name, entry in catalog.items():
        entries.setdefault(name.lower(), entry)
    if wanted in entries:
        return entries[wanted]
    hit = next((name for name in entries if wanted in name or name in wanted), None)
    if hit is None:
        return None
    if hit in wanted:
        hit = max((name for name in entries if name in wanted), key=len)
    return entries[hit]

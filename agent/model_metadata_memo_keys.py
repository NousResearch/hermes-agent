"""Which credential a memoized ``/models`` catalog or local probe belongs to, in process and on disk.

An endpoint may answer ``/models`` differently, or not at all (401/403), depending on the key, so a
catalog fetched with one credential must never answer a lookup made with another. The same holds for
a local server's context probe: one URL may serve the same model id with a different window per key.
"""

from typing import Optional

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


def forget_local_probe_memo(cache: dict, model: str, base_url: str, slot: Optional[str]) -> None:
    """Drop the probe memos of ``(model, URL)``: ``slot``'s entries only, or every credential's.

    On a local endpoint only the invalidated credential's probe is stale — a sibling's result was
    asked for with another key and is still a fact, so evicting it would re-ask for a value already
    known. A hosted endpoint keeps one shared row, so its stale row is stale for every credential
    that probed it (#181569).
    """
    url = (base_url or "").rstrip("/")
    for memo_key in list(cache):  # snapshot: another thread may be memoising
        if memo_key[1:3] == (model, url) and slot in (None, memo_key[3]):  # (kind, model, URL, credential slot)
            cache.pop(memo_key, None)

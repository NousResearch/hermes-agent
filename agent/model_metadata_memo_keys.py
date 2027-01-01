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


def local_probe_memo_key(kind: str, model: str, base_url: str, api_key: object = "") -> tuple[str, str, str, str]:
    """In-process local-probe memo key: the probe it repeats plus the credential that runs it.

    A local probe answers according to the key it sends, so one credential's window must never stand
    in for another's without a request. A keyless probe keeps the empty slot — shared, as before
    (#181569). *model* is expected already stripped of a provider prefix.
    """
    url, slot = endpoint_memo_key(base_url.rstrip("/"), api_key)
    return kind, model, url, slot


def forget_local_probe_memo(cache: dict, model: str, base_url: str) -> None:
    """Drop every credential slot of one ``(model, URL)`` local-probe memo.

    A window being invalidated is stale for every credential, so leaving a keyed sibling behind hands
    the next resolution the same value back without a request (#181569).
    """
    slot_keys = (model, (base_url or "").rstrip("/"))
    for memo_key in list(cache):  # snapshot: another thread may be memoising
        if memo_key[1:3] == slot_keys:  # (kind, model, URL, credential slot)
            cache.pop(memo_key, None)

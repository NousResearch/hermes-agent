"""Key derivations the canonical store needs, over the contract's identity functions.

The cron, local-session and admission identities are defined once, in ``persistence.authority``, and served from
here under the store's names. Nothing here imports ``gateway/`` (the gateway imports the store, so the reverse
edge is a latent cycle).
"""
# A cron fire's request id is the pre-image of its run's ``local-*`` session id, so its admission row is the run's
# durable job/execution association. The id splits alone only at a single ``:``; an older id holding more splits
# by the job its stored policy names. Runs from before the unified runtime are ``cron_{job}_{date}_{time}``.
from persistence.authority.bindings import (
    cron_request_id, cron_run_from_request, legacy_cron_run_job, local_session_id as local_identity,
)
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID, CRON_REQUEST_PREFIX, admission_fingerprint

__all__ = [
    "CRON_PRINCIPAL_ID",
    "CRON_REQUEST_PREFIX",
    "admission_fingerprint",
    "cron_request_id",
    "cron_request_range",
    "cron_run_from_request",
    "legacy_cron_run_job",
    "local_identity",
    "prefix_range",
    "profile_from_session_key",
    "profile_from_session_key_namespace",
]


def prefix_range(prefix):
    """Half-open ``[prefix, hi)`` bounds of every key starting with *prefix*, for an index range
    scan: bump the final character so the range covers exactly the prefix."""
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


def cron_request_range(job_id):
    """Half-open ``[lo, hi)`` bounds of *job_id*'s cron request ids, for an index range scan."""
    return prefix_range(cron_request_id(job_id, ''))


def profile_from_session_key_namespace(namespace: str) -> str:
    """Inverse of ``gateway.session._session_key_namespace`` for the ``<ns>`` slot of a key:
    ``"default"`` for ``main``, ``"main"`` for the marked ``main~``, else the slot is the profile id."""
    if namespace == "main":
        return "default"
    return "main" if namespace == "main~" else namespace


def profile_from_session_key(session_key):
    """Profile namespace encoded in an ``agent:<ns>:...`` gateway session key, else None."""
    if not session_key:
        return None
    parts = str(session_key).split(":")
    if len(parts) < 2 or parts[0] != "agent":
        return None
    return profile_from_session_key_namespace(parts[1] or "main")

"""Worker half of ``gateway.run._async_profile_runtime_scope``.

Entering a routed profile's scope reads its ``.env`` (secrets) and ``config.yaml`` + ``.env``
(terminal policy). On the gateway loop a stalled read starves every other task until the liveness
watchdog exits the process with 75 (#144883), so the async seam builds both here, in a worker
thread, and the loop binds the prepared values without reading either file.
"""
from __future__ import annotations

from pathlib import Path


def prepare_profile_runtime_scope(profile_home: Path) -> tuple:
    """Hydrate and load *profile_home*'s secrets, then build its terminal policy by entering the
    real synchronous scope with them, so the policy is built under the target's home and secrets
    exactly as ``bind_state`` builds it inline (a managed ``${VAR}`` in ``terminal:`` resolves
    against this profile, never the caller's). Returns ``(secrets, terminal policy)``; an
    unreadable policy comes back as the refusal scope, never an exception."""
    from gateway import run as gateway_run  # late: gateway.run calls this; a patched loader is honoured
    from tools.terminal_scope import get_terminal_scope

    secrets = gateway_run._load_profile_secret_scope(profile_home)
    with gateway_run._profile_runtime_scope(profile_home, secrets):
        return secrets, get_terminal_scope()

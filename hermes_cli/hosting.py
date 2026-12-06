"""Who hosts this install, as the hosting platform stamps it on the machine."""

from __future__ import annotations

import os

#: What the Hermes Cloud Portal stamps on every agent it runs (``HERMES_HOSTING``).
NOUS_CLOUD = "nous_cloud"


def hosted_by_nous_cloud() -> bool:
    """Is this an agent the Hermes Cloud Portal runs? The Portal talks to the agent's own ``hermes dashboard``
    process, so nothing moves that dashboard to the gateway or changes where its sessions live by default.
    Read the way ``shared_metrics_install.install_hosting`` reads it (trimmed, any case), without that
    module's imports."""
    # Set by the hosting platform as machine env: a fact about the host, not a user setting.
    value = os.environ.get("HERMES_HOSTING")  # health: allow HX002 -- host-set machine fact, see above
    return str(value or "").strip().lower() == NOUS_CLOUD

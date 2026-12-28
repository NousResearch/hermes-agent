"""Optional computer-use helpers beside the main cua-driver pin."""

from __future__ import annotations

from pm.packages import CuaDriver
from pm.registry import register
from pm.store import ALL_TARGETS


@register
class CuaDriverGestures(CuaDriver):
    """The older Linux driver whose held mouse drags work without moving the real pointer.

    Same upstream archive and probe as ``cua-driver``, held at its own version under its own
    store entry. Only ``cua_backend_driver.legacy_gesture_driver`` installs it, on first use.
    """

    name = "cua-driver-gestures"
    default = False
    # Two cua-driver binaries on PATH would shadow each other; callers use the resolved path.
    on_path = False
    gaps = {target: CuaDriver.gaps.get(target, "only Linux needs the older driver for held drags")
            for target in ALL_TARGETS if target not in ("linux-x64", "linux-arm64")}

    def latest_versions(self, target: str, locked: str | None = None) -> list[str]:
        """Held on purpose: a newer driver is the one this package exists to sit beside."""
        return []

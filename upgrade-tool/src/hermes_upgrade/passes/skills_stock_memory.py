"""One read of an existing manifest. No bundle source or skill payload is opened outside the home."""

from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.effective_config import build_environment
from hermes_upgrade.lib.writers.text import read_manifest
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

_OVERRIDE = "HERMES_BUNDLED_SKILLS"


@dataclass(slots=True)
class Memory:
    mode: int | None = None
    error: str | None = None
    changed: bool = False


type State = PassState[Memory]


# v2026.8.13 tools/skills_sync.py:688-695 opts out entirely; v2026.8.27:728,970-972
# and v1.0.2:403-412,441 still seed essentials, but skip this same subtraction.
# v2026.8.3 hermes_constants.py:231-241; v1.0.2 hermes_constants.py:691-708.
# Decision 1A: absent override means stock. Never resolve a supplied path against this host.
def load(target: str, home: HomeView, key: str, machine: Machine) -> tuple[dict[str, str], Memory]:
    try:
        if home.exists(".no-bundled-skills"):
            return {}, Memory()
        info = home.info(key, follow_symlinks=False)
        if info is None:
            return {}, Memory()
        if info.kind != "file":
            return {}, Memory(error="Not a regular manifest file.")
        entries = read_manifest(target, home.read_bytes(key))
        if entries:
            override = build_environment(target, home, machine).get(_OVERRIDE, machine.hermes_env(_OVERRIDE))
            if override is not None and (not isinstance(override, str) or override.strip()):
                return {}, Memory(error="No verified stock inventory for this bundle selection.")
        return entries, Memory(info.mode)
    except OSError, UnicodeError:
        return {}, Memory(error="Cannot read the manifest or its bundle selection.")

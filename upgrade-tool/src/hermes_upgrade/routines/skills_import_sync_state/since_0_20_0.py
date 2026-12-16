"""skills-import-sync-state, one implementation for every target 0.20.1..0.21.5.

Trigger class (c) LAZY -> EAGER: `read_sync_state` moves a legacy `skills/.sync_manifest` to
`skills/.sync_state` the first time anything reads the local sync state (sync push, pull, status:
v2026.8.3 tools/skills_sync_client.py:1291,1444,1543,1682; v2026.9.24 :348,410,435,488). What is
written depends only on the stored legacy object and release constants (the default keys), so the
migration is the use. Readers that see the converted form: the same `read_sync_state` at every
target of this span. From 0.21.6 no release reads either name (home-layout.md section 6 'pull in -
dropped reader'; `git grep -nF .sync_manifest v1.0.2 -- '*.py'` finds nothing), so this is the last
point where the conversion can happen.
"""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.writers import jsonfiles
from hermes_upgrade.passes.skill_sync_memory import DESTINATION, LEGACY, State, inspect

ROUTINE = "skills-import-sync-state"
SINCE = "0.20.0"

_SOURCE = "v2026.8.3:tools/skills_sync_client.py:954-993"


# Original: the release reaches the conversion whenever its inspection carries or raises.
def pending(work: HomeView, state: State) -> bool:
    return inspect(work).kind != "none"


# Changes in detail: write through the overlay with the target's writer (WRITERS.md skills/.sync_state);
# keep the legacy file when the new image cannot be produced (catalogue: 'never delete last copy')
# instead of the release's best-effort write followed by an unconditional unlink; refuse symlinked or
# special paths.
# Copied from hermes-agent v2026.8.3 tools/skills_sync_client.py:964-977; changes: see the lines above.
def run(work: HomeView, state: State) -> None:
    found = inspect(work)
    match found.kind:
        case "none":
            return
        case "undecodable":
            # Not caught by read_sync_state (only OSError/JSONDecodeError): the caller fails here.
            state.stop("skill-sync", f"{LEGACY}: not UTF-8; the release fails reading it ({_SOURCE}).")
        case "unsupported":
            state.stop("skill-sync", f"{DESTINATION}: symlinked or special sync-state path left as it is.")
    assert found.data is not None
    try:
        image = jsonfiles.sync_state(
            state.target, found.data, platform=state.machine.platform, umask=state.machine.umask
        )
    except UnicodeEncodeError:
        # v2026.8.3:996-1010 / v2026.9.7:284-290 log the failed write, then unlink the legacy file.
        state.stop("skill-sync", f"{LEGACY}: content cannot be written as UTF-8; both files left alone.")
    work.write_bytes(DESTINATION, image.data)
    if image.mode is not None:
        work.chmod(DESTINATION, image.mode)
    work.remove(LEGACY)

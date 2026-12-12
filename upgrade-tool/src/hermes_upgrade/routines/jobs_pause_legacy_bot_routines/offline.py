"""No writes without a mounted Routines pane and its live owner-scoped request."""

from hermes_upgrade.passes.api import PassState


# v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5248-5291,5843
# v0.22.0:apps/desktop/src/plugins/hermes-bots/cron.tsx:105-151,174-191,1218
# v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:105-151,174-191,1203-1218
# v1.0.2:apps/desktop/src/plugins/hermes-bots/routing.ts:244-281
# Original: the mounted pane and resolved live owner cannot be proved from disk.
def pending(work: None, state: PassState[None]) -> bool:
    return False


# Original: never synthesize a pause RPC.
def run(work: None, state: PassState[None]) -> None:
    return None

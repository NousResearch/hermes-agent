import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import {
  browserApi,
  BrowserReauthRequiredError,
  CloudMachineAsleepError,
  CloudSignInRequiredError,
  isMachineAsleep
} from '@/lib/browser-transport'
import { cloudSignInAnswered } from '@/lib/cloud-signin'
import { wakingWhile } from '@/lib/cloud-waking'
import { CLOUD_WAKE_TIMEOUT_MS } from '@/lib/with-timeout'

/**
 * A user's open of a Hermes Cloud machine from the Webapp, before its socket is dialed: one relayed
 * request the user made, so a sleeping machine wakes on it (INTENT: user requests wake, background
 * never does). It is an ordinary request through the relay, so it waits as long as the machine's
 * cold start takes (bounded by CLOUD_WAKE_TIMEOUT_MS) instead of the socket's 15 s open budget, and
 * a pass the portal refuses to this Hermes's Nous login comes back typed (409
 * `cloud_signin_required`, `CloudSignInRequiredError`), which a socket refused before its handshake
 * cannot carry.
 */

/** What the open must stop on: a refused Nous login, or this page's own sign-in gate. Anything
 *  else (a timeout, a relay error) is left to the dial, which reports it as it always has. */
const stopsTheOpen = (error: unknown) =>
  error instanceof CloudSignInRequiredError ||
  error instanceof BrowserReauthRequiredError ||
  (error instanceof Error && error.message === WEBAPP_LAUNCH_REQUIRED)

/** One reach per machine at a time: overlapping opens share it (and its one waking notice). */
const reaching = new Map<string, Promise<void>>()

/** Reach *connectionId* first when it is a Hermes Cloud machine; any other row dials as before.
 *  Throws CloudSignInRequiredError (the relay already offered the sign-in) and this page's own
 *  sign-in gates. */
export function reachCloudMachine(relays: BrowserSavedConnections, connectionId: string): Promise<void> {
  const row = relays.gateway(connectionId)

  if (!row?.cloudMachineId) {
    return Promise.resolve()
  }

  const held = reaching.get(connectionId)

  if (held) {
    return held
  }

  const reach = reachOnce(relays, connectionId, row.label || connectionId).finally(() => reaching.delete(connectionId))
  reaching.set(connectionId, reach)

  return reach
}

/** An automatic dial of *connectionId* (a reconnect, a nudge, a background request's socket), when
 *  it is a Hermes Cloud machine: one background read first, which the relay answers `machine_asleep`
 *  without sending it while the machine sleeps, so the dial never wakes it. Throws
 *  CloudMachineAsleepError then; an awake machine (or any other row) dials as before. */
export async function confirmCloudMachineAwake(relays: BrowserSavedConnections, connectionId: string): Promise<void> {
  const row = relays.gateway(connectionId)

  if (!row?.cloudMachineId) {
    return
  }

  try {
    await browserApi(relays.bootstrapFor(connectionId), { passive: true, path: '/api/status' })
  } catch (error) {
    throw isMachineAsleep(error) ? new CloudMachineAsleepError(connectionId, row.label || connectionId) : error
  }
}

async function reachOnce(relays: BrowserSavedConnections, connectionId: string, label: string): Promise<void> {
  try {
    await wakingWhile(
      connectionId,
      label,
      browserApi(relays.bootstrapFor(connectionId), { path: '/api/status', timeoutMs: CLOUD_WAKE_TIMEOUT_MS })
    )
    cloudSignInAnswered(connectionId)
  } catch (error) {
    if (stopsTheOpen(error)) {
      throw error
    }
  }
}

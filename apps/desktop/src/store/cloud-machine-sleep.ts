import { cloudDialFailure } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'

import { cloudMachineLink } from '../../electron/cloud-machines-types'

/** Whether a saved row is a Hermes Cloud machine, which can scale to zero. */
export function isCloudMachineRow(connectionId: null | string): boolean {
  const connection = connectionId ? $connectionsRegistry.get()?.connections.find(c => c.id === connectionId) : undefined

  return Boolean(cloudMachineLink(connection) || connection?.portalAgentId)
}

/**
 * Whether a BACKGROUND dial must treat a Hermes Cloud row (any row with the machine link,
 * `cloudMachineLink`: an adopted hand-saved `remote` row too, or one Light picked from the Portal,
 * `portalAgentId`) as asleep. One rule: the row is awake only while the roster's current report
 * enumerated it; Electron's roster asks a Cloud machine for its agents only when the gateway's (on
 * Light, the Portal's) current listing says it is awake, and defers it
 * (`connect-on-demand`) otherwise. Anything else (not reported yet at boot, deferred, or an
 * enumeration that failed) is unknown, and unknown is asleep: any dial (a ws-ticket mint) wakes a
 * scale-to-zero machine. A user action never asks this: it may wake the machine.
 */
export function cloudMachineAsleep(connectionId: null | string): boolean {
  if (!isCloudMachineRow(connectionId)) {
    return false
  }

  const source = $fleetRoster.get()?.sources.find(entry => entry.connectionId === connectionId)

  return !source?.reachable || Boolean(source.error)
}

/** Refuse a background dial (a redial, a hover prewarm, a request poll) to a sleeping machine; a user
 *  action (or the window's own route) may wake it. Every secondary open in gateway.ts asks this. */
export function assertCloudMachineAwake(connectionId: null | string, userAction: boolean): void {
  if (userAction) {
    return
  }

  // A machine whose user dial met a real failure (stopped) waits on the user too: no background
  // dial (a focus nudge, a poll) asks it again; the next open or Reconnect does.
  const failure = cloudDialFailure(connectionId)

  if (failure) {
    throw new Error(failure)
  }

  if (cloudMachineAsleep(connectionId)) {
    throw new Error(`The Hermes Cloud machine "${connectionId}" is asleep; open it to wake it.`)
  }
}

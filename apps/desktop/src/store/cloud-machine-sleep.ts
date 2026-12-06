import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'

import { cloudMachineLink } from '../../electron/cloud-machines-types'

/**
 * Whether a Hermes Cloud row (any row with the machine link, `cloudMachineLink`: an adopted
 * hand-saved `remote` row too) points at a machine that is asleep. Electron's
 * roster defers a sleeping, stopped or unlisted machine (`connect-on-demand`) instead of asking it
 * for its agents, so that is the renderer's signal too: any dial (a ws-ticket mint) wakes a
 * scale-to-zero machine. `untilListed` also treats a row the roster has not reported yet as asleep.
 */
export function cloudMachineAsleep(connectionId: null | string, { untilListed = false } = {}): boolean {
  const connection = connectionId ? $connectionsRegistry.get()?.connections.find(c => c.id === connectionId) : undefined

  if (!cloudMachineLink(connection)) {
    return false
  }

  const source = $fleetRoster.get()?.sources.find(entry => entry.connectionId === connectionId)

  return source ? source.error === 'connect-on-demand' : untilListed
}

/** Refuse a background dial (a redial, a hover prewarm, a request poll) to a sleeping machine; a user
 *  action (or the window's own route) may wake it. Every secondary open in gateway.ts asks this. */
export function assertCloudMachineAwake(connectionId: null | string, userAction: boolean): void {
  if (!userAction && cloudMachineAsleep(connectionId)) {
    throw new Error(`The Hermes Cloud machine "${connectionId}" is asleep; open it to wake it.`)
  }
}

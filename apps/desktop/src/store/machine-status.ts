import { useStore } from '@nanostores/react'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState } from '@/store/session'

/**
 * A machine's status, the ONE source every place that shows it reads (sidebar row, its details
 * popover, the Machines page, Settings > System, pickers), so no two places say different things
 * about the same machine.
 */
export type MachineState = 'open' | 'connecting' | 'idle' | 'closed' | 'error'

interface RosterSourceReach {
  connectionId: null | string
  error?: string
  kind?: string
  needsSignIn?: boolean
  reachable?: boolean
}

/** A machine's state as the app knows it: the gateway's own for the window's machine, the roster's
 *  reach for another. A Hermes Cloud machine (*cloud*: its saved row carries the machine link) that
 *  is asleep or waiting on a Nous sign-in is available, Connected, everywhere: the roster only stops
 *  BACKGROUND contact with it (it is not asked, so it is not woken), and the user's open, send or
 *  Reconnect is what wakes it or meets the Sign in again prompt. It reads so from the saved row at
 *  once, before any roster; a live dial still shows Connecting, and a machine the roster could not
 *  reach reads closed. Auto-saved and adopted rows read alike (`rosterSourceKind`). */
export function machineState(
  connectionId: null | string,
  selected: boolean,
  gatewayState: MachineState,
  roster: null | { sources: readonly RosterSourceReach[] },
  cloud = false
): MachineState {
  const machineKey = machineOrderKey(connectionId)
  const source = roster?.sources.find(source => machineOrderKey(source.connectionId) === machineKey)
  const waitingCloud = (cloud && source?.reachable !== false) || Boolean(source?.needsSignIn && source.reachable)

  if (selected) {
    return waitingCloud && gatewayState !== 'connecting' ? 'open' : gatewayState
  }

  return waitingCloud ? 'open' : source ? (source.reachable ? 'open' : 'closed') : 'idle'
}

/** `machineState` for one machine, from the stores every surface shares. */
export function useMachineState(connectionId: null | string): MachineState {
  const registry = useStore($connectionsRegistry)
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)
  const selected = machineOrderKey(connectionId) === machineOrderKey(active)
  const cloud = Boolean(registry?.connections.find(row => row.id === connectionId)?.cloudMachineId)

  return machineState(connectionId, selected, gatewayState, roster, cloud)
}

import { useStore } from '@nanostores/react'

import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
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
 *  is asleep or waiting on a Nous sign-in (never one whose dial met a real failure, *failed*) is
 *  available, Connected, everywhere: the roster only stops
 *  BACKGROUND contact with it (it is not asked, so it is not woken), and the user's open, send or
 *  Reconnect is what wakes it or meets the Sign in again prompt. It reads so from the saved row at
 *  once, before any roster; a live dial still shows Connecting, and a machine the roster could not
 *  reach reads closed. Auto-saved and adopted rows read alike (`rosterSourceKind`). */
export function machineState(
  connectionId: null | string,
  selected: boolean,
  gatewayState: MachineState,
  roster: null | { sources: readonly RosterSourceReach[] },
  cloud = false,
  failed = false
): MachineState {
  const machineKey = machineOrderKey(connectionId)
  const source = roster?.sources.find(source => machineOrderKey(source.connectionId) === machineKey)

  // Asleep or waiting on a sign-in is available; a real failure the user's dial met (*failed*) is not.
  const waitingCloud =
    !failed && ((cloud && source?.reachable !== false) || Boolean(source?.needsSignIn && source.reachable))

  if (failed && !selected) {
    return 'error'
  }

  if (selected) {
    return waitingCloud && gatewayState !== 'connecting' ? 'open' : gatewayState
  }

  return waitingCloud ? 'open' : source ? (source.reachable ? 'open' : 'closed') : 'idle'
}

/** `machineState` for one machine, from the stores every surface shares. A null id is the window's
 *  own machine, keyed on its primary ROW (the recorded primary route, else the registry primary),
 *  never only on the live connection: a Cloud primary parked on its Sign in again prompt has no
 *  live connection yet, and must still read as that saved Cloud row. */
export function useMachineState(connectionId: null | string): MachineState {
  const registry = useStore($connectionsRegistry)
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const primaryRoute = useStore($primaryGatewayRoute)
  const gatewayState = useStore($gatewayState)
  const failures = useStore($cloudDialFailures)
  const windowRow = active ?? windowPrimaryRowId(registry, primaryRoute)
  const row = connectionId ?? windowRow
  const selected = machineOrderKey(row) === machineOrderKey(windowRow)
  const cloud = Boolean(registry?.connections.find(entry => entry.id === row)?.cloudMachineId)

  return machineState(row, selected, gatewayState, roster, cloud, Boolean(row && failures[row]))
}

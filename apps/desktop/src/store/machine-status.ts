import { useStore } from '@nanostores/react'
import { useCallback } from 'react'

import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connectionSockets, $openConnectionSockets, type ConnectionSocketState } from '@/store/connection-sockets'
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

/** What a machine's saved row adds to its state: a Hermes Cloud link (*cloud*), a real failure
 *  the user's own dial of it met (*failed*: stopped, access lost; see store/cloud-dial-failure), and
 *  what this window's own sockets to it say now (*socket*; store/connection-sockets), if it has any. */
export interface MachineRowFacts {
  cloud: boolean
  failed: boolean
  socket?: ConnectionSocketState
}

const NO_ROW_FACTS: MachineRowFacts = { cloud: false, failed: false }

/** The row facts for *connectionId*, from the saved rows, the recorded dial failures and the
 *  window's sockets: the ONE input every caller of `machineState` passes, so no surface reads a
 *  failure (or a dropped socket) another misses. */
export function machineRowFacts(
  connectionId: null | string,
  registry: null | { connections: readonly { cloudMachineId?: string; id: string }[] },
  failures: Readonly<Record<string, string>>,
  sockets: Readonly<Record<string, ConnectionSocketState>>
): MachineRowFacts {
  const socket = sockets[machineOrderKey(connectionId)]

  return {
    cloud: Boolean(connectionId && registry?.connections.find(row => row.id === connectionId)?.cloudMachineId),
    failed: Boolean(connectionId && failures[connectionId]),
    ...(socket ? { socket } : {})
  }
}

/** A machine's state as the app knows it: the gateway's own for the window's machine, the roster's
 *  reach for another, unless this window holds a socket to it (*socket*): the roster is asked only
 *  on demand, so a socket that dropped or is dialing is the newer word. A Hermes Cloud machine
 *  (*cloud*: its saved row carries the machine link) that is asleep or waiting on a Nous sign-in
 *  (never one whose dial met a real failure, *failed*) is available, Connected, everywhere: the
 *  roster only stops BACKGROUND contact with it (it is not asked, so it is not woken), and the user's open, send or
 *  Reconnect is what wakes it or meets the Sign in again prompt. It reads so from the saved row at
 *  once, before any roster; a live dial still shows Connecting, and a machine the roster could not
 *  reach reads closed. Auto-saved and adopted rows read alike (`rosterSourceKind`). */
export function machineState(
  connectionId: null | string,
  selected: boolean,
  gatewayState: MachineState,
  roster: null | { sources: readonly RosterSourceReach[] },
  { cloud, failed, socket }: MachineRowFacts = NO_ROW_FACTS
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

  if (socket === 'connecting') {
    return 'connecting'
  }

  if (waitingCloud) {
    return 'open'
  }

  if (socket) {
    return socket
  }

  return source ? (source.reachable ? 'open' : 'closed') : 'idle'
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
  const sockets = useStore($connectionSockets)
  const windowRow = active ?? windowPrimaryRowId(registry, primaryRoute)
  const row = connectionId ?? windowRow
  const selected = machineOrderKey(row) === machineOrderKey(windowRow)
  return machineState(row, selected, gatewayState, roster, machineRowFacts(row, registry, failures, sockets))
}

function liveLink(
  row: string | null,
  windowRow: string | null,
  gatewayOpen: boolean,
  openNow: ReadonlySet<string>
): boolean {
  return machineOrderKey(row) === machineOrderKey(windowRow) ? gatewayOpen : Boolean(row && openNow.has(row))
}

/** Event-time counterpart to useMachineLinkCheck({ liveOnly: true }), before React commits a disconnect. */
export function machineLinkLiveNow(connectionId: string): boolean {
  const windowRow = $activeConnectionId.get() ?? windowPrimaryRowId(null, $primaryGatewayRoute.get())
  return liveLink(connectionId, windowRow, $gatewayState.get() === 'open', $openConnectionSockets.get())
}

/** `useMachineLinkOpen` as a lookup, for a reader that asks about several machines in one render.
 *  *liveOnly* is for a reader whose request would dial, and so wake, a machine: it does not count
 *  the remembered `open` of a torn-down socket, nor take the saved primary for the window's machine
 *  when the window's own connection names none. */
export function useMachineLinkCheck({ liveOnly = false } = {}): (connectionId: null | string) => boolean {
  const registry = useStore($connectionsRegistry)
  const active = useStore($activeConnectionId)
  const primaryRoute = useStore($primaryGatewayRoute)
  const gatewayState = useStore($gatewayState)
  const sockets = useStore($connectionSockets)
  const openNow = useStore($openConnectionSockets)
  const windowRow = active ?? windowPrimaryRowId(liveOnly ? null : registry, primaryRoute)

  return connectionId => {
    const row = connectionId ?? windowRow

    if (liveOnly) {
      return liveLink(row, windowRow, gatewayState === 'open', openNow)
    }

    return machineOrderKey(row) === machineOrderKey(windowRow)
      ? gatewayState === 'open'
      : Boolean(row && sockets[row] === 'open')
  }
}

/**
 * Whether this window holds a LIVE link to *connectionId*'s machine right now (null = the window's own
 * machine). Unlike `useMachineState`, a sleeping or signed-out Cloud row that is merely dialable is
 * not live: a write must reach the machine now, not after a wake.
 */
export function useMachineLinkOpen(connectionId: null | string): boolean {
  return useMachineLinkCheck()(connectionId)
}

/** `machineRowFacts` for *connectionId* from the stores' current values, for a reader outside
 *  React's render (an event handler, a multi-store selector). */
export function machineRowFactsNow(connectionId: null | string): MachineRowFacts {
  return machineRowFacts(connectionId, $connectionsRegistry.get(), $cloudDialFailures.get(), $connectionSockets.get())
}

/** `machineRowFacts` by connection id, from the subscribed stores: a component that lays out
 *  several machines (the fleet rail's groups) passes this down instead of reading the stores. */
export function useMachineRowFactsOf(): (connectionId: null | string) => MachineRowFacts {
  const registry = useStore($connectionsRegistry)
  const failures = useStore($cloudDialFailures)
  const sockets = useStore($connectionSockets)

  return useCallback(
    (connectionId: null | string) => machineRowFacts(connectionId, registry, failures, sockets),
    [failures, registry, sockets]
  )
}

/**
 * Whether a machine answers, read exactly as its sidebar dot reads it (`machineState`): for the
 * window's own machine its gateway state, for another what this window's socket to it says, else
 * the roster's reach. A machine
 * nothing has spoken for yet is not called unreachable. Every "is that gateway reachable" reader
 * (the fleet rail's dividers and menu dots, the overview pane, opening an agent) goes through here,
 * so none of them keeps showing a stopped gateway as reachable after its socket dropped.
 */
export function machineReachable(
  connectionId: null | string,
  roster: null | { sources: readonly RosterSourceReach[] },
  facts: MachineRowFacts = NO_ROW_FACTS,
  /** The window's own gateway state, when *connectionId* is the window's machine: its live socket
   *  speaks for it, never a pooled side socket to the same machine that dropped on its own. */
  ownGatewayState?: MachineState
): boolean {
  const state = machineState(connectionId, ownGatewayState !== undefined, ownGatewayState ?? 'idle', roster, facts)

  return state !== 'closed' && state !== 'error'
}

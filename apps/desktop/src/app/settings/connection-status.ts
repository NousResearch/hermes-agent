import type { ConnectionState } from '@hermes/shared'

import type { DesktopAgentRoster, DesktopRegistryConnection } from '@/global'
import { type MachineRowFacts, machineState, type MachineState } from '@/store/machine-status'

/** A saved connection's state as the app already knows it (18563:12574 OFFLINE / CONNECTED). */
export type ConnectionStatus = 'offline' | 'online' | 'pending'

interface ConnectionFacts {
  /** The connection this window is on: its own socket says how it is. */
  activeConnectionId: null | string
  /** Its saved row's facts (`machineRowFacts`): a Hermes Cloud link, a real failure its dial met. */
  row?: MachineRowFacts
  gatewayState: ConnectionState
  /** The fleet probe: every other saved connection's reachability and the agents it serves. */
  roster: DesktopAgentRoster | null
}

const MACHINE_STATUS: Record<MachineState, ConnectionStatus> = {
  open: 'online',
  connecting: 'pending',
  idle: 'pending',
  closed: 'offline',
  error: 'offline'
}

/**
 * The Machines page's badge, from the one machine status every surface reads (`machineState`): a
 * Hermes Cloud machine asleep or waiting on a Nous sign-in is CONNECTED here as in the sidebar and
 * its popover. Any other connection the probe has not reached yet, or that only dials when asked
 * (`connect-on-demand`, an undialed SSH box), has no known state, so it gets none rather than a
 * guessed OFFLINE; once this window holds a socket to it, that socket's state is known.
 */
export function connectionStatus(connectionId: string, facts: ConnectionFacts): ConnectionStatus | null {
  const selected = connectionId === facts.activeConnectionId
  const source = facts.roster?.sources.find(entry => entry.connectionId === connectionId)

  if (!selected && !facts.row?.cloud && !facts.row?.socket && (!source || source.error === 'connect-on-demand')) {
    return null
  }

  return MACHINE_STATUS[machineState(connectionId, selected, facts.gatewayState, facts.roster, facts.row)]
}

/** How many agents the fleet probe found on a reachable connection; null when it does not know. */
export function connectionAgentCount(connectionId: string, roster: DesktopAgentRoster | null): null | number {
  const source = roster?.sources.find(entry => entry.connectionId === connectionId)

  if (!roster || !source?.reachable) {
    return null
  }

  return roster.agents.filter(agent => agent.connectionId === connectionId).length
}

/** Where a saved connection lives, short: the URL's host (and any path it is served under), or
 *  `user@host:port` over SSH. */
export function connectionAddress(conn: DesktopRegistryConnection): string {
  if (conn.kind === 'ssh') {
    return conn.host ? `${conn.user ? `${conn.user}@` : ''}${conn.host}${conn.port ? `:${conn.port}` : ''}` : ''
  }

  if (conn.url && URL.canParse(conn.url)) {
    const url = new URL(conn.url)
    const path = url.pathname.replace(/\/+$/, '')

    return `${url.host}${path}`
  }

  return conn.url ?? ''
}

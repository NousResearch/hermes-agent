import { isAgentToolsOnlyConnection, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { computed } from 'nanostores'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import { $activeConnectionId, $connectionsRegistry } from '@/store/connections'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'

import { bindTerminalDefaultGateway, forgetRemovedTerminalGateways, type TerminalEntry } from './terminals'

/** The gateway a terminal tab was opened on. The SSH tunnel is keyed by
 *  (connection, profile); a URL or Cloud gateway's shell is its host terminal. */
export interface TerminalGateway {
  connectionId: string
  profile?: string
}

/** Whether a tab can open on `connection` itself: SSH over its tunnel, and on native Desktop a URL or
 *  Cloud gateway through its host terminal. Elsewhere the shell runs on This device. */
const opensOnOwnHost = (connection: Pick<DesktopRegistryConnection, 'kind'>): boolean =>
  connection.kind === 'ssh' ||
  (hostHas('remoteHostTerminals') && (connection.kind === 'remote' || connection.kind === 'cloud'))

/** Where a shell for `connectionId` runs: on that gateway's own host when it
 *  has a shell path (`opensOnOwnHost`), else here, and the tab says so.
 *  Undefined while the registry is unknown (or on a host with none, like the
 *  Webapp), so main keeps routing by the window. */
export function shellGatewayFor(
  connectionId: null | string | undefined,
  profile: null | string | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): TerminalGateway | undefined {
  const source = connectionId ? registry?.connections.find(connection => connection.id === connectionId) : undefined

  if (!source) {
    return undefined
  }

  if (source.kind === 'ssh') {
    return { connectionId: source.id, profile: normalizeProfileKey(profile) }
  }

  return opensOnOwnHost(source) ? { connectionId: source.id } : { connectionId: LOCAL_CONNECTION_ID }
}

/** A new terminal opens on the gateway picked in Sessions. */
const $defaultTerminalGateway = computed(
  [$activeConnectionId, $activeGatewayProfile, $connectionsRegistry],
  shellGatewayFor
)

export const defaultTerminalGateway = () => $defaultTerminalGateway.get()

/** The tab's shell runs on another machine (an SSH tunnel or a gateway's host terminal). */
export const runsElsewhere = (gateway: TerminalGateway | undefined): boolean =>
  Boolean(gateway && gateway.connectionId !== LOCAL_CONNECTION_ID)

// New tabs record this gateway, and entering a session re-selects a tab in its
// cwd only on the session's host.
bindTerminalDefaultGateway($defaultTerminalGateway)

// A gateway that leaves the registry is gone for its tabs for good: ids are
// reusable label slugs, so a later gateway with the same name is another
// machine. An edit keeps the id registered and its tabs keep reconnecting.
$connectionsRegistry.subscribe(registry => {
  if (registry) {
    forgetRemovedTerminalGateways(new Set(registry.connections.map(connection => connection.id)))
  }
})

export const terminalGatewayOf = (term: TerminalEntry | undefined): TerminalGateway | undefined =>
  term?.connectionId ? { connectionId: term.connectionId, ...(term.profile ? { profile: term.profile } : {}) } : undefined

/** Other machines a terminal can be opened on, beside This device. */
export const $terminalShellGateways = computed($connectionsRegistry, registry =>
  (registry?.connections ?? []).filter(
    connection =>
      connection.kind !== 'local' && !isAgentToolsOnlyConnection(connection) && opensOnOwnHost(connection)
  )
)

export const $localGateway = computed(
  $connectionsRegistry,
  registry => registry?.connections.find(connection => connection.id === LOCAL_CONNECTION_ID) ?? null
)

/** What a tab's label says about its host: the registry entry, `removed` when
 *  the gateway is gone, or null when the tab recorded none. */
export type TerminalHost = { connection: Pick<DesktopRegistryConnection, 'id' | 'kind' | 'label'> } | 'removed' | null

export function terminalHost(term: TerminalEntry, registry: DesktopConnectionsRegistry | null): TerminalHost {
  if (term.kind !== 'user' || !term.connectionId) {
    return null
  }

  if (term.gatewayRemoved) {
    return 'removed'
  }

  if (!registry) {
    return null
  }

  const connection = registry.connections.find(entry => entry.id === term.connectionId)

  return connection ? { connection } : 'removed'
}

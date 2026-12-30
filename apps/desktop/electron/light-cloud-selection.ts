import { CLOUD_WAKE_TIMEOUT_MS } from '../../shared/src/desktop-wait-budgets'

import { normalizeRemoteBaseUrl } from './connection-config'
import {
  connectionDialFieldsChanged,
  type ConnectionRegistry,
  reconcileAppliedGlobalConnection,
  registeredGateway
} from './connection-registry'
import type { ConnectionsChange, RegistrySnapshots } from './gateway-connections-store'

interface PickedAgent {
  id: string
  name: string
  dashboardUrl: string | null
  isSleeping?: boolean
}

interface Selection {
  mode: string
  remoteUrl: string
  remoteAuthMode: string
  cloudName: string
  cloudOrg?: string
  cloudSelection: PickedAgent[]
  /** The account's other agents: saved unchecked, so one that is down or asleep holds up nothing. */
  cloudOthers?: PickedAgent[]
  /** Setup chose the agent to open, not the user. */
  cloudAutomatic?: boolean
  /** How long the preflight's first request may take, when it has to wake the agent. */
  statusTimeoutMs?: number
  profile?: string | null
}

class CloudPickError extends Error {
  readonly failedPick: number

  constructor(index: number, cause?: unknown) {
    super('Cloud agent unavailable. Refresh the list and try again.', { cause })
    this.failedPick = index
  }
}

/** Electron strips custom exception fields. Send only the selection index,
 * never provider details, and keep ordinary apply failures as rejections. */
export function cloudSelectionFailure(error: unknown) {
  if (error instanceof CloudPickError) {
    return { failedPick: error.failedPick }
  }
  throw error
}

/** Only the user's own pick may open an agent they disconnected, or change a gateway they saved by
 * hand (a Cloud row can be one too): even signing in replaces the login saved for that address. */
export function keptOutOfSetup(
  registry: ConnectionRegistry,
  { id, dashboardUrl }: Pick<PickedAgent, 'id' | 'dashboardUrl'>
): boolean {
  if (registry.disconnectedCloudMachines?.some(({ machineId }) => machineId === id)) {
    return true
  }
  const row = dashboardUrl ? registeredGateway(registry, normalizeRemoteBaseUrl(dashboardUrl)) : undefined

  if (!row) {
    return false
  }

  // Full Desktop's gateway links a hand-saved Cloud row to its machine too, but marks only its own rows.
  const savedAs = row.autoDiscovered ? row.cloudMachineId : row.portalAgentId

  // Opening rebuilds the row without the custom headers, which only a user adds.
  return row.kind !== 'cloud' || Boolean(row.headers) || savedAs !== id
}

/** Preflight every pick before taking a snapshot of the shared registry. Only the
 * first choice is the global route. An unreachable secondary must not leave a
 * partially saved set or release the first-run gate. */
export async function prepareCloudSelection(
  input: Selection,
  current: (url: string, id: string) => boolean,
  test: (input: Selection) => Promise<unknown>
) {
  const rows = input.cloudSelection
  if (
    input.mode !== 'cloud' ||
    input.profile ||
    input.remoteAuthMode !== 'oauth' ||
    !Array.isArray(rows) ||
    !rows.length
  ) {
    throw new Error('Invalid Cloud selection')
  }

  const picks = rows.map(({ id, name, dashboardUrl, isSleeping }) => ({
    id,
    name,
    url: normalizeRemoteBaseUrl(dashboardUrl),
    isSleeping
  }))
  const first = picks[0]
  if (first.url !== normalizeRemoteBaseUrl(input.remoteUrl) || first.name !== input.cloudName) {
    throw new Error('The primary Cloud agent changed')
  }

  function checkBindings() {
    const index = picks.findIndex(({ url, id }) => !id || !current(url, id))
    if (index !== -1) {
      throw new CloudPickError(index)
    }
  }

  checkBindings()
  for (const [index, { name, url, isSleeping }] of picks.entries()) {
    try {
      await test({
        ...input,
        remoteUrl: url,
        cloudName: name,
        statusTimeoutMs: isSleeping ? CLOUD_WAKE_TIMEOUT_MS : undefined
      })
    } catch (error) {
      throw new CloudPickError(index, error)
    }
  }

  /** Agents nobody picked: none the user keeps out, and one already saved stays as it is. */
  function addOthers(registry: ConnectionRegistry): ConnectionRegistry {
    return (input.cloudOthers ?? []).reduce((next, { id, name, dashboardUrl }) => {
      if (!id || !dashboardUrl || keptOutOfSetup(registry, { id, dashboardUrl }) || !current(dashboardUrl, id)) {
        return next
      }
      const url = normalizeRemoteBaseUrl(dashboardUrl)

      return registeredGateway(next, url) ? next : reconcile(next, { id, name, url })
    }, registry)
  }

  function reconcile(registry: ConnectionRegistry, { id, name, url }: Pick<(typeof picks)[number], 'id' | 'name' | 'url'>) {
    const remote = { name, url, authMode: 'oauth', org: input.cloudOrg }

    return reconcileAppliedGlobalConnection(registry, { mode: 'cloud', remote }, id)
  }

  return (registry: ConnectionRegistry) => {
    checkBindings()
    // Another app may have saved or disconnected it since setup read the list.
    const refused = input.cloudAutomatic ? input.cloudSelection.findIndex(row => keptOutOfSetup(registry, row)) : -1
    if (refused !== -1) {
      throw new CloudPickError(refused)
    }

    // Each apply selects its own row; the first pick stays active.
    let next = registry
    const ids = picks.map(pick => {
      next = reconcile(next, pick)
      return next.primary
    })

    next = addOthers(next)

    // Disconnect falls back in registry order. An agent saved before kept its
    // old place, so deal the picks out in click order over the places they hold.
    const rows = new Map(next.connections.map(row => [row.id, row]))
    const queue = [...new Set(ids)]
    const connections = next.connections.map(row => (ids.includes(row.id) ? rows.get(queue.shift()!)! : row))

    return { ...next, connections, primary: ids[0], lastUsed: ids[0] }
  }
}

export function cloudSelectionChanges({ before, after }: RegistrySnapshots): ConnectionsChange[] {
  const previous = new Map(before.connections.map(row => [row.id, row]))
  const changes: ConnectionsChange[] = []

  for (const row of after.connections) {
    const existing = previous.get(row.id)
    if (existing && connectionDialFieldsChanged(existing, row)) {
      changes.push({ connectionId: row.id, reason: 'updated' })
    } else if (row.id === after.primary) {
      // One registry refresh covers every new or renamed row in the batch.
      changes.push({ connectionId: row.id, reason: 'saved' })
    }
  }

  return changes
}

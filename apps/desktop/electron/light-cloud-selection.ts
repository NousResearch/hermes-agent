import { normalizeRemoteBaseUrl } from './connection-config'
import {
  connectionDialFieldsChanged,
  type ConnectionRegistry,
  reconcileAppliedGlobalConnection
} from './connection-registry'
import type { ConnectionsChange, RegistrySnapshots } from './gateway-connections-store'

interface PickedAgent {
  id: string
  name: string
  dashboardUrl: string | null
}

interface Selection {
  mode: string
  remoteUrl: string
  remoteAuthMode: string
  cloudName: string
  cloudOrg?: string
  cloudSelection: PickedAgent[]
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

  const picks = rows.map(({ id, name, dashboardUrl }) => ({ id, name, url: normalizeRemoteBaseUrl(dashboardUrl) }))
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
  for (const [index, { name, url }] of picks.entries()) {
    try {
      await test({ ...input, remoteUrl: url, cloudName: name })
    } catch (error) {
      throw new CloudPickError(index, error)
    }
  }

  function reconcile(registry: ConnectionRegistry, { id, name, url }: (typeof picks)[number]) {
    const remote = { name, url, authMode: 'oauth', org: input.cloudOrg }

    return reconcileAppliedGlobalConnection(registry, { mode: 'cloud', remote }, id)
  }

  return (registry: ConnectionRegistry) => {
    checkBindings()

    // Each apply selects its own row; the first pick stays active.
    let next = registry
    const ids = picks.map(pick => {
      next = reconcile(next, pick)
      return next.primary
    })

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

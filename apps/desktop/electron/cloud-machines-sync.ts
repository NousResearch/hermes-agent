/**
 * cloud-machines-sync.ts
 *
 * The pure half of the Hermes Cloud machine sync: fold one account's SUCCESSFUL listing into
 * the saved-connections registry. Rules (mirroring the mobile app's PortalAgentsSync):
 *
 *   - a machine with a dashboard that is not STARTING gets a `cloud` / `oauth` row carrying
 *     `cloudAccountId`, `cloudMachineId`, `autoDiscovered: true`, labelled with its name (the
 *     team name is appended on a label collision);
 *   - a row the user saved by hand at the same URL is ADOPTED: it gains the ids, keeps its
 *     label and stays `autoDiscovered` unset;
 *   - a machine whose dashboard URL changed moves its row (same id);
 *   - a saved machine absent from the listing is never deleted here (the snapshot reports it
 *     `missing`); a failed listing never reaches this module;
 *   - primary / last-used are never touched (offer, don't hijack).
 */

import { cloudDashboardUrlAllowed } from './cloud-agent-auth'
import type { CloudMachineRow } from './cloud-machine-api'
import {
  connectionIdForLabel,
  type ConnectionRegistry,
  labelKey,
  type RegistryConnection,
  uniqueLabel
} from './connection-registry'

export interface CloudSyncChange {
  connectionId: string
  reason: 'removed' | 'saved' | 'updated'
}

export interface CloudSyncResult {
  registry: ConnectionRegistry
  changes: CloudSyncChange[]
}

/** Connectable now: a provisioned https dashboard on a machine that is not still starting. */
export function isConnectableMachine(machine: CloudMachineRow): boolean {
  return Boolean(machine.dashboardUrl) && machine.status !== 'STARTING' && cloudDashboardUrlAllowed(machine.dashboardUrl!)
}

function keyOf(normalize: (url: string) => string, url: unknown): null | string {
  try {
    return url ? normalize(String(url)) : null
  } catch {
    return null
  }
}

function labelFor(machine: CloudMachineRow, teamName: string, taken: Set<string>): string {
  const name = machine.name.trim() || machine.id
  const candidate = taken.has(labelKey(name)) && teamName ? `${name} (${teamName})` : name

  return uniqueLabel(candidate, taken)
}

export function reconcileCloudMachines(
  registry: ConnectionRegistry,
  input: { accountId: string; teamName: string; machines: CloudMachineRow[] },
  normalize: (url: string) => string
): CloudSyncResult {
  const connections: RegistryConnection[] = registry.connections.map(c => ({ ...c }))
  const changes: CloudSyncChange[] = []

  for (const machine of input.machines.filter(isConnectableMachine)) {
    const url = keyOf(normalize, machine.dashboardUrl)

    if (!url) {
      continue
    }

    const atUrl = connections.find(c => (c.kind === 'cloud' || c.kind === 'remote') && keyOf(normalize, c.url) === url)

    const own = connections.find(
      c => c.cloudAccountId === input.accountId && c.cloudMachineId === machine.id
    )

    if (own) {
      // Moved: its dashboard URL changed and no other row already claims the new one.
      if (keyOf(normalize, own.url) !== url && !atUrl) {
        own.url = url
        changes.push({ connectionId: own.id, reason: 'updated' })
      }

      continue
    }

    if (atUrl) {
      // A row at this URL already: adopt a hand-saved one; one another account owns stays.
      if (!atUrl.cloudMachineId) {
        atUrl.cloudAccountId = input.accountId
        atUrl.cloudMachineId = machine.id
        changes.push({ connectionId: atUrl.id, reason: 'updated' })
      }

      continue
    }

    const takenLabels = new Set(connections.map(c => labelKey(c.label)))
    const label = labelFor(machine, input.teamName, takenLabels)
    const id = connectionIdForLabel(label, connections.map(c => c.id))

    connections.push({
      id,
      kind: 'cloud',
      label,
      url,
      authMode: 'oauth',
      name: machine.name,
      cloudAccountId: input.accountId,
      cloudMachineId: machine.id,
      autoDiscovered: true
    })
    changes.push({ connectionId: id, reason: 'saved' })
  }

  return { registry: changes.length ? { ...registry, connections } : registry, changes }
}

/** Saved rows for this account that the latest successful listing no longer names. */
export function missingMachineConnections(
  registry: ConnectionRegistry,
  accountId: string,
  listedIds: Iterable<string>
): RegistryConnection[] {
  const listed = new Set(listedIds)

  return registry.connections.filter(c => c.cloudAccountId === accountId && c.cloudMachineId && !listed.has(c.cloudMachineId))
}

/**
 * Signing an account out: its auto-saved rows are to be removed (returned, the caller tears
 * them down like a user removal), and hand-saved rows it adopted lose the ids only.
 */
export function detachAccountConnections(
  registry: ConnectionRegistry,
  accountId: string
): { registry: ConnectionRegistry; removeIds: string[]; changes: CloudSyncChange[] } {
  const removeIds: string[] = []
  const changes: CloudSyncChange[] = []

  const connections = registry.connections.map(c => {
    if (c.cloudAccountId !== accountId) {
      return c
    }

    if (c.autoDiscovered) {
      removeIds.push(c.id)

      return c
    }

    const { cloudAccountId: _account, cloudMachineId: _machine, autoDiscovered: _auto, ...rest } = c
    changes.push({ connectionId: c.id, reason: 'updated' })

    return rest
  })

  return { registry: changes.length ? { ...registry, connections } : registry, removeIds, changes }
}

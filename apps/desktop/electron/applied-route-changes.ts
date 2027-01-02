import { connectionDialFieldsChanged } from './connection-registry'
import type { ConnectionsChange, RegistrySnapshots } from './gateway-connections-store'

/**
 * The saved URL and Cloud gateways a Settings Apply now dials differently.
 *
 * Apply re-homes the primary, but the connections already open to the same saved gateway
 * (`conn:<id>::<agent>`) keep the token and endpoint they were dialed with. Each gateway named here
 * is published as `updated`, which drops them, the same as an edit in the machine list.
 *
 * A gateway this Apply saved for the first time has nothing open. An SSH machine is managed by its
 * own editor, which already publishes its changes.
 */
export function retargetedGateways({ before, after }: RegistrySnapshots): ConnectionsChange[] {
  const previous = new Map(before.connections.map(row => [row.id, row]))

  return after.connections
    .filter(row => row.kind === 'remote' || row.kind === 'cloud')
    .filter(row => {
      const existing = previous.get(row.id)

      return existing !== undefined && connectionDialFieldsChanged(existing, row)
    })
    .map(row => ({ connectionId: row.id, reason: 'updated' }))
}

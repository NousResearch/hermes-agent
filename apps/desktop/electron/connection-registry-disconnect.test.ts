import { describe, expect, it } from 'vitest'

import { LOCAL_CONNECTION_ID, normalizeRegistry, removeConnection } from './connection-registry'

describe('Cloud machine disconnect suppression in connection-registry', () => {
  it('records disconnectedCloudMachines for linked Cloud rows and dedupes them in normalizeRegistry', () => {
    const withCloud = normalizeRegistry({
      version: 2,
      primary: 'alpha',
      lastUsed: 'alpha',
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: 'alpha',
          kind: 'cloud',
          label: 'Alpha',
          url: 'https://alpha.example',
          authMode: 'oauth',
          cloudAccountId: 'u1:o1',
          cloudMachineId: 'm1',
          autoDiscovered: true
        },
        { id: 'plain', kind: 'remote', label: 'Plain', url: 'https://plain.example', authMode: 'oauth' }
      ]
    })

    const afterCloud = removeConnection(withCloud, 'alpha')
    expect(afterCloud.primary).toBe(LOCAL_CONNECTION_ID)
    expect(afterCloud.lastUsed).toBe(LOCAL_CONNECTION_ID)
    expect(afterCloud.disconnectedCloudMachines).toEqual([{ accountId: 'u1:o1', machineId: 'm1' }])

    const afterPlain = removeConnection(afterCloud, 'plain')
    expect(afterPlain.disconnectedCloudMachines).toEqual([{ accountId: 'u1:o1', machineId: 'm1' }])

    const normalized = normalizeRegistry({
      ...afterPlain,
      disconnectedCloudMachines: [
        { accountId: ' u1:o1 ', machineId: ' m1 ' },
        { accountId: 'u1:o1', machineId: 'm1' },
        { accountId: '', machineId: 'm2' },
        null,
        { accountId: 'u1:o1', machineId: 'm2' }
      ]
    })
    expect(normalized.disconnectedCloudMachines).toEqual([
      { accountId: 'u1:o1', machineId: 'm1' },
      { accountId: 'u1:o1', machineId: 'm2' }
    ])
    expect('disconnectedCloudMachines' in normalizeRegistry({ version: 2, connections: [] })).toBe(false)
  })
})

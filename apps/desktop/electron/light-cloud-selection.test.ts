import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { expect, it, vi } from 'vitest'

import { migrateV1ToRegistry, normalizeRegistry, removeConnection } from './connection-registry'
import { createGatewayConnectionsStore } from './gateway-connections-store'
import { cloudSelectionChanges, cloudSelectionFailure, keptOutOfSetup, prepareCloudSelection } from './light-cloud-selection'
import { userDeviceTargetKey } from './user-device/target'

const selected = ['east', 'west'].map(id => ({ id, name: 'Research', dashboardUrl: `https://${id}.example/` }))
const request = {
  mode: 'cloud',
  remoteUrl: 'https://east.example',
  remoteAuthMode: 'oauth',
  cloudName: 'Research',
  cloudOrg: 'org-1',
  cloudSelection: selected
}
const registry = migrateV1ToRegistry({ mode: 'remote', remote: { url: 'https://existing.example', authMode: 'oauth' } })
const current = (url: string, id: string) => url === `https://${id}.example`

it('preflights every selected agent and restores the first selection after a registry round trip', async () => {
  const test = vi.fn(async () => ({ ok: true }))
  const apply = await prepareCloudSelection(request, current, test)
  expect(test.mock.calls).toHaveLength(2)
  const restored = normalizeRegistry(JSON.parse(JSON.stringify(apply(registry))))
  const agents = restored.connections.filter(c => c.kind === 'cloud')
  expect(agents).toHaveLength(2)
  expect(new Set(agents.map(c => c.label)).size).toBe(2)
  expect(agents.find(c => c.id === restored.primary)).toMatchObject({
    url: 'https://east.example',
    org: 'org-1',
    authMode: 'oauth',
    name: 'Research'
  })
  expect(restored.lastUsed).toBe(restored.primary)
  expect(restored.connections.find(c => c.id === registry.primary)?.url).toBe('https://existing.example')
  expect(apply(restored).connections).toEqual(restored.connections)
})

it('saves agents picked again in their new order, so removing the first opens the second', async ({ onTestFinished }) => {
  const root = mkdtempSync(path.join(tmpdir(), 'light-order-'))
  onTestFinished(() => rmSync(root, { force: true, recursive: true }))
  const open = () =>
    createGatewayConnectionsStore({ root, userData: root, legacyRegistry: () => registry, decrypt: () => '' })
  const store = open()
  // As Apply does: read, let another app save, then write what was picked against the list it read.
  const pick = async (order: string, meanwhile?: string) => {
    const cloudSelection = [...order].map(id => ({ id, name: id, dashboardUrl: `https://${id}.example/` }))
    const input = { ...request, cloudName: order[0], cloudSelection, remoteUrl: cloudSelection[0].dashboardUrl }
    const apply = await prepareCloudSelection(input, current, vi.fn())
    const base = store.read()
    if (meanwhile) {
      const other = open()
      const row = { id: meanwhile, kind: 'ssh' as const, label: meanwhile, host: 'h' }
      other.write({ ...other.read(), connections: [...other.read().connections, row] })
    }
    store.write(apply(base), base)
    return open().read()
  }
  const names = (saved: typeof registry) => saved.connections.map(row => row.name || row.id)
  const before = names(store.read())

  expect(names(await pick('abc'))).toEqual([...before, 'a', 'b', 'c'])
  // Only the picks trade places: what was not picked, and what another app just added, stay put.
  const again = await pick('cba', 'desk')
  expect(names(again)).toEqual([...before, 'c', 'b', 'a', 'desk'])
  expect(names(removeConnection(again, again.primary))).toEqual([...before, 'b', 'a', 'desk'])
  // A new agent picked ahead of a saved one goes ahead of it.
  expect(names(await pick('xb', 'web'))).toEqual([...before, 'c', 'x', 'a', 'desk', 'web', 'b'])
})

it('requires fresh device consent when Portal replaces an agent at the same URL in the same org', async () => {
  const select = async (id: string) =>
    prepareCloudSelection({ ...request, cloudSelection: [{ ...selected[0], id }] }, () => true, vi.fn())
  const first = await select('east')
  const replacement = await select('replacement')
  const before = normalizeRegistry(first(registry))
  const after = normalizeRegistry(replacement(before))
  const original = before.connections.find(row => row.id === before.primary)!
  const current = after.connections.find(row => row.id === before.primary)!

  expect(current).toMatchObject({ url: original.url, org: original.org })
  expect(userDeviceTargetKey(current)).not.toBe(userDeviceTargetKey(original))
  expect(cloudSelectionChanges({ before, after })).toEqual([{ connectionId: before.primary, reason: 'updated' }])
  expect(replacement(after).connections).toEqual(after.connections)
})

it('keeps gateway ownership and disconnect suppression for the same Cloud machine, not a reused URL', async () => {
  const apply = await prepareCloudSelection(request, current, async () => ({ ok: true }))
  const saved = selected.map(({ id, dashboardUrl }) => ({
    id: `saved-${id}`,
    label: `My ${id}`,
    kind: 'cloud',
    url: dashboardUrl,
    authMode: 'oauth',
    cloudMachineId: id,
    cloudAccountId: 'user:org-1',
    ...(id === 'east' ? { autoDiscovered: true } : {})
  }))
  const restored = normalizeRegistry(JSON.parse(JSON.stringify(apply(normalizeRegistry({ connections: saved })))))
  expect(restored.primary).toBe('saved-east')
  for (const { url, ...expected } of saved) {
    const row = restored.connections.find(c => c.id === expected.id)
    expect(row).toMatchObject({ ...expected, url: new URL(url).origin })
    expect(row?.autoDiscovered).toBe(expected.autoDiscovered)
    expect(removeConnection(restored, expected.id).disconnectedCloudMachines).toEqual([
      { accountId: expected.cloudAccountId, machineId: expected.cloudMachineId }
    ])
  }

  const before = normalizeRegistry({ connections: [{ ...saved[0], cloudMachineId: 'previous' }] })
  const reused = apply(before)
  expect(cloudSelectionChanges({ before, after: reused })).toEqual([{ connectionId: 'saved-east', reason: 'updated' }])
  const replacement = reused.connections.find(c => c.id === 'saved-east')
  expect(replacement).toBeDefined()
  expect(replacement).not.toHaveProperty('cloudMachineId')
  expect(replacement).not.toHaveProperty('cloudAccountId')
  expect(replacement).not.toHaveProperty('autoDiscovered')
})

it('updates only rows whose auth or Cloud binding changed in the committed selection', async ({ onTestFinished }) => {
  const root = mkdtempSync(path.join(tmpdir(), 'light-selection-'))
  onTestFinished(() => rmSync(root, { force: true, recursive: true }))
  const cloud = { kind: 'cloud', authMode: 'oauth', org: request.cloudOrg, name: 'Research' }
  const legacy = normalizeRegistry({
    connections: [
      {
        ...cloud,
        id: 'lab',
        label: 'Lab',
        url: 'https://west.example',
        authMode: 'token',
        token: { encoding: 'plain', value: 'fixture' }
      },
      {
        ...cloud,
        id: 'old',
        label: 'Old',
        url: 'https://north.example',
        cloudAccountId: 'user:org-1',
        cloudMachineId: 'previous'
      },
      { ...cloud, id: 'keep', label: 'Keep', url: 'https://south.example', name: 'Old name', portalAgentId: 'south' },
      { ...cloud, id: 'other', label: 'Other', url: 'https://other.example' }
    ]
  })
  const open = () =>
    createGatewayConnectionsStore({ root, userData: root, legacyRegistry: () => legacy, decrypt: () => '' })
  const store = open()
  const extra = ['north', 'south'].map(id => ({ id, name: 'Research', dashboardUrl: `https://${id}.example` }))
  const apply = await prepareCloudSelection({ ...request, cloudSelection: [...selected, ...extra] }, current, vi.fn())
  const base = store.read()
  const next = apply(base)
  // A different writer's newer edit survives the rebase and is not part of this pick.
  open().write(
    { ...base, connections: base.connections.map(c => (c.id === 'other' ? { ...c, org: 'org-2' } : c)) },
    base
  )

  const changes = cloudSelectionChanges(store.write(next, base))
  expect(changes).toEqual(
    expect.arrayContaining([
      { connectionId: 'lab', reason: 'updated' },
      { connectionId: 'old', reason: 'updated' },
      { connectionId: next.primary, reason: 'saved' }
    ])
  )
  expect(changes).toHaveLength(3)
  const saved = store.read()
  expect(saved.connections.find(c => c.id === 'other')?.org).toBe('org-2')
  expect(cloudSelectionChanges(store.write(apply(saved), saved))).toEqual([
    { connectionId: saved.primary, reason: 'saved' }
  ])
})

it('does not apply any picks if the second preflight fails or the discovery changes before commit', async () => {
  const test = vi.fn().mockResolvedValueOnce({ ok: true }).mockRejectedValueOnce(new Error('socket blocked'))
  await expect(prepareCloudSelection(request, current, test).catch(cloudSelectionFailure)).resolves.toEqual({ failedPick: 1 })
  expect(() => cloudSelectionFailure(new Error('write failed'))).toThrow('write failed')
  const binding = vi.fn(current)
  const apply = await prepareCloudSelection(request, binding, async () => ({ ok: true }))
  binding.mockReturnValue(false)
  expect(() => apply(registry)).toThrow(expect.objectContaining({ failedPick: 0 }))
  expect(registry.connections.some(c => c.kind === 'cloud')).toBe(false)
  await expect(
    prepareCloudSelection({ ...request, remoteUrl: 'https://other.example' }, current, test)
  ).rejects.toThrow()
})

it('adds the other agents without contacting them or touching what the user already saved', async () => {
  const other = (id: string, dashboardUrl: null | string = `https://${id}.example`) => ({ id, name: id, dashboardUrl })
  const saved = normalizeRegistry({
    connections: [
      { id: 'mine', kind: 'remote', label: 'Mine', url: 'https://south.example', authMode: 'token', token: { encoding: 'plain', value: 'fixture' } }
    ],
    disconnectedCloudMachines: [{ accountId: 'user:org-1', machineId: 'gone' }]
  })
  const test = vi.fn(async () => ({ ok: true }))
  const apply = await prepareCloudSelection(
    {
      ...request,
      cloudSelection: [selected[0]],
      cloudOthers: [other('west'), other('south'), other('gone'), other('bare', null), other('unlisted'), other('north')]
    },
    (url, id) => id !== 'unlisted' && current(url, id),
    test
  )
  expect(test).toHaveBeenCalledOnce()
  const next = normalizeRegistry(JSON.parse(JSON.stringify(apply(saved))))
  const rows = next.connections.filter(row => row.kind !== 'local')
  expect(rows.map(row => [row.url, row.portalAgentId])).toEqual([
    ['https://south.example', undefined],
    ['https://east.example', 'east'],
    ['https://west.example', 'west'],
    ['https://north.example', 'north']
  ])
  expect(rows[0]).toEqual(saved.connections.find(row => row.id === 'mine'))
  expect(next.connections.find(row => row.id === next.primary)?.url).toBe('https://east.example')
  expect(next.lastUsed).toBe(next.primary)
})

it('never opens by itself an agent the user disconnected or saved another way, but opens one they pick', async () => {
  const at = (row: object) => normalizeRegistry({ connections: [{ id: 'mine', label: 'Mine', url: 'https://east.example', ...row }] })
  const kept = [
    at({ kind: 'remote', authMode: 'token', token: { encoding: 'plain', value: 'fixture' } }),
    at({ kind: 'cloud', authMode: 'oauth', headers: { 'X-Proxy': { encoding: 'plain', value: 'fixture' } } }),
    at({ kind: 'cloud', authMode: 'oauth', portalAgentId: 'replaced' }),
    // Saved by hand, then adopted by full Desktop's gateway, which never marks such a row autoDiscovered.
    at({ kind: 'cloud', cloudAccountId: 'a', cloudMachineId: 'east' }),
    at({ kind: 'cloud', cloudAccountId: 'a', cloudMachineId: 'east', headers: { 'X-Proxy': { encoding: 'plain', value: 'fixture' } } }),
    normalizeRegistry({ disconnectedCloudMachines: [{ accountId: 'user:org-1', machineId: 'east' }] })
  ]
  const [east] = selected
  const pick = { ...request, cloudSelection: [east] }

  for (const saved of kept) {
    expect(keptOutOfSetup(saved, east)).toBe(true)
    // Another app can save or disconnect it after setup read the list.
    const automatic = await prepareCloudSelection({ ...pick, cloudAutomatic: true }, current, vi.fn())
    const refused = await Promise.resolve(saved).then(automatic).catch(cloudSelectionFailure)
    expect(refused).toEqual({ failedPick: 0 })
    const picked = await prepareCloudSelection(pick, current, vi.fn())
    expect(picked(saved).primary).not.toBe('local')
  }

  for (const saved of [registry, at({ kind: 'cloud', portalAgentId: 'east' }), at({ kind: 'cloud', cloudAccountId: 'a', cloudMachineId: 'east', autoDiscovered: true })]) {
    expect(keptOutOfSetup(saved, east)).toBe(false)
    const automatic = await prepareCloudSelection({ ...pick, cloudAutomatic: true }, current, vi.fn())
    const next = automatic(saved)
    expect(next.connections.find(row => row.id === next.primary)?.url).toBe('https://east.example')
  }
})

it('gives only a sleeping agent the time to wake', async () => {
  const test = vi.fn(async (_input: object) => ({ ok: true }))
  const cloudSelection = [{ ...selected[0], isSleeping: true }, selected[1]]
  await prepareCloudSelection({ ...request, cloudSelection }, current, test)
  expect(test.mock.calls.map(([input]) => (input as { statusTimeoutMs?: number }).statusTimeoutMs)).toEqual([120_000, undefined])
})

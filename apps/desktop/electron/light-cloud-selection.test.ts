import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { expect, it, vi } from 'vitest'

import { migrateV1ToRegistry, normalizeRegistry, removeConnection } from './connection-registry'
import { createGatewayConnectionsStore } from './gateway-connections-store'
import { cloudSelectionChanges, cloudSelectionFailure, prepareCloudSelection } from './light-cloud-selection'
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

it('saves agents picked again in their new order, so removing the first opens the second', async () => {
  const agents = ['a', 'b', 'c'].map(id => ({ id, name: id, dashboardUrl: `https://${id}.example/` }))
  const pick = async (cloudSelection: typeof agents) =>
    prepareCloudSelection(
      { ...request, cloudName: cloudSelection[0].name, cloudSelection, remoteUrl: cloudSelection[0].dashboardUrl },
      current,
      vi.fn()
    )
  const names = (saved: typeof registry) => saved.connections.filter(row => row.kind === 'cloud').map(row => row.name)
  const first = normalizeRegistry((await pick(agents))(registry))
  const again = normalizeRegistry((await pick([...agents].reverse()))(first))

  expect(names(first)).toEqual(['a', 'b', 'c'])
  expect(names(again)).toEqual(['c', 'b', 'a'])
  // The rows are the same ones, and what was not picked stays where it was.
  expect(new Set(again.connections.map(row => row.id))).toEqual(new Set(first.connections.map(row => row.id)))
  expect(again.connections.findIndex(row => row.id === registry.primary)).toBe(
    first.connections.findIndex(row => row.id === registry.primary)
  )
  expect(names(removeConnection(again, again.primary))).toEqual(['b', 'a'])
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

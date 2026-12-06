/**
 * Behaviour tests for the Hermes Cloud machine sync (registry folding), the provider account
 * (local gateway login) and create's idempotency contract.
 */

import { expect, test } from 'vitest'

import { httpStatusError } from './api-transport'
import { createCloudAgentRegistry } from './cloud-agent-auth'
import { type CloudMachineApi, type CloudMachineRow, createMachineWithRetries } from './cloud-machine-api'
import { detachAccountConnections, missingMachineConnections, reconcileCloudMachines } from './cloud-machines-sync'
import { createProviderAccount } from './cloud-provider-account'
import { type ConnectionRegistry, normalizeRegistry } from './connection-registry'

const norm = (url: string) => String(url).trim().replace(/\/+$/, '')

const machine = (over: Partial<CloudMachineRow> = {}): CloudMachineRow => ({
  id: 'm1',
  name: 'Atlas',
  status: 'RUNNING',
  dashboardUrl: 'https://atlas.example',
  dashboardGatewayState: 'active',
  isSleeping: false,
  health: 'HEALTHY',
  ...over
})

const baseRegistry = (connections: any[] = []): ConnectionRegistry =>
  normalizeRegistry({ version: 2, primary: 'local', connections: [{ id: 'local', kind: 'local', label: 'This device' }, ...connections] })

test('sync saves connectable machines as auto-discovered cloud rows and skips starting ones', () => {
  const { registry, changes } = reconcileCloudMachines(
    baseRegistry(),
    { accountId: 'u:o', teamName: 'Team', machines: [machine(), machine({ id: 'm2', name: 'Boot', status: 'STARTING', dashboardUrl: 'https://b.example' }), machine({ id: 'm3', dashboardUrl: null })] },
    norm
  )

  const rows = registry.connections.filter(c => c.kind === 'cloud')
  expect(rows).toHaveLength(1)
  expect(rows[0]).toMatchObject({ label: 'Atlas', url: 'https://atlas.example', authMode: 'oauth', cloudAccountId: 'u:o', cloudMachineId: 'm1', autoDiscovered: true })
  expect(changes).toEqual([{ connectionId: rows[0].id, reason: 'saved' }])
  expect(registry.primary).toBe('local')
  // The fields survive the shared store's normalize round trip.
  expect(normalizeRegistry(JSON.parse(JSON.stringify(registry))).connections.find(c => c.kind === 'cloud')).toMatchObject({ cloudMachineId: 'm1', autoDiscovered: true })
})

test('a label collision appends the team name', () => {
  const { registry } = reconcileCloudMachines(
    baseRegistry([{ id: 'atlas', kind: 'remote', label: 'Atlas', url: 'https://other.example', authMode: 'token' }]),
    { accountId: 'u:o', teamName: 'Lab', machines: [machine()] },
    norm
  )

  expect(registry.connections.find(c => c.cloudMachineId === 'm1')?.label).toBe('Atlas (Lab)')
})

test('a hand-saved row at the same URL is adopted, keeping its label and staying manual', () => {
  const { registry, changes } = reconcileCloudMachines(
    baseRegistry([{ id: 'mine', kind: 'cloud', label: 'My box', url: 'https://atlas.example/', authMode: 'oauth' }]),
    { accountId: 'u:o', teamName: 'T', machines: [machine()] },
    norm
  )

  expect(registry.connections.filter(c => c.kind === 'cloud')).toHaveLength(1)
  expect(registry.connections.find(c => c.id === 'mine')).toMatchObject({ label: 'My box', cloudAccountId: 'u:o', cloudMachineId: 'm1' })
  expect(registry.connections.find(c => c.id === 'mine')?.autoDiscovered).toBeUndefined()
  expect(changes).toEqual([{ connectionId: 'mine', reason: 'updated' }])
})

test('a moved dashboard moves its row; a vanished machine is reported missing, not deleted', () => {
  const first = reconcileCloudMachines(baseRegistry(), { accountId: 'u:o', teamName: 'T', machines: [machine()] }, norm).registry
  const id = first.connections.find(c => c.cloudMachineId === 'm1')!.id
  const moved = reconcileCloudMachines(first, { accountId: 'u:o', teamName: 'T', machines: [machine({ dashboardUrl: 'https://new.example' })] }, norm)

  expect(moved.registry.connections.find(c => c.id === id)?.url).toBe('https://new.example')
  expect(moved.changes).toEqual([{ connectionId: id, reason: 'updated' }])

  const gone = reconcileCloudMachines(moved.registry, { accountId: 'u:o', teamName: 'T', machines: [] }, norm)
  expect(gone.changes).toEqual([])
  expect(gone.registry.connections.some(c => c.id === id)).toBe(true)
  expect(missingMachineConnections(gone.registry, 'u:o', []).map(c => c.id)).toEqual([id])
})

test("removing an account removes its auto-saved rows and un-adopts the user's own", () => {
  let registry = baseRegistry([{ id: 'mine', kind: 'cloud', label: 'Mine', url: 'https://mine.example', authMode: 'oauth' }])
  registry = reconcileCloudMachines(
    registry,
    { accountId: 'u:o', teamName: 'T', machines: [machine(), machine({ id: 'm2', name: 'Mine2', dashboardUrl: 'https://mine.example' })] },
    norm
  ).registry

  const auto = registry.connections.find(c => c.cloudMachineId === 'm1')!.id
  const detached = detachAccountConnections(registry, 'u:o')

  expect(detached.removeIds).toEqual([auto])
  expect(detached.registry.connections.find(c => c.id === 'mine')).toEqual({ id: 'mine', kind: 'cloud', label: 'Mine', url: 'https://mine.example', authMode: 'oauth' })
})

function providerHarness(answers: Record<string, (body?: any) => any>) {
  const calls: Array<{ path: string; method: string; headers?: Record<string, string> }> = []
  const tokens = new Map<string, any>()

  const provider = createProviderAccount({
    localGateway: () => async (path, request) => {
      calls.push({ path, method: request.method, headers: request.headers })
      const answer = answers[`${request.method} ${path}`]

      if (!answer) {
        throw httpStatusError(404, '{"code":"not_found"}')
      }

      return answer(request.body)
    },
    registry: createCloudAgentRegistry({ readText: () => { throw new Error('ENOENT') }, writeText: () => undefined }, norm),
    normalizeBaseUrl: norm,
    agentTokens: {
      store: (url, t) => void tokens.set(url, t),
      clear: url => void tokens.delete(url),
      load: url => tokens.get(url) ?? null,
      urls: () => [...tokens.keys()]
    }
  })

  return { provider, calls, tokens }
}

const LISTING = {
  agents: [{ id: 'm1', name: 'Atlas', status: 'RUNNING', dashboardUrl: 'https://atlas.example', isSleeping: true, health: 'HEALTHY' }],
  org: { id: 'org1', slug: 'o', name: 'Org', isPersonal: false, role: 'OWNER' },
  account: { userId: 'user1', label: 'me@x' }
}

test('the provider account exists only while the local login lists, keyed user:org', async () => {
  const signedOut = providerHarness({
    'GET /api/cloud/agents': () => {
      throw httpStatusError(409, '{"code":"portal_signin_required","message":"x"}')
    }
  })
  expect(await signedOut.provider.list()).toBeNull()
  expect(signedOut.provider.describe()).toBeNull()

  const { provider } = providerHarness({ 'GET /api/cloud/agents': () => LISTING })
  const listing = await provider.list()

  expect(listing?.machines[0]).toMatchObject({ id: 'm1', isSleeping: true })
  expect(provider.describe()).toMatchObject({ id: 'user1:org1', source: 'provider', canConnect: true, canCreate: true, label: 'me@x' })
})

test('a provider exchange answered exchange_unsupported turns canConnect off', async () => {
  const { provider } = providerHarness({
    'GET /api/cloud/agents': () => LISTING,
    'POST /api/cloud/agents/m1/token': () => {
      throw httpStatusError(409, '{"code":"exchange_unsupported","message":"old portal"}')
    }
  })
  await provider.list()
  provider.auth.reconcileDiscovered(LISTING.agents as any)

  await expect(provider.auth.signIn('https://atlas.example')).rejects.toMatchObject({ needsCloudLogin: true })
  expect(provider.describe()?.canConnect).toBe(false)
  expect(provider.canMint()).toBe(false)
})

test('a provider exchange mints from the provider listing and stores the bearer by URL', async () => {
  const { provider, tokens, calls } = providerHarness({
    'GET /api/cloud/agents': () => LISTING,
    'POST /api/cloud/agents/m1/token': () => ({ access_token: 'agent-bearer', expires_in: 900, token_type: 'Bearer' })
  })
  await provider.list()
  provider.auth.reconcileDiscovered(LISTING.agents as any)
  await provider.auth.signIn('https://atlas.example', 'not-m1')

  expect(tokens.get('https://atlas.example')?.accessToken).toBe('agent-bearer')
  expect(calls.filter(c => c.path.endsWith('/token')).map(c => c.path)).toEqual(['/api/cloud/agents/m1/token'])
})

test('create reuses ONE Idempotency-Key across its own retries', async () => {
  const keys: string[] = []
  let attempt = 0

  const api: CloudMachineApi = {
    eligibility: async () => ({}),
    get: async () => ({}),
    start: async () => ({}),
    create: async (_body, key) => {
      keys.push(key)
      attempt += 1

      if (attempt === 1) {
        throw Object.assign(new Error('socket hang up'), { code: 'ECONNRESET' })
      }

      if (attempt === 2) {
        throw httpStatusError(409, '{"error":"create_in_progress"}')
      }

      return { agent: { id: 'new', name: 'N', status: 'STARTING' } }
    }
  }

  let uuids = 0
  const row = await createMachineWithRetries(api, { name: 'N' }, { randomUUID: () => `key-${++uuids}`, sleep: async () => undefined })

  expect(row).toMatchObject({ id: 'new', status: 'STARTING' })
  expect(keys).toEqual(['key-1', 'key-1', 'key-1'])
  expect(uuids).toBe(1)
})

test('create does not retry a refusal', async () => {
  let calls = 0

  const api: CloudMachineApi = {
    eligibility: async () => ({}),
    get: async () => ({}),
    start: async () => ({}),
    create: async () => {
      calls += 1
      throw httpStatusError(402, '{"error":"insufficient_balance","minBalanceUsd":5}')
    }
  }

  await expect(createMachineWithRetries(api, { name: 'N' }, { randomUUID: () => 'k', sleep: async () => undefined })).rejects.toThrow()
  expect(calls).toBe(1)
})

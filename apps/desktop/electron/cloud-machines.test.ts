/**
 * Behaviour tests for the main-process Cloud machines service: the auto-sync, a failed
 * listing changing nothing, `missing` rows, the sleep-aware roster hint, removal of an
 * account's auto-saved rows, and token routing never minting off another binding.
 */

import { expect, test } from 'vitest'

import { httpStatusError } from './api-transport'
import { createCloudAgentRegistry } from './cloud-agent-auth'
import { createCloudMachines } from './cloud-machines'
import { registerCloudMachinesIpc } from './cloud-machines-ipc'
import type { CloudMachinesSnapshot } from './cloud-machines-types'
import { createProviderAccount } from './cloud-provider-account'
import { type ConnectionRegistry, normalizeRegistry } from './connection-registry'
import { NativeAuthChangedError } from './native-access-token'

const norm = (url: string) => String(url).trim().replace(/\/+$/, '')

function harness() {
  let listing: any = {
    agents: [
      { id: 'awake', name: 'Awake', status: 'RUNNING', dashboardUrl: 'https://awake.example', isSleeping: false },
      { id: 'asleep', name: 'Asleep', status: 'RUNNING', dashboardUrl: 'https://asleep.example', isSleeping: true },
      { id: 'unknown', name: 'Unknown', status: 'RUNNING', dashboardUrl: 'https://unknown.example', isSleeping: null },
      { id: 'stopped', name: 'Stopped', status: 'STOPPED', dashboardUrl: 'https://stopped.example' }
    ],
    org: { id: 'org1', name: 'Org', slug: null, isPersonal: false, role: 'OWNER' },
    account: { userId: 'u1', label: null }
  }

  let fail = false
  let registry: ConnectionRegistry = normalizeRegistry({ version: 2, primary: 'local', connections: [] })
  const events: CloudMachinesSnapshot[] = []
  const changes: any[] = []
  const removed: string[] = []
  const tokens = new Map<string, any>()

  const provider = createProviderAccount({
    localGateway: () => async (path, request) => {
      if (fail) {
        throw httpStatusError(502, '{"code":"portal_unreachable"}')
      }

      if (request.method === 'GET' && path === '/api/cloud/agents') {
        return listing
      }

      return { access_token: `bearer-${path}`, expires_in: 900 }
    },
    registry: createCloudAgentRegistry(
      {
        readText: () => {
          throw new Error('ENOENT')
        },
        writeText: () => undefined
      },
      norm
    ),
    normalizeBaseUrl: norm,
    agentTokens: {
      store: (u, t) => void tokens.set(u, t),
      clear: u => void tokens.delete(u),
      load: u => tokens.get(u) ?? null,
      urls: () => [...tokens.keys()]
    }
  })

  const desktop: any = {
    list: () => [],
    addAccount: async () => ({ account: null, cancelled: true }),
    removeAccount: async () => true
  }

  const machines = createCloudMachines({
    desktop,
    provider,
    portalBaseUrl: () => 'https://portal.example',
    normalizeUrl: norm,
    readRegistry: () => registry,
    writeRegistry: next => {
      registry = normalizeRegistry(JSON.parse(JSON.stringify(next)))
    },
    connectionsChanged: change => changes.push(change),
    removeConnection: async id => {
      removed.push(id)
      registry = { ...registry, connections: registry.connections.filter(c => c.id !== id) }
    },
    emit: snapshot => events.push(snapshot),
    randomUUID: () => 'k'
  })

  return {
    machines,
    registry: () => registry,
    setListing: (next: any) => (listing = next),
    listing: () => listing,
    setFail: (value: boolean) => (fail = value),
    events,
    changes,
    removed,
    desktop
  }
}

const rowFor = (registry: ConnectionRegistry, machineId: string) =>
  registry.connections.find(c => c.cloudMachineId === machineId)

test('a refresh lists the provider account and saves every connectable machine', async () => {
  const h = harness()
  const snapshot = await h.machines.refresh()

  expect(snapshot.accounts.map(a => a.account.id)).toEqual(['u1:org1'])
  expect(snapshot.accounts[0].state).toBe('ready')
  expect(
    h
      .registry()
      .connections.filter(c => c.autoDiscovered)
      .map(c => c.cloudMachineId)
      .sort()
  ).toEqual(['asleep', 'awake', 'stopped', 'unknown'])
  expect(snapshot.accounts[0].machines.every(m => m.connectionId)).toBe(true)
  expect(h.registry().primary).toBe('local')
  expect(h.events.length).toBeGreaterThan(0)
})

test('a failed listing changes nothing and keeps the last good machines', async () => {
  const h = harness()
  await h.machines.refresh()
  const before = JSON.stringify(h.registry())
  h.setFail(true)
  const snapshot = await h.machines.refresh()

  expect(JSON.stringify(h.registry())).toBe(before)
  expect(snapshot.accounts[0]).toMatchObject({ state: 'error' })
  expect(snapshot.accounts[0].machines).toHaveLength(4)
  expect(snapshot.accounts[0].machines.some(m => m.missing)).toBe(false)
})

test('a machine a successful listing no longer names is reported missing, never deleted', async () => {
  const h = harness()
  await h.machines.refresh()
  h.setListing({ ...h.listing(), agents: h.listing().agents.filter((a: any) => a.id !== 'stopped') })
  const snapshot = await h.machines.refresh()

  expect(rowFor(h.registry(), 'stopped')).toBeTruthy()
  expect(snapshot.accounts[0].machines.find(m => m.id === 'stopped')).toMatchObject({ missing: true })
  expect(h.removed).toEqual([])
})

test('the roster never enumerates a sleeping or stopped machine; awake or unknown-on-RUNNING enumerates', async () => {
  const h = harness()
  const row = (id: string) => ({ cloudAccountId: 'u1:org1', cloudMachineId: id })

  // Before the account's first listing nothing is known: do not wake anything.
  expect(h.machines.shouldDeferRoster(row('awake'))).toBe(true)
  await h.machines.refresh()

  expect(h.machines.shouldDeferRoster(row('asleep'))).toBe(true)
  expect(h.machines.shouldDeferRoster(row('stopped'))).toBe(true)
  expect(h.machines.shouldDeferRoster(row('awake'))).toBe(false)
  expect(h.machines.shouldDeferRoster(row('unknown'))).toBe(false)
  expect(h.machines.shouldDeferRoster({})).toBe(false)
})

test("token routing refuses an audience the serving account's listing does not bind", async () => {
  const h = harness()
  await h.machines.refresh()

  await expect(h.machines.router.mintFor('https://awake.example', 'asleep')).rejects.toBeInstanceOf(
    NativeAuthChangedError
  )
  await expect(h.machines.router.mintFor('https://awake.example', 'awake')).resolves.toMatchObject({
    accessToken: 'bearer-/api/cloud/agents/awake/token'
  })
  expect(h.machines.router.isCloudAgentUrl('https://awake.example')).toBe(true)
})

test('the provider account cannot be removed from Desktop', async () => {
  const h = harness()
  await h.machines.refresh()

  await expect(h.machines.removeAccount('u1:org1')).rejects.toThrow(/hermes auth logout nous/)
})

test('"Change org" on the single-session channels speaks for the account it just signed in', async () => {
  const h = harness()
  const stub = (id: string, team: string) => ({
    id,
    describe: () => ({ id, org: { id: team, name: team } }),
    list: async () => ({ machines: [] }),
    auth: {},
    registry: { urls: () => [] },
    api: {},
    session: {}
  })
  const accounts = [stub('u1:org-a', 'Alpha')]

  h.desktop.list = () => accounts
  h.desktop.addAccount = async () => {
    const added = stub('u1:org-b', 'Beta')

    accounts.push(added)

    return { account: added, cancelled: false }
  }

  const handlers = new Map<string, (...args: unknown[]) => Promise<any>>()
  registerCloudMachinesIpc({ handle: (channel, run) => void handlers.set(channel, run) } as any, h.machines, {
    accounts: {} as any,
    portalBaseUrl: () => 'https://portal.example',
    clearLegacyPortalCookies: async () => undefined
  })

  expect(h.machines.primaryDesktopAccount()?.id).toBe('u1:org-a')
  await handlers.get('hermes:cloud:login')!({})
  expect(h.machines.primaryDesktopAccount()?.id).toBe('u1:org-b')
})

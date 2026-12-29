/**
 * The legacy `hermes:cloud:agent-sign-in` channel: a row the local gateway saved mints
 * through the coordinator (its gateway token route); every other URL keeps the desktop
 * sign-in's portal-confirmed exchange.
 */

import os from 'node:os'

import { expect, test, vi } from 'vitest'

import { createHermesCloudRuntime, type HermesCloudRuntime, registerHermesCloudIpc } from './hermes-cloud-runtime'

function register(routes: (url: string) => boolean) {
  const handlers = new Map<string, (...args: any[]) => Promise<any>>()
  const desktopSignIns: Array<[string, null | string]> = []
  const ensured: string[] = []

  const cloud = {
    normalizeUrl: (url: string) => url.replace(/\/+$/, ''),
    machines: { routes },
    agentAuth: {
      signIn: async (url: string, agentId: null | string) => {
        desktopSignIns.push([url, agentId])

        return { baseUrl: url, connected: true }
      }
    }
  } as unknown as HermesCloudRuntime

  registerHermesCloudIpc({ handle: (channel, handler) => void handlers.set(channel, handler as any) }, cloud, {
    portalBaseUrl: () => 'https://portal.example.test',
    clearLegacyPortalCookies: async () => true,
    ensureAgentToken: async url => {
      ensured.push(url)

      return 'PASS'
    }
  })

  const signIn = (url: string, agentId?: string) => handlers.get('hermes:cloud:agent-sign-in')!({}, url, agentId)

  return { signIn, desktopSignIns, ensured }
}

test('a gateway-saved row connects through its gateway pass, not the desktop sign-in', async () => {
  const h = register(() => true)

  await expect(h.signIn('https://m1.cloud.example.test/', 'renderer-hint')).resolves.toEqual({
    baseUrl: 'https://m1.cloud.example.test',
    connected: true
  })
  expect(h.ensured).toEqual(['https://m1.cloud.example.test/'])
  expect(h.desktopSignIns).toEqual([])
})

test('a hand-saved row (or no local gateway) keeps the desktop sign-in exchange', async () => {
  const h = register(() => false)

  await h.signIn('https://m2.cloud.example.test', 'agt_2')
  expect(h.desktopSignIns).toEqual([['https://m2.cloud.example.test', 'agt_2']])
  expect(h.ensured).toEqual([])
})

test('a hand-saved remote row the gateway adopted (machine link, kind kept) gets its machine pass', async () => {
  const calls: string[] = []
  const adopted = { id: 'mine', kind: 'remote', label: 'Mine', url: 'https://two.example.test', authMode: 'oauth' }
  const link = { cloudAccountId: 'user-1:o1', cloudMachineId: 'm2' }
  let rows: Array<Record<string, unknown>> = [adopted]

  const runtime = createHermesCloudRuntime({
    userDataDir: () => os.tmpdir(),
    portalBaseUrl: () => 'https://portal.example.test',
    normalizeUrl: url => url.replace(/\/+$/, ''),
    nativeTokens: {
      load: () => null,
      store: () => undefined,
      clear: () => undefined,
      urls: () => [],
      coordinatedStore: () => undefined,
      coordinatedClear: () => undefined
    },
    postJson: async () => ({}),
    fetchJson: async () => ({}),
    openExternal: async () => undefined,
    localGateway: () => async path => {
      calls.push(path)

      return path === '/api/cloud/machines'
        ? {
            accounts: [
              {
                account: { id: 'user-1:o1' },
                listedAt: 1,
                machines: [{ id: 'm2', dashboardUrl: 'https://two.example.test', status: 'RUNNING', isSleeping: false }]
              }
            ]
          }
        : { access_token: 'PASS-m2', expires_in: 600 }
    },
    readRegistry: () => ({ connections: rows }),
    log: () => undefined
  })

  expect(runtime.machines.routes('https://two.example.test')).toBe(false) // not linked yet: its own sign-in
  rows = [{ ...adopted, ...link }]
  expect(runtime.machines.routes('https://two.example.test')).toBe(true)
  await expect(runtime.machines.confirmedMachineId('https://two.example.test')).resolves.toBe('m2')
  await expect(runtime.machines.mint('https://two.example.test', 'm2')).resolves.toMatchObject({
    accessToken: 'PASS-m2'
  })
  expect(calls.at(-1)).toBe('/api/cloud/agents/m2/token?account=user-1%3Ao1')
  await expect(runtime.machines.shouldDeferRoster({ ...adopted, ...link })).resolves.toBe(false)
})

// The mint asks "is this a Cloud machine?" on every user open (`wake`): one saved linked row whose URL
// no longer parses must neither throw for an unrelated gateway nor hide a valid linked row after it.
test('a linked row with an unparseable URL matches nothing and hides no other row', () => {
  const link = { cloudAccountId: 'user-1:o1', cloudMachineId: 'm2' }
  const rows = [
    { id: 'broken', kind: 'remote', url: 'https://[', ...link },
    { id: 'mine', kind: 'remote', url: 'https://two.example.test', ...link }
  ]

  const runtime = createHermesCloudRuntime({
    userDataDir: () => os.tmpdir(),
    portalBaseUrl: () => 'https://portal.example.test',
    normalizeUrl: url => new URL(url).href.replace(/\/+$/, ''),
    nativeTokens: {
      load: () => null,
      store: () => undefined,
      clear: () => undefined,
      urls: () => [],
      coordinatedStore: () => undefined,
      coordinatedClear: () => undefined
    },
    postJson: async () => ({}),
    fetchJson: async () => ({}),
    openExternal: async () => undefined,
    localGateway: () => async () => ({}),
    readRegistry: () => ({ connections: rows }),
    log: () => undefined
  })

  expect(runtime.tokenRoute.isCloudAgentUrl('https://box.example.test')).toBe(false)
  expect(runtime.tokenRoute.isCloudAgentUrl('https://two.example.test')).toBe(true)
})

// Cold start (#173562): the sidebar's first roster pull defers a gateway-saved Cloud row while the
// local gateway's machine listing is still in flight. When that listing confirms the machine awake,
// the runtime's hook fires so the renderer re-enumerates instead of waiting for a window focus.
test('a cold-start deferral reaches the roster-ready hook once its listing confirms the machine awake', async () => {
  vi.useFakeTimers()

  try {
    const listing = Promise.withResolvers<unknown>()
    const link = { cloudAccountId: 'user-1:o1', cloudMachineId: 'm2' }
    const row = { id: 'mine', kind: 'remote', label: 'Mine', url: 'https://two.example.test', ...link }
    let ready = 0

    const runtime = createHermesCloudRuntime({
      userDataDir: () => os.tmpdir(),
      portalBaseUrl: () => 'https://portal.example.test',
      normalizeUrl: url => new URL(url).href.replace(/\/+$/, ''),
      nativeTokens: {
        load: () => null,
        store: () => undefined,
        clear: () => undefined,
        urls: () => [],
        coordinatedStore: () => undefined,
        coordinatedClear: () => undefined
      },
      postJson: async () => ({}),
      fetchJson: async () => ({}),
      openExternal: async () => undefined,
      localGateway: () => requestPath =>
        requestPath === '/api/cloud/machines'
          ? listing.promise
          : Promise.reject(new Error(`unexpected ${requestPath}`)),
      onDeferredRosterReady: () => void ready++,
      readRegistry: () => ({ connections: [row] }),
      log: () => undefined
    })

    const deferred = runtime.machines.shouldDeferRoster(row)
    await vi.advanceTimersByTimeAsync(1_500)
    await expect(deferred).resolves.toBe(true)
    expect(ready).toBe(0)

    listing.resolve({
      accounts: [
        {
          account: { id: link.cloudAccountId },
          machines: [{ id: 'm2', dashboardUrl: 'https://two.example.test', status: 'RUNNING', isSleeping: false }],
          listedAt: Date.now()
        }
      ]
    })
    await vi.advanceTimersByTimeAsync(1)

    expect(ready).toBe(1)
    await expect(runtime.machines.shouldDeferRoster(row)).resolves.toBe(false)
  } finally {
    vi.useRealTimers()
  }
})

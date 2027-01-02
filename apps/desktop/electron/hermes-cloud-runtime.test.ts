/**
 * The legacy `hermes:cloud:agent-sign-in` channel: a row the local gateway saved mints
 * through the coordinator (its gateway token route); every other URL keeps the desktop
 * sign-in's portal-confirmed exchange.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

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

// Light has no local gateway to list machines: its Portal rows ask the Portal itself, or the ~5s roster
// poll keeps every scale-to-zero agent awake.
test('a sleeping Portal agent is not polled, and is again once the Portal lists it awake', async () => {
  vi.useFakeTimers()
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'light-sleep-'))

  try {
    const row = { id: 'atlas', kind: 'cloud', url: 'https://atlas.example.test', portalAgentId: 'agt_1' }
    const session = { accessToken: 'AT', refreshToken: 'RT', expiresAt: Math.floor(Date.now() / 1000) + 86_400, provider: 'nous' }
    let signedIn = true
    let ready = 0
    let asked = 0
    let answer: () => Promise<unknown> = async () => ({ agents: [{ id: 'agt_1', status: 'RUNNING', isSleeping: true }] })

    const runtime = createHermesCloudRuntime({
      userDataDir: () => home,
      portalBaseUrl: () => 'https://portal.example.test',
      normalizeUrl: url => new URL(url).href.replace(/\/+$/, ''),
      nativeTokens: {
        load: () => (signedIn ? (session as any) : null),
        store: () => undefined,
        clear: () => undefined,
        urls: () => [],
        coordinatedStore: () => undefined,
        coordinatedClear: () => undefined
      },
      postJson: async () => ({}),
      fetchJson: async () => {
        asked++

        return answer()
      },
      openExternal: async () => undefined,
      localGateway: () => null,
      onDeferredRosterReady: () => void ready++,
      readRegistry: () => ({ connections: [row] }),
      log: () => undefined
    })
    const defer = () => runtime.machines.shouldDeferRoster(row)

    await expect(Promise.all([defer(), defer()])).resolves.toEqual([true, true])
    await expect(defer()).resolves.toBe(true)
    expect(asked).toBe(1)
    // A gateway the user added by hand is not the Portal's to answer for.
    await expect(runtime.machines.shouldDeferRoster({ id: 'box' } as object)).resolves.toBe(false)

    answer = async () => ({ agents: [{ id: 'agt_1', status: 'RUNNING' }] })
    await vi.advanceTimersByTimeAsync(60_000)
    await expect(defer()).resolves.toBe(false)

    // The Portal failing leaves the last answer good for its minute, then unknown, which is asleep.
    answer = () => Promise.reject(new Error('offline'))
    await vi.advanceTimersByTimeAsync(50_000)
    await expect(defer()).resolves.toBe(false)
    await vi.advanceTimersByTimeAsync(10_000)
    await expect(defer()).resolves.toBe(true)

    // A slow listing must not hold the roster; the late answer asks for a new one.
    const slow = Promise.withResolvers<unknown>()
    answer = async () => ({ agents: [{ id: 'agt_1', status: 'STOPPED' }] })
    await vi.advanceTimersByTimeAsync(60_000)
    await expect(defer()).resolves.toBe(true)
    answer = () => slow.promise
    await vi.advanceTimersByTimeAsync(60_000)
    const before = ready
    const waiting = defer()
    await vi.advanceTimersByTimeAsync(1_500)
    await expect(waiting).resolves.toBe(true)
    expect(ready).toBe(before)
    slow.resolve({ agents: [{ id: 'agt_1', status: 'RUNNING' }] })
    await vi.advanceTimersByTimeAsync(1)
    expect(ready).toBe(before + 1)

    // Setup's own listing counts at once, over an older one still in flight: it may be another account's.
    const stale = Promise.withResolvers<unknown>()
    answer = () => stale.promise
    await vi.advanceTimersByTimeAsync(60_000)
    const older = defer()
    answer = async () => ({ agents: [{ id: 'agt_1', status: 'RUNNING', isSleeping: true }] })
    await runtime.discover()
    stale.resolve({ agents: [{ id: 'agt_9', status: 'RUNNING' }] })
    await expect(older).resolves.toBe(true)
    await expect(defer()).resolves.toBe(true)

    // The Portal put another agent at the saved address: that is the one a read would wake.
    answer = async () => ({ agents: [{ id: 'agt_2', status: 'RUNNING', isSleeping: true, dashboardUrl: `${row.url}/` }] })
    await runtime.discover()
    await expect(defer()).resolves.toBe(true)

    // Even while the saved agent runs on at another address.
    answer = async () => ({
      agents: [
        { id: 'agt_1', status: 'RUNNING', dashboardUrl: 'https://moved.example.test' },
        { id: 'agt_2', status: 'RUNNING', isSleeping: true, dashboardUrl: row.url }
      ]
    })
    await runtime.discover()
    await expect(defer()).resolves.toBe(true)

    // Two agents listed at one address: which of them a read reaches is unknown.
    answer = async () => ({
      agents: [
        { id: 'agt_2', status: 'RUNNING', dashboardUrl: row.url },
        { id: 'agt_1', status: 'RUNNING', isSleeping: true, dashboardUrl: row.url }
      ]
    })
    await runtime.discover()
    await expect(defer()).resolves.toBe(true)

    // A discovery the user backed out of says nothing once a newer one has answered.
    const abandoned = Promise.withResolvers<unknown>()
    answer = () => abandoned.promise
    const fetches = asked
    const late = runtime.discover()
    await vi.advanceTimersByTimeAsync(0)
    expect(asked).toBe(fetches + 1)
    answer = async () => ({ agents: [{ id: 'agt_1', status: 'RUNNING', isSleeping: true, dashboardUrl: row.url }] })
    await runtime.discover()
    abandoned.resolve({ agents: [{ id: 'agt_1', status: 'RUNNING', dashboardUrl: row.url }] })
    await late
    await expect(defer()).resolves.toBe(true)

    // Setup is told which agents it must leave to the user.
    answer = async () => ({ agents: [{ id: 'agt_1', dashboardUrl: row.url }, { id: 'agt_2', dashboardUrl: row.url }] })
    expect((await runtime.discover()).agents.map(agent => agent.keptOut)).toEqual([undefined, true])

    // Another app can disconnect or save an agent after setup read the list: checked again before its login.
    const handlers = new Map<string, (...args: any[]) => Promise<any>>()
    registerHermesCloudIpc({ handle: (channel: string, handler: any) => void handlers.set(channel, handler) } as any, runtime, {} as any)
    const signIn = vi.spyOn(runtime.agentAuth, 'signIn').mockResolvedValue({ baseUrl: row.url, connected: true })
    const ask = (id: string, automatic?: boolean) => handlers.get('hermes:cloud:agent-sign-in')!(null, row.url, id, automatic)
    await expect(ask('agt_2', true)).resolves.toMatchObject({ connected: false })
    expect(signIn).not.toHaveBeenCalled()
    await expect(ask('agt_1', true)).resolves.toMatchObject({ connected: true })
    await expect(ask('agt_2')).resolves.toMatchObject({ connected: true })

    // Signed out, the row must dial so it can say it needs a sign-in.
    answer = async () => ({ agents: [{ id: 'agt_1', status: 'STOPPED' }] })
    signedIn = false
    await vi.advanceTimersByTimeAsync(60_000)
    await expect(defer()).resolves.toBe(false)
  } finally {
    vi.useRealTimers()
    fs.rmSync(home, { force: true, recursive: true })
  }
})

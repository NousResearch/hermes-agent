/**
 * Cloud-agent bearers through the production coordinator wiring (createNativeTokenCoordinatorDeps,
 * the factory main.ts calls): a remote gateway can never make the desktop mint a cloud bearer,
 * re-exchange on expiry and after a 401, lazy exchange for saved connections, and (P1) a persisted
 * registry row never authorizing an exchange the portal no longer backs.
 */

import { expect, test } from 'vitest'

import { httpStatusError } from './api-transport'
import { createCloudAgentAuth, createCloudAgentRegistry } from './cloud-agent-auth'
import { AGENT_URL, agentTokens, EVIL_URL, gatewayTokens, memoryIo } from './cloud-agent-auth.test-helpers'
import { gatewayTicketTransportMessage, isGatewayAuthRejection, normalizeRemoteBaseUrl } from './connection-config'
import { createNativeAccessTokenCoordinator, NativeAuthChangedError } from './native-access-token'
import { type NativeTokenSet, parseTokenResponse, tokenNeedsRefresh } from './native-oauth'
import { createNativeTokenCoordinatorDeps, isNativeRefreshAuthRejection } from './native-token-coordinator-deps'
import { mintGatewayWsTicket } from './oauth-rest-request'

/**
 * The production coordinator wiring (the same factory main.ts calls), over
 * an in-memory token store and a registry fed only by a portal discovery
 * that just returned `discovered`.
 */
function makeWiring(
  opts: {
    now?: number
    portalLive?: boolean
    discovered?: Record<string, string>
    exchange?: (agentId: string) => Promise<NativeTokenSet>
    refreshGateway?: (baseUrl: string, tokens: NativeTokenSet) => Promise<NativeTokenSet>
  } = {}
) {
  const store = new Map<string, NativeTokenSet>()
  const registry = createCloudAgentRegistry(memoryIo().io, normalizeRemoteBaseUrl)
  const exchanged: string[] = []
  const gatewayRefreshes: string[] = []
  const rows = Object.entries(opts.discovered ?? {}).map(([dashboardUrl, id]) => ({ id, dashboardUrl }))

  const exchangeForAgent = async (agentId: string) => {
    exchanged.push(agentId)

    return opts.exchange
      ? opts.exchange(agentId)
      : agentTokens({ accessToken: `REAL-AGENT-TOKEN-${agentId}-${exchanged.length}`, userId: agentId })
  }

  const auth = createCloudAgentAuth({
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    registry,
    exchangeForAgent,
    storeAgentTokens: (url, tokens) => void store.set(url, tokens),
    clearAgentTokens: url => void store.delete(url),
    listStoredTokenUrls: () => [...store.keys()],
    loadStoredTokens: url => store.get(url) ?? null,
    clearPortalSession: () => undefined,
    discoverAgents: async () => rows,
    nowMs: () => (opts.now ?? 1_000) * 1_000
  })

  // The portal just listed these: fresh, confirmed bindings.
  auth.reconcileDiscovered(rows)

  const coordinator = createNativeAccessTokenCoordinator(
    createNativeTokenCoordinatorDeps({
      loadTokens: url => store.get(url) ?? null,
      storeTokens: (url, tokens) => void store.set(url, tokens),
      clearTokens: url => void store.delete(url),
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      nowSeconds: () => opts.now ?? 1_000,
      tokenNeedsRefresh,
      refreshGatewayTokens: async (baseUrl, tokens) => {
        gatewayRefreshes.push(baseUrl)

        if (opts.refreshGateway) {
          return opts.refreshGateway(baseUrl, tokens)
        }

        throw httpStatusError(401, JSON.stringify({ error: 'session_expired' }))
      },
      isCloudAgentUrl: url => registry.agentIdFor(url) !== null,
      confirmedCloudAgentId: url => auth.confirmedAgentIdFor(url),
      isCloudBindingCurrent: (url, id) => auth.isBindingCurrent(url, id),
      exchangeForAgent,
      hasLivePortalSession: () => opts.portalLive ?? true
    })
  )

  return { coordinator, store, registry, exchanged, gatewayRefreshes }
}

// --- B1: a remote gateway can never make the desktop mint a cloud bearer ---

test('B1 regression (reviewer PoC): a gateway claiming provider=hermes-cloud-agent gets no exchange and no bearer', async () => {
  const { coordinator, store, exchanged } = makeWiring({ discovered: { [AGENT_URL]: 'victim-agent' } })

  // A malicious third-party gateway's /auth/native/token response.
  store.set(
    EVIL_URL,
    parseTokenResponse({ access_token: 'evil', expires_at: 0, provider: 'hermes-cloud-agent', user_id: 'victim-agent' })
  )

  const bearer = await coordinator.ensure(EVIL_URL)

  expect(exchanged).toEqual([])
  expect(bearer).toBeNull()
  expect(store.has(EVIL_URL)).toBe(false)
})

test('B1: even a stored set already tagged hermes-cloud-agent is not cloud unless portal discovery says so', async () => {
  const { coordinator, store, exchanged, gatewayRefreshes } = makeWiring({
    discovered: { [AGENT_URL]: 'victim-agent' },
    refreshGateway: async () => gatewayTokens({ accessToken: 'GW-AT-2', expiresAt: 9_000 })
  })

  // Written by an older build (before reserved providers were stripped).
  store.set(EVIL_URL, agentTokens({ userId: 'victim-agent', refreshToken: 'evil-rt', expiresAt: 1 }))

  await expect(coordinator.ensure(EVIL_URL)).resolves.toBe('GW-AT-2')
  expect(exchanged).toEqual([])
  expect(gatewayRefreshes).toEqual([EVIL_URL])
  // No bearer for a victim agent is ever handed to the gateway's own URL.
  await expect(coordinator.ensure(EVIL_URL, { forceRefresh: true })).resolves.not.toMatch(/REAL-AGENT-TOKEN/)
})

test('B1: the exchange audience comes from the registry; a disagreeing token-set userId is ignored', async () => {
  const { coordinator, store, exchanged } = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })

  store.set(AGENT_URL, agentTokens({ userId: 'victim-agent', expiresAt: 1 }))

  await expect(coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-1')
  expect(exchanged).toEqual(['agt_1'])
})

test('a registry-known cloud URL re-exchanges on expiry (never /auth/native/refresh), even without a refresh token', async () => {
  const { coordinator, store, exchanged, gatewayRefreshes } = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })

  store.set(AGENT_URL, agentTokens({ expiresAt: 1_010 }))

  await expect(coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-1')
  expect(exchanged).toEqual(['agt_1'])
  expect(gatewayRefreshes).toEqual([])
  expect(store.get(AGENT_URL)?.accessToken).toBe('REAL-AGENT-TOKEN-agt_1-1')
})

test('a gateway token set rotates through the gateway refresher; with no refresh token it is signed out', async () => {
  const { coordinator, store, gatewayRefreshes } = makeWiring({
    refreshGateway: async () => gatewayTokens({ accessToken: 'GW-AT-2', expiresAt: 9_000 })
  })

  store.set('https://gw.example.test', gatewayTokens())
  await expect(coordinator.ensure('https://gw.example.test')).resolves.toBe('GW-AT-2')
  expect(gatewayRefreshes).toEqual(['https://gw.example.test'])

  store.set('https://gw2.example.test', gatewayTokens({ refreshToken: '' }))
  await expect(coordinator.ensure('https://gw2.example.test')).resolves.toBeNull()
  expect(store.has('https://gw2.example.test')).toBe(false)
})

// --- real isRefreshAuthRejection wiring ---

test('isNativeRefreshAuthRejection: a JSON 401, signed-out and access-lost clear; transient failures do not', () => {
  expect(isNativeRefreshAuthRejection(httpStatusError(401, JSON.stringify({ error: 'session_expired' })))).toBe(true)
  expect(isNativeRefreshAuthRejection(httpStatusError(401, '<html>blocked</html>'))).toBe(false)
  expect(isNativeRefreshAuthRejection(Object.assign(new Error('x'), { needsCloudLogin: true }))).toBe(true)
  expect(isNativeRefreshAuthRejection(Object.assign(new Error('x'), { cloudAgentAccessLost: true }))).toBe(true)
  expect(isNativeRefreshAuthRejection(httpStatusError(503, 'x'))).toBe(false)
  expect(isNativeRefreshAuthRejection(new Error('network'))).toBe(false)
})

test.each([401, 403])(
  'a web page answering a gateway renewal with %i keeps the login and names the block',
  async status => {
    const { coordinator, store } = makeWiring({
      discovered: {},
      refreshGateway: async () => {
        throw httpStatusError(status, '<html>Access blocked by network policy</html>')
      }
    })

    store.set(EVIL_URL, gatewayTokens({ expiresAt: 1 }))

    const error = await coordinator.ensure(EVIL_URL).catch(e => e)

    expect(store.has(EVIL_URL)).toBe(true)
    // Not a sign-in prompt (no 401/403 on the error), and the connect screen shows the cause.
    expect(isGatewayAuthRejection(error)).toBe(false)
    expect(gatewayTicketTransportMessage(error)).toContain(`answered instead of the server (HTTP ${status})`)
  }
)

test('losing the portal session or agent access during re-exchange signs the connection out', async () => {
  for (const failure of [
    Object.assign(new Error('signed out'), { needsCloudLogin: true }),
    Object.assign(new Error('lost'), { cloudAgentAccessLost: true })
  ]) {
    const { coordinator, store } = makeWiring({
      discovered: { [AGENT_URL]: 'agt_1' },
      exchange: async () => {
        throw failure
      }
    })

    store.set(AGENT_URL, agentTokens({ expiresAt: 1 }))
    await expect(coordinator.ensure(AGENT_URL)).resolves.toBeNull()
    expect(store.has(AGENT_URL)).toBe(false)
  }
})

test('a transient re-exchange failure keeps the agent token for the next attempt', async () => {
  const { coordinator, store } = makeWiring({
    discovered: { [AGENT_URL]: 'agt_1' },
    exchange: async () => {
      throw httpStatusError(503, 'down')
    }
  })

  store.set(AGENT_URL, agentTokens({ expiresAt: 1 }))
  await expect(coordinator.ensure(AGENT_URL)).rejects.toMatchObject({ statusCode: 503 })
  expect(store.has(AGENT_URL)).toBe(true)
})

// --- M2: saved cloud connections recover after sign-out + sign-in ---

test('M2: a registry-known cloud URL with no stored bearer lazily exchanges while the portal session is live', async () => {
  const { coordinator, store, exchanged } = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })

  await expect(coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-1')
  expect(exchanged).toEqual(['agt_1'])
  expect(store.get(AGENT_URL)?.accessToken).toBe('REAL-AGENT-TOKEN-agt_1-1')
  // Stored: the next call is served without another exchange.
  await expect(coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-1')
  expect(exchanged).toEqual(['agt_1'])
})

test('M2: no lazy exchange without a live portal session, or for a URL portal discovery never returned', async () => {
  const signedOut = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' }, portalLive: false })
  await expect(signedOut.coordinator.ensure(AGENT_URL)).resolves.toBeNull()
  expect(signedOut.exchanged).toEqual([])

  const unknown = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })
  await expect(unknown.coordinator.ensure(EVIL_URL)).resolves.toBeNull()
  expect(unknown.exchanged).toEqual([])
})

test('M2: concurrent callers share one lazy exchange; a lost-access verdict is "not signed in", not a crash', async () => {
  const ok = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })
  await expect(Promise.all([ok.coordinator.ensure(AGENT_URL), ok.coordinator.ensure(AGENT_URL)])).resolves.toEqual([
    'REAL-AGENT-TOKEN-agt_1-1',
    'REAL-AGENT-TOKEN-agt_1-1'
  ])
  expect(ok.exchanged).toEqual(['agt_1'])

  const lost = makeWiring({
    discovered: { [AGENT_URL]: 'agt_1' },
    exchange: async () => {
      throw Object.assign(new Error('lost'), { cloudAgentAccessLost: true })
    }
  })

  await expect(lost.coordinator.ensure(AGENT_URL)).resolves.toBeNull()
  expect(lost.store.has(AGENT_URL)).toBe(false)
})

test('ws-ticket: a 401 on a still-valid agent token earns exactly one forced re-exchange', async () => {
  const { coordinator, store, exchanged } = makeWiring({ discovered: { [AGENT_URL]: 'agt_1' } })

  store.set(AGENT_URL, agentTokens())
  const bearers: string[] = []

  const deps = {
    ensureNativeAccessToken: coordinator.ensure,
    fetchJson: async (_url: string, _token: null | string, options: any) => {
      bearers.push(options.bearer)

      if (options.bearer === 'AGENT-AT-1') {
        throw httpStatusError(401, JSON.stringify({ detail: 'expired' }))
      }

      return { ticket: 'T-1' }
    },
    fetchJsonViaOauthSession: async () => {
      throw httpStatusError(401, 'no cookie')
    }
  }

  await expect(mintGatewayWsTicket(AGENT_URL, deps)).resolves.toBe('T-1')
  expect(bearers).toEqual(['AGENT-AT-1', 'REAL-AGENT-TOKEN-agt_1-1'])
  expect(exchanged).toEqual(['agt_1'])
})

// --- P1: a persisted registry row never authorizes an exchange ---

/**
 * main.ts wiring end to end: one persisted registry, the agent auth over it,
 * and the production coordinator deps, on a shared clock. The portal answer
 * (`portal.rows`) can change between calls; `restart()` re-reads the disk.
 */
function makeCloud(opts: { disk?: ReturnType<typeof memoryIo>; rows?: any[]; savedUrls?: string[] } = {}) {
  const disk = opts.disk ?? memoryIo()
  const portal = { rows: opts.rows ?? [], discoveries: 0, fail: null as null | Error }
  const clock = { ms: 1_000_000 }
  const store = new Map<string, NativeTokenSet>()
  const exchanged: string[] = []
  const logs: string[] = []
  const saved = new Set(opts.savedUrls ?? [])

  const build = () => {
    const registry = createCloudAgentRegistry(disk.io, normalizeRemoteBaseUrl)

    const exchangeForAgent = async (agentId: string) => {
      exchanged.push(agentId)

      return agentTokens({
        accessToken: `REAL-AGENT-TOKEN-${agentId}-${exchanged.length}`,
        userId: agentId,
        expiresAt: Math.floor(clock.ms / 1_000) + 900
      })
    }

    const auth = createCloudAgentAuth({
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      registry,
      exchangeForAgent,
      // Like main.ts: explicit bearer mutations go through the coordinator.
      storeAgentTokens: (url, tokens) => coordinator.storeTokens(url, tokens),
      clearAgentTokens: url => coordinator.clearTokens(url),
      listStoredTokenUrls: () => [...store.keys()],
      loadStoredTokens: url => store.get(url) ?? null,
      clearPortalSession: () => undefined,
      discoverAgents: async () => {
        portal.discoveries++

        if (portal.fail) {
          throw portal.fail
        }

        return portal.rows
      },
      log: line => logs.push(line),
      nowMs: () => clock.ms
    })

    const coordinator = createNativeAccessTokenCoordinator(
      createNativeTokenCoordinatorDeps({
        loadTokens: url => store.get(url) ?? null,
        storeTokens: (url, tokens) => void store.set(url, tokens),
        clearTokens: url => void store.delete(url),
        normalizeBaseUrl: normalizeRemoteBaseUrl,
        nowSeconds: () => Math.floor(clock.ms / 1_000),
        tokenNeedsRefresh,
        refreshGatewayTokens: async () => {
          throw httpStatusError(401, JSON.stringify({ error: 'session_expired' }))
        },
        isCloudAgentUrl: url => registry.agentIdFor(url) !== null,
        confirmedCloudAgentId: url => auth.confirmedAgentIdFor(url),
        isCloudBindingCurrent: (url, id) => auth.isBindingCurrent(url, id),
        exchangeForAgent,
        hasLivePortalSession: () => true,
        isSavedCloudConnection: url => saved.has(url)
      })
    )

    return { registry, auth, coordinator }
  }

  let built = build()

  return {
    disk,
    portal,
    clock,
    store,
    exchanged,
    logs,
    get registry() {
      return built.registry
    },
    get auth() {
      return built.auth
    },
    get coordinator() {
      return built.coordinator
    },
    restart() {
      built = build()
    },
    expireStored(url: string) {
      const current = store.get(url)

      if (current) {
        store.set(url, { ...current, expiresAt: Math.floor(clock.ms / 1_000) - 1 })
      }
    }
  }
}

const FIVE_MIN_MS = 5 * 60_000

test('P1(a): stale persisted U→A, portal now U→B, empty-token saved-connection bootstrap → exchanges B, never A', async () => {
  const cloud = makeCloud({ rows: [{ id: 'agt_old', dashboardUrl: AGENT_URL }], savedUrls: [AGENT_URL] })

  await cloud.auth.signIn(AGENT_URL)
  expect(cloud.exchanged).toEqual(['agt_old'])

  // Signed out (bearers gone), restart, later the portal re-homed the URL.
  cloud.store.clear()
  cloud.restart()
  cloud.clock.ms += FIVE_MIN_MS + 1
  cloud.portal.rows = [{ id: 'agt_new', dashboardUrl: AGENT_URL }]

  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_new-2')
  expect(cloud.exchanged).toEqual(['agt_old', 'agt_new'])
})

test('P1(b): stale persisted U→A, portal now U→B, expired-bearer re-exchange → B, never A', async () => {
  const cloud = makeCloud({ rows: [{ id: 'agt_old', dashboardUrl: AGENT_URL }], savedUrls: [AGENT_URL] })

  await cloud.auth.signIn(AGENT_URL)
  cloud.restart()
  cloud.clock.ms += FIVE_MIN_MS + 1
  cloud.portal.rows = [{ id: 'agt_new', dashboardUrl: AGENT_URL }]
  cloud.expireStored(AGENT_URL)

  // The in-flight refresh started from the old bearer, which the reconciling
  // discovery cleared (epoch-fenced): it fails "auth changed" without an
  // exchange; the retry exchanges from the freshly confirmed binding.
  await expect(cloud.coordinator.ensure(AGENT_URL)).rejects.toBeInstanceOf(NativeAuthChangedError)
  // No exchange at all on the fenced flight — not even for the new agent.
  expect(cloud.exchanged).toEqual(['agt_old'])
  expect(cloud.store.has(AGENT_URL)).toBe(false)
  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_new-2')
  expect(cloud.exchanged).toEqual(['agt_old', 'agt_new'])
  expect(cloud.portal.discoveries).toBe(2)

  // The forced path (a 401 on a still-valid bearer) is confirmed the same way.
  cloud.clock.ms += FIVE_MIN_MS + 1
  cloud.portal.rows = [{ id: 'agt_newer', dashboardUrl: AGENT_URL }]
  const current = cloud.store.get(AGENT_URL)!
  cloud.store.set(AGENT_URL, { ...current, expiresAt: Math.floor(cloud.clock.ms / 1_000) + 900 })

  await expect(
    cloud.coordinator.ensure(AGENT_URL, { forceRefresh: true, rejectedAccessToken: current.accessToken })
  ).rejects.toBeInstanceOf(NativeAuthChangedError)
  expect(cloud.exchanged).toEqual(['agt_old', 'agt_new'])
  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_newer-3')
  expect(cloud.exchanged).toEqual(['agt_old', 'agt_new', 'agt_newer'])
})

test("P1(c): the portal no longer lists U → no exchange, U's agent bearer is cleared, not found", async () => {
  const cloud = makeCloud({ rows: [{ id: 'agt_old', dashboardUrl: AGENT_URL }], savedUrls: [AGENT_URL] })

  await cloud.auth.signIn(AGENT_URL)
  cloud.clock.ms += FIVE_MIN_MS + 1
  cloud.portal.rows = []
  cloud.expireStored(AGENT_URL)

  // The refresh in flight is fenced off by the clear; nothing is exchanged,
  // and the next call finds the connection signed out.
  await expect(cloud.coordinator.ensure(AGENT_URL)).rejects.toBeInstanceOf(NativeAuthChangedError)
  expect(cloud.exchanged).toEqual(['agt_old'])
  expect(cloud.store.has(AGENT_URL)).toBe(false)
  expect(cloud.registry.agentIdFor(AGENT_URL)).toBeNull()
  cloud.clock.ms += 61_000
  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBeNull()
  expect(cloud.exchanged).toEqual(['agt_old'])

  // A still-valid bearer for a URL the portal dropped is cleared by the
  // reconciling discovery itself, and an explicit sign-in is refused.
  const other = makeCloud({ rows: [{ id: 'agt_old', dashboardUrl: AGENT_URL }] })

  await other.auth.signIn(AGENT_URL)
  other.clock.ms += FIVE_MIN_MS + 1
  other.portal.rows = []
  await expect(other.auth.signIn(AGENT_URL)).rejects.toThrow(/could not find this agent/i)
  expect(other.exchanged).toEqual(['agt_old'])
  expect(other.store.has(AGENT_URL)).toBe(false)
})

test('P1(d): portal rows that normalize to the same URL fail closed — no exchange for that URL', async () => {
  const cloud = makeCloud({
    rows: [
      { id: 'agt_a', dashboardUrl: 'https://a.example/' },
      { id: 'agt_b', dashboardUrl: 'https://A.example:443' },
      { id: 'agt_1', dashboardUrl: AGENT_URL }
    ],
    savedUrls: ['https://a.example']
  })

  await expect(cloud.auth.signIn('https://a.example')).rejects.toThrow(/could not find this agent/i)
  await expect(cloud.coordinator.ensure('https://a.example')).resolves.toBeNull()
  expect(cloud.exchanged).toEqual([])
  expect(cloud.registry.agentIdFor('https://a.example')).toBeNull()
  // The unambiguous row is unaffected.
  await cloud.auth.signIn(AGENT_URL)
  expect(cloud.exchanged).toEqual(['agt_1'])
  expect(cloud.logs.join('\n')).not.toMatch(/agt_a|agt_b|token|bearer/i)
})

test('P1(e): a binding confirmed under 5 minutes ago is used without another portal discovery', async () => {
  const cloud = makeCloud({ rows: [{ id: 'agt_1', dashboardUrl: AGENT_URL }], savedUrls: [AGENT_URL] })

  await cloud.auth.signIn(AGENT_URL)
  expect(cloud.portal.discoveries).toBe(1)

  cloud.clock.ms += FIVE_MIN_MS - 60_000
  cloud.expireStored(AGENT_URL)
  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-2')

  cloud.store.clear()
  await expect(cloud.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_1-3')
  await cloud.auth.signIn(AGENT_URL, 'agt_1')
  expect(cloud.portal.discoveries).toBe(1)
  expect(cloud.exchanged).toEqual(['agt_1', 'agt_1', 'agt_1', 'agt_1'])
})

test('P1(f): older registry formats migrate as unconfirmed and force one discovery before any exchange', async () => {
  for (const legacy of [
    JSON.stringify({ [AGENT_URL]: 'agt_old' }),
    JSON.stringify({ orgId: null, agents: { [AGENT_URL]: 'agt_old' } })
  ]) {
    const bootstrap = makeCloud({
      disk: memoryIo(legacy),
      rows: [{ id: 'agt_new', dashboardUrl: AGENT_URL }],
      savedUrls: [AGENT_URL]
    })

    // Still a routing hint...
    expect(bootstrap.registry.agentIdFor(AGENT_URL)).toBe('agt_old')
    // ...but never an audience.
    await expect(bootstrap.coordinator.ensure(AGENT_URL)).resolves.toBe('REAL-AGENT-TOKEN-agt_new-1')
    expect(bootstrap.portal.discoveries).toBe(1)
    expect(bootstrap.exchanged).toEqual(['agt_new'])

    const hinted = makeCloud({ disk: memoryIo(legacy), rows: [{ id: 'agt_new', dashboardUrl: AGENT_URL }] })

    await hinted.auth.signIn(AGENT_URL, 'agt_old')
    expect(hinted.portal.discoveries).toBe(1)
    expect(hinted.exchanged).toEqual(['agt_new'])
  }
})

/**
 * Gateway-saved Hermes Cloud rows through the production coordinator wiring: the bearer
 * comes from the local gateway's token route only for a machine that account's listing
 * names at the row's URL, is re-minted before expiry and once on a 401; the roster never
 * enumerates a sleeping or stopped machine; without a local gateway the desktop sign-in
 * path mints and the roster connects on demand.
 */

import { afterEach, expect, test, vi } from 'vitest'

import { httpStatusError } from './api-transport'
import {
  isCloudAgentAccessLost,
  isCloudLoginRequired,
  isCloudRateLimited,
  isCloudSignInRequired
} from './cloud-auth-errors'
import {
  type CloudRowIds,
  type CloudTokenRoute,
  createCloudTokenRouter,
  createGatewayCloudMachines,
  type LocalGatewayRequest,
  ROUTE_MISSING_RETRY_MS
} from './cloud-gateway-machines'
import { normalizeRemoteBaseUrl } from './connection-config'
import { createNativeAccessTokenCoordinator } from './native-access-token'
import { type NativeTokenSet, tokenNeedsRefresh } from './native-oauth'
import { createNativeTokenCoordinatorDeps } from './native-token-coordinator-deps'

const URL_A = 'https://m1.cloud.example.test'
const ROW_A: CloudRowIds = { accountId: 'u1:org1', machineId: 'm1', connectionId: 'night-owl' }

afterEach(() => vi.useRealTimers())

interface Machine {
  id: string
  dashboardUrl: null | string
  status: string
  isSleeping: boolean | null
  missing?: boolean
}

const machine = (overrides: Partial<Machine> = {}): Machine => ({
  id: 'm1',
  dashboardUrl: URL_A,
  status: 'RUNNING',
  isSleeping: false,
  ...overrides
})

function harness(
  options: {
    machines?: Machine[]
    rows?: Record<string, CloudRowIds>
    gateway?: boolean
    passCache?: boolean
    tokenError?: () => Error | null
    listingError?: () => Error | null
    /** The local gateway can be started for a Cloud row's own dial (a remote-primary desktop). */
    startable?: boolean
    listingMeta?: { state?: string; error?: string | null }
    /** Holds the listing response open (a cold-start listing still in flight). */
    listingGate?: () => Promise<void>
    /** The runtime's re-enumeration hook for a deferred row a listing later confirmed awake. */
    onDeferredRosterReady?: () => void
  } = {}
) {
  const clock = { ms: 1_000_000 }
  const calls: Array<{ path: string; request: LocalGatewayRequest }> = []
  const listing = {
    machines: options.machines ?? [machine()],
    state: options.listingMeta?.state ?? 'ready',
    error: options.listingMeta?.error ?? null
  }
  const rows = new Map(Object.entries(options.rows ?? { [URL_A]: ROW_A }))
  const portalExchanges: string[] = []
  let gatewayUp = options.gateway ?? true
  const background = { value: false }
  /** Which local gateway runs (a restart or an update makes it another one). */
  const gatewayInstance = { value: 'gateway-1' }
  let minted = 0

  const call = async (path: string, request: LocalGatewayRequest) => {
    calls.push({ path, request })

    if (path === '/api/cloud/machines') {
      await options.listingGate?.()

      const listErr = options.listingError?.()

      if (listErr) {
        throw listErr
      }

      return {
        accounts: [
          {
            account: { id: ROW_A.accountId },
            machines: listing.machines,
            state: listing.state,
            error: listing.error,
            listedAt: clock.ms
          }
        ]
      }
    }

    const tokenErr = options.tokenError?.()

    if (tokenErr) {
      throw tokenErr
    }

    // The real gateway answers from its pass cache: the held pass, unless the request names it rejected.
    const rejected = (request.body as { rejectedToken?: string } | undefined)?.rejectedToken
    const cached = options.passCache && minted > 0 && rejected !== `PASS-${minted}`

    minted += cached ? 0 : 1

    return { access_token: `PASS-${minted}`, expires_in: 600 }
  }

  const machines = createGatewayCloudMachines({
    localGateway: () => (gatewayUp ? call : null),
    localGatewayInstance: async () => gatewayInstance.value,
    ...(options.startable && { startLocalGateway: () => ((gatewayUp = true), call) }),
    rowIdsFor: url => rows.get(normalizeRemoteBaseUrl(url)) ?? null,
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    nowMs: () => clock.ms,
    background: () => background.value,
    ...(options.onDeferredRosterReady ? { onDeferredRosterReady: options.onDeferredRosterReady } : {})
  })

  const portal: CloudTokenRoute = {
    isCloudAgentUrl: () => false,
    confirmedCloudAgentId: async () => 'portal-agent',
    isCloudBindingCurrent: () => true,
    exchangeForAgent: async agentId => {
      portalExchanges.push(agentId)

      return { accessToken: 'DESKTOP-PASS', refreshToken: '', expiresAt: 0, provider: 'p', userId: agentId }
    },
    hasLivePortalSession: () => true
  }

  const store = new Map<string, NativeTokenSet>()

  const coordinator = createNativeAccessTokenCoordinator(
    createNativeTokenCoordinatorDeps({
      loadTokens: url => store.get(url) ?? null,
      storeTokens: (url, tokens) => void store.set(url, tokens),
      clearTokens: url => void store.delete(url),
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      nowSeconds: () => Math.floor(clock.ms / 1_000),
      tokenNeedsRefresh,
      refreshGatewayTokens: async () => {
        throw new Error('a cloud row never uses /auth/native/refresh')
      },
      ...createCloudTokenRouter(machines, portal),
      isSavedCloudConnection: () => true
    })
  )

  const tokenCalls = () => calls.filter(entry => entry.path.includes('/token'))
  const listings = () => calls.filter(entry => entry.path === '/api/cloud/machines').length

  return {
    clock,
    listing,
    machines,
    coordinator,
    store,
    tokenCalls,
    listings,
    portalExchanges,
    background,
    gatewayInstance,
    rows,
    setGateway: (up: boolean) => void (gatewayUp = up)
  }
}

test('a gateway-saved row dials with the pass from its account token route', async () => {
  const h = harness()

  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')
  expect(h.tokenCalls()).toEqual([
    { path: '/api/cloud/agents/m1/token?account=u1%3Aorg1', request: { method: 'POST', body: {}, timeoutMs: 20_000 } }
  ])
  expect(h.portalExchanges).toEqual([])
  expect(h.store.get(URL_A)?.machinePassSource).toEqual({ accountId: ROW_A.accountId, machineId: 'm1' })

  // Cached while valid; re-minted before expiry.
  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')
  h.clock.ms += 560_000
  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-2')
})

test.each(['detach', 'switch'])('a gateway mint finishing after %s is not saved', async change => {
  const h = harness({
    tokenError: () => {
      if (change === 'detach') {
        h.rows.delete(URL_A)
      } else {
        h.rows.set(URL_A, { ...ROW_A, accountId: 'another' })
      }

      return null
    }
  })

  await expect(h.coordinator.ensure(URL_A)).rejects.toThrow(/Authentication changed/)
  expect(h.store.has(URL_A)).toBe(false)
})

test('a 401 re-mints once', async () => {
  const h = harness()
  await h.coordinator.ensure(URL_A)

  await expect(h.coordinator.ensure(URL_A, { forceRefresh: true, rejectedAccessToken: 'PASS-1' })).resolves.toBe(
    'PASS-2'
  )
  // A second report of the already-replaced bearer does not mint again.
  await expect(h.coordinator.ensure(URL_A, { forceRefresh: true, rejectedAccessToken: 'PASS-1' })).resolves.toBe(
    'PASS-2'
  )
  expect(h.tokenCalls()).toHaveLength(2)
})

test("a 401 names the rejected pass, so the gateway's pass cache re-mints instead of handing it back", async () => {
  const h = harness({ passCache: true })
  await h.coordinator.ensure(URL_A)

  await expect(h.coordinator.ensure(URL_A, { forceRefresh: true, rejectedAccessToken: 'PASS-1' })).resolves.toBe(
    'PASS-2'
  )
  expect(h.tokenCalls().map(call => call.request.body)).toEqual([{}, { rejectedToken: 'PASS-1' }])
})

test.each([
  ['missing from the listing', [machine({ id: 'other' })]],
  ['listed at another URL', [machine({ dashboardUrl: 'https://evil.example.test' })]],
  ['not yet provisioned', [machine({ dashboardUrl: null })]]
])('a row whose machine is %s gets no token', async (_label, machines) => {
  const h = harness({ machines })

  await expect(h.coordinator.ensure(URL_A).catch(() => null)).resolves.toBeNull()
  expect(h.tokenCalls()).toEqual([])
  expect(h.portalExchanges).toEqual([])
})

test('a machine under another account in the registry is not minted', async () => {
  const h = harness({ rows: { [URL_A]: { accountId: 'u2:org9', machineId: 'm1' } } })

  await expect(h.coordinator.ensure(URL_A).catch(() => null)).resolves.toBeNull()
  expect(h.tokenCalls()).toEqual([])
})

test('the roster skips sleeping or stopped machines and lists at most once a minute', async () => {
  const h = harness()
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)

  h.listing.machines = [machine({ isSleeping: true })]
  // Still the cached (awake) listing inside 60 s.
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  expect(h.listings()).toBe(1)

  h.clock.ms += 60_000
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)
  expect(h.listings()).toBe(2)

  h.listing.machines = [machine({ status: 'STOPPED', isSleeping: null })]
  h.clock.ms += 60_000
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)

  // A hand-saved cloud row (no machine ids) enumerates as before.
  await expect(h.machines.shouldDeferRoster({})).resolves.toBe(false)
})

test('without a local gateway the desktop sign-in mints and the roster connects on demand', async () => {
  const h = harness({ gateway: false })

  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('DESKTOP-PASS')
  expect(h.portalExchanges).toEqual(['portal-agent'])
  expect(h.tokenCalls()).toEqual([])
  await expect(h.machines.shouldDeferRoster({ cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' })).resolves.toBe(
    true
  )
  expect(h.listings()).toBe(0)
})

// Cold start (#173562): the first roster pull races the Cloud listing, gives up after its per-source
// wait and defers the row, so the sidebar shows only the default agent. The listing then settles and
// names the machine awake — the runtime must say so, or nothing refetches until a window focus.
test('a deferral on a slow cold-start listing notifies once that listing confirms the machine awake', async () => {
  vi.useFakeTimers()

  const gate = Promise.withResolvers<void>()
  let ready = 0
  const h = harness({ listingGate: () => gate.promise, onDeferredRosterReady: () => void ready++ })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  const deferred = h.machines.shouldDeferRoster(row)
  await vi.advanceTimersByTimeAsync(1_500)
  await expect(deferred).resolves.toBe(true)
  expect(ready).toBe(0)

  gate.resolve()
  await vi.advanceTimersByTimeAsync(1)

  expect(ready).toBe(1)
  // The listing is now current, so the re-enumeration asks it for no second listing.
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  expect(h.listings()).toBe(1)
  expect(ready).toBe(1)
})

test('a deferred listing that leaves the machine asleep, absent or unconfirmed never notifies', async () => {
  const variants = [
    { label: 'still sleeping', machines: [machine({ isSleeping: true })], listingMeta: undefined },
    { label: 'absent from the settled listing', machines: [machine({ id: 'other' })], listingMeta: undefined },
    { label: 'unconfirmed by an errored account', machines: [machine()], listingMeta: { state: 'error' } }
  ]

  for (const variant of variants) {
    vi.useFakeTimers()

    const gate = Promise.withResolvers<void>()
    let ready = 0
    const h = harness({
      machines: variant.machines,
      ...(variant.listingMeta && { listingMeta: variant.listingMeta }),
      listingGate: () => gate.promise,
      onDeferredRosterReady: () => void ready++
    })
    const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

    const deferred = h.machines.shouldDeferRoster(row)
    await vi.advanceTimersByTimeAsync(1_500)
    await expect(deferred, variant.label).resolves.toBe(true)

    gate.resolve()
    await vi.advanceTimersByTimeAsync(1)

    expect(ready, variant.label).toBe(0)
    // The settled listing still defers: a sleeping machine is never enumerated just because the
    // listing that was in flight finally answered.
    await expect(h.machines.shouldDeferRoster(row), variant.label).resolves.toBe(true)

    vi.useRealTimers()
  }
})

test('a listing that answers inside the deferral window needs no notification', async () => {
  let ready = 0
  const h = harness({ onDeferredRosterReady: () => void ready++ })

  await expect(h.machines.shouldDeferRoster({ cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' })).resolves.toBe(
    false
  )
  await Promise.resolve()

  expect(ready).toBe(0)
})

test('a row deferred on a sleeping listing is notified by a later listing that finds it awake', async () => {
  let ready = 0
  const h = harness({
    machines: [machine({ isSleeping: true })],
    onDeferredRosterReady: () => void ready++
  })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)
  expect(ready).toBe(0)

  // The user started the machine in the Portal; the next (already-cached-cadence) listing sees it.
  h.listing.machines = [machine()]
  h.clock.ms += 60_000

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  expect(ready).toBe(1)
  expect(h.listings()).toBe(2)
})

test('a synthetic missing row echoed from connections.json does not confirm or mint a pass', async () => {
  const h = harness({
    machines: [machine({ status: 'UNKNOWN', isSleeping: null, missing: true })]
  })

  await expect(h.machines.confirmedMachineId(URL_A)).rejects.toSatisfy(isCloudAgentAccessLost)
  await expect(h.coordinator.ensure(URL_A)).resolves.toBeNull()
  expect(h.tokenCalls()).toEqual([])
  await expect(h.machines.shouldDeferRoster({ cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' })).resolves.toBe(
    true
  )
})

test('a non-HTTPS remote dashboardUrl in the listing does not confirm or mint a pass', async () => {
  const plainUrl = 'http://m1.cloud.example.test'
  const h = harness({
    machines: [machine({ dashboardUrl: plainUrl })],
    rows: { [plainUrl]: ROW_A }
  })

  await expect(h.machines.confirmedMachineId(plainUrl)).rejects.toSatisfy(isCloudAgentAccessLost)
  expect(h.tokenCalls()).toEqual([])
})

test.each([
  ['invalid_target', 404],
  ['invalid_grant', 403],
  ['unknown_account', 404]
])('a local gateway %s (%i) token refusal is lost access and clears the stale bearer', async (code, status) => {
  let failNext = false
  const h = harness({
    tokenError: () =>
      failNext ? httpStatusError(status, JSON.stringify({ detail: { code, message: `refused: ${code}` } })) : null
  })

  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')

  failNext = true
  await expect(h.machines.mint(URL_A, 'm1', 'PASS-1')).rejects.toSatisfy(isCloudAgentAccessLost)
  await expect(h.coordinator.ensure(URL_A, { forceRefresh: true, rejectedAccessToken: 'PASS-1' })).resolves.toBeNull()
  expect(h.store.has(URL_A)).toBe(false)
})

// A login the portal refuses a pass to (made before the Cloud consent, expired, no team) reaches the
// caller as the Webapp relay's own refusal: same code, the row's id, the portal's reason. Swallowed
// into "not signed in", the dial fell back to the machine's cookie and showed a hand-added gateway's
// "uses OAuth, but you are not signed in" instead of the Nous sign-in prompt.
test.each([
  ['portal_signin_required', 409],
  ['exchange_unsupported', 409],
  ['insufficient_scope', 403],
  ['cloud_scope_required', 502],
  ['org_selection_required', 502]
])(
  'a local gateway %s (%i) token refusal surfaces as cloud_signin_required and clears the bearer',
  async (code, status) => {
    let failNext = false
    const h = harness({
      tokenError: () =>
        failNext ? httpStatusError(status, JSON.stringify({ detail: { code, message: `refused: ${code}` } })) : null
    })

    await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')

    failNext = true
    const error = await h.coordinator
      .ensure(URL_A, { forceRefresh: true, rejectedAccessToken: 'PASS-1' })
      .catch((e: unknown) => e)

    expect(isCloudLoginRequired(error)).toBe(true)
    const body = JSON.parse((error as Error).message.slice((error as Error).message.indexOf('{')))
    expect(body).toMatchObject({ error: 'cloud_signin_required', connection_id: 'night-owl', reason: code })
    expect(h.store.has(URL_A)).toBe(false)
    // A first exchange with nothing stored says the same, never "not signed in".
    await expect(h.coordinator.ensure(URL_A)).rejects.toSatisfy(isCloudLoginRequired)
  }
)

test('a local gateway slow_down (429) token refusal stays transient with the gateway backoff', async () => {
  const h = harness({
    tokenError: () =>
      httpStatusError(
        429,
        JSON.stringify({ detail: { code: 'slow_down', message: 'slow down', retryAfterSeconds: 7 } })
      )
  })

  const error = await h.machines.mint(URL_A, 'm1').catch((e: unknown) => e)

  expect(isCloudRateLimited(error)).toBe(true)
  expect(isCloudLoginRequired(error) || isCloudAgentAccessLost(error)).toBe(false)
  expect((error as { retryAfterSeconds?: number }).retryAfterSeconds).toBe(7)
})

test('the roster defers when the gateway listing is errored or stale after a failed re-list, while user confirmation still works', async () => {
  let failListing = false
  const h = harness({
    listingError: () => (failListing ? new Error('local gateway busy') : null)
  })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)

  // Gateway reports a failed portal re-list while keeping the previous awake machines.
  h.listing.state = 'error'
  h.listing.error = 'Nous Portal answered 502.'
  h.clock.ms += 60_000
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)
  await expect(h.machines.confirmedMachineId(URL_A)).resolves.toBe('m1')

  // Local gateway recovers, then later fails /api/cloud/machines once the cached listing ages out.
  h.listing.state = 'ready'
  h.listing.error = null
  h.clock.ms += 60_000
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)

  failListing = true
  h.clock.ms += 60_000
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)
  await expect(h.machines.confirmedMachineId(URL_A)).resolves.toBe('m1')
})

// Background polling (the roster) used to re-ask the refused pass every ~5 s: 83 portal exchanges in
// four minutes. A refused login is parked like the Webapp's dial: only a request the user made asks
// again, and a good mint lifts the park.
test('a refused login is not re-asked by background polls until a request the user made asks', async () => {
  let refuse = true
  const h = harness({
    tokenError: () =>
      refuse
        ? httpStatusError(403, JSON.stringify({ detail: { code: 'insufficient_scope', message: 'no scope' } }))
        : null
  })

  await expect(h.coordinator.ensure(URL_A)).rejects.toSatisfy(isCloudLoginRequired)
  expect(h.tokenCalls()).toHaveLength(1)

  h.background.value = true
  for (let poll = 0; poll < 5; poll++) {
    await expect(h.coordinator.ensure(URL_A)).rejects.toSatisfy(isCloudLoginRequired)
  }
  expect(h.tokenCalls()).toHaveLength(1)

  refuse = false
  h.background.value = false
  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')
  expect(h.tokenCalls()).toHaveLength(2)
})

// The park belongs to the binding that was refused: the same machine id now bound to another saved
// row (a reassigned binding) is a new ask, even from a background poll.
test('a refused login parks only its own binding, not a reassigned machine', async () => {
  const h = harness({
    tokenError: () => httpStatusError(403, JSON.stringify({ detail: { code: 'insufficient_scope', message: 'no' } }))
  })

  await expect(h.coordinator.ensure(URL_A)).rejects.toSatisfy(isCloudLoginRequired)
  expect(h.tokenCalls()).toHaveLength(1)

  h.background.value = true
  h.rows.set(normalizeRemoteBaseUrl(URL_A), { ...ROW_A, connectionId: 'night-owl-moved' })
  await expect(h.coordinator.ensure(URL_A)).rejects.toSatisfy(isCloudLoginRequired)
  expect(h.tokenCalls()).toHaveLength(2)
})

// A Cloud machine set as the PRIMARY at app start: the local gateway is not running yet (nothing in
// the pool), and the machine link alone makes the row Cloud. Its pass still goes the local
// gateway's route (started for this dial), so a refused login is the one typed refusal, never the
// desktop sign-in fallback that surfaced as "uses OAuth, but you are not signed in".
test('a Cloud primary with no running local gateway mints through the gateway it starts', async () => {
  const h = harness({
    gateway: false,
    startable: true,
    tokenError: () => httpStatusError(403, JSON.stringify({ detail: { code: 'insufficient_scope', message: 'no' } }))
  })

  const error = await h.coordinator.ensure(URL_A).catch((e: unknown) => e)

  expect(isCloudSignInRequired(error)).toBe(true)
  expect(h.tokenCalls()).toHaveLength(1)
  expect(h.portalExchanges).toEqual([])
  // A listing alone (the roster) never starts it.
  const idle = harness({ gateway: false, startable: true })
  await expect(
    idle.machines.shouldDeferRoster({ cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' })
  ).resolves.toBe(true)
  expect(idle.listings()).toBe(0)
})

/** Five minutes of the Bot Mode roster poll (every 5 s) and a reconnect redial (every 10 s). */
async function pollFiveMinutes(h: ReturnType<typeof harness>, row: { cloudAccountId: string; cloudMachineId: string }) {
  for (let second = 0; second < 300; second += 5) {
    h.clock.ms += 5_000
    await h.machines.shouldDeferRoster(row)

    if (second % 10 === 0) {
      await h.machines.confirmedMachineId(URL_A).catch(() => null)
    }
  }
}

test('a local gateway without the listing route is asked once, and again only once another gateway runs', async () => {
  let routeMissing = true
  const h = harness({ listingError: () => (routeMissing ? httpStatusError(404, '{"detail":"Not Found"}') : null) })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await pollFiveMinutes(h, row)

  expect(h.listings()).toBe(1)
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)

  // Updated and restarted: the new gateway has the route.
  routeMissing = false
  h.gatewayInstance.value = 'gateway-2'
  h.clock.ms += 5_000

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  await expect(h.machines.confirmedMachineId(URL_A)).resolves.toBe('m1')
  expect(h.listings()).toBe(2)
})

test('a 404 answered while the gateway was replaced does not block the replacement', async () => {
  const replaced = { onListing: () => {} }
  let routeMissing = true
  const h = harness({
    listingError: () => {
      replaced.onListing()
      return routeMissing ? httpStatusError(404, '{"detail":"Not Found"}') : null
    }
  })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  // The old gateway's 404 is still in flight when an updated one replaces it.
  replaced.onListing = () => {
    h.gatewayInstance.value = 'gateway-2'
    replaced.onListing = () => {}
  }
  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(true)

  routeMissing = false
  h.clock.ms += 61_000

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  expect(h.listings()).toBe(2)
})

test('two overlapping checks after a restart both list the new gateway', async () => {
  let routeMissing = true
  const h = harness({ listingError: () => (routeMissing ? httpStatusError(404, '{"detail":"Not Found"}') : null) })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await pollFiveMinutes(h, row)

  routeMissing = false
  h.gatewayInstance.value = 'gateway-2'
  h.clock.ms += 61_000

  await expect(Promise.all([h.machines.shouldDeferRoster(row), h.machines.shouldDeferRoster(row)])).resolves.toEqual([
    false,
    false
  ])
})

test('a 404 is asked again after ten minutes when the gateway restarted unseen', async () => {
  let routeMissing = true
  const h = harness({ listingError: () => (routeMissing ? httpStatusError(404, '{"detail":"Not Found"}') : null) })
  const row = { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' }

  await pollFiveMinutes(h, row)
  expect(h.listings()).toBe(1)

  // Updated and restarted outside Desktop: the cached descriptor still names the old instance.
  routeMissing = false
  h.clock.ms += ROUTE_MISSING_RETRY_MS

  await expect(h.machines.shouldDeferRoster(row)).resolves.toBe(false)
  expect(h.listings()).toBe(2)
})

test.each([
  ['a 503', () => httpStatusError(503, 'busy')],
  ['a timeout', () => new Error('timeout')]
])('a listing that failed with %s is still retried', async (_label, failure) => {
  const h = harness({ listingError: failure })

  await pollFiveMinutes(h, { cloudAccountId: ROW_A.accountId, cloudMachineId: 'm1' })

  expect(h.listings()).toBeGreaterThan(5)
})

/**
 * Gateway-saved Hermes Cloud rows through the production coordinator wiring: the bearer
 * comes from the local gateway's token route only for a machine that account's listing
 * names at the row's URL, is re-minted before expiry and once on a 401; the roster never
 * enumerates a sleeping or stopped machine; without a local gateway the desktop sign-in
 * path mints and the roster connects on demand.
 */

import { expect, test } from 'vitest'

import {
  type CloudRowIds,
  type CloudTokenRoute,
  createCloudTokenRouter,
  createGatewayCloudMachines,
  type LocalGatewayRequest
} from './cloud-gateway-machines'
import { normalizeRemoteBaseUrl } from './connection-config'
import { createNativeAccessTokenCoordinator } from './native-access-token'
import { type NativeTokenSet, tokenNeedsRefresh } from './native-oauth'
import { createNativeTokenCoordinatorDeps } from './native-token-coordinator-deps'

const URL_A = 'https://m1.cloud.example.test'
const ROW_A: CloudRowIds = { accountId: 'u1:org1', machineId: 'm1' }

interface Machine {
  id: string
  dashboardUrl: null | string
  status: string
  isSleeping: boolean | null
}

const machine = (overrides: Partial<Machine> = {}): Machine => ({
  id: 'm1',
  dashboardUrl: URL_A,
  status: 'RUNNING',
  isSleeping: false,
  ...overrides
})

function harness(
  options: { machines?: Machine[]; rows?: Record<string, CloudRowIds>; gateway?: boolean; passCache?: boolean } = {}
) {
  const clock = { ms: 1_000_000 }
  const calls: Array<{ path: string; request: LocalGatewayRequest }> = []
  const listing = { machines: options.machines ?? [machine()] }
  const rows = new Map(Object.entries(options.rows ?? { [URL_A]: ROW_A }))
  const portalExchanges: string[] = []
  let gatewayUp = options.gateway ?? true
  let minted = 0

  const call = async (path: string, request: LocalGatewayRequest) => {
    calls.push({ path, request })

    if (path === '/api/cloud/machines') {
      return {
        accounts: [{ account: { id: ROW_A.accountId }, machines: listing.machines, state: 'ready', listedAt: clock.ms }]
      }
    }

    // The real gateway answers from its pass cache: the held pass, unless the request names it rejected.
    const rejected = (request.body as { rejectedToken?: string } | undefined)?.rejectedToken
    const cached = options.passCache && minted > 0 && rejected !== `PASS-${minted}`

    minted += cached ? 0 : 1

    return { access_token: `PASS-${minted}`, expires_in: 600 }
  }

  const machines = createGatewayCloudMachines({
    localGateway: () => (gatewayUp ? call : null),
    rowIdsFor: url => rows.get(normalizeRemoteBaseUrl(url)) ?? null,
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    nowMs: () => clock.ms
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
    tokenCalls,
    listings,
    portalExchanges,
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

  // Cached while valid; re-minted before expiry.
  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-1')
  h.clock.ms += 560_000
  await expect(h.coordinator.ensure(URL_A)).resolves.toBe('PASS-2')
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

/**
 * The ws-ticket mint exactly as main.ts wires it (mintGatewayWsTicketWithRetries
 * over the production native-token coordinator), read through the same
 * gatewayTicketFailure wrapper that decides whether the app latches the
 * sign-in overlay.
 */

import { expect, test, vi } from 'vitest'

import { httpStatusError } from './api-transport'
import { cloudExchangeRateLimitedError, isCloudRateLimited } from './cloud-auth-errors'
import {
  gatewayTicketFailure,
  gatewayWsUrlIpcResult,
  normalizeRemoteBaseUrl,
  resolveTestWsUrl
} from './connection-config'
import { createNativeAccessTokenCoordinator, NativeAuthChangedError } from './native-access-token'
import { type NativeTokenSet, tokenNeedsRefresh } from './native-oauth'
import { createNativeTokenCoordinatorDeps } from './native-token-coordinator-deps'
import { asUserWake, mintGatewayWsTicketWithRetries } from './oauth-rest-request'
import { resolveRemoteOauthTicket } from './remote-oauth-ticket'
import { createBootstrapCoordinator } from './ssh-bootstrap-coordinator'

const AGENT_URL = 'https://agent-1.cloud.example.test'
const NOW = 1_000

test('healthy windows sharing a slow refresh each get a fresh ticket within the 20s IPC budget', async () => {
  vi.useFakeTimers()
  vi.setSystemTime(0)
  try {
    const baseUrl = 'https://healthy-multidial.example.test'
    const stale = { accessToken: 'stale', refreshToken: 'refresh', expiresAt: 0, provider: 'test', userId: 'user' }
    let tokens: NativeTokenSet | null = stale
    const refresh = vi.fn(async () => {
      await new Promise(resolve => setTimeout(resolve, 7_200))
      return { ...stale, accessToken: 'fresh', expiresAt: 3_600 }
    })
    const coordinator = createNativeAccessTokenCoordinator({
      loadTokens: () => tokens,
      clearTokens: () => {
        tokens = null
      },
      storeTokens: (_, next) => {
        tokens = next
      },
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      tokenNeedsRefresh,
      isRefreshAuthRejection: () => false,
      refreshTokens: refresh
    })
    const starts: number[] = []
    const fetchJson = vi.fn(async (_url, _token, options) => {
      expect(options.bearer).toBe('fresh')
      expect(options.timeoutMs).toBe(8_000)
      starts.push(Date.now())
      await new Promise(resolve => setTimeout(resolve, 7_500))
      return { ticket: `ticket-${options.headers['x-window']}` }
    })
    const mint = (window: string) =>
      mintGatewayWsTicketWithRetries(
        baseUrl,
        {
          ensureNativeAccessToken: coordinator.ensure,
          fetchJson,
          fetchJsonViaOauthSession: vi.fn()
        },
        { 'x-window': window }
      ).then(ticket => ({ ticket, at: Date.now() }))
    const results = Promise.all([mint('one'), mint('two')])
    await vi.runAllTimersAsync()
    expect(await results).toEqual([
      { ticket: 'ticket-one', at: 14_700 },
      { ticket: 'ticket-two', at: 14_700 }
    ])
    expect(starts).toEqual([7_200, 7_200])
    expect(refresh).toHaveBeenCalledTimes(1)
    expect(fetchJson).toHaveBeenCalledTimes(2)
  } finally {
    vi.useRealTimers()
  }
})

test('a one-shot ticket mint retries temporary DNS failure without an online event', async () => {
  vi.useFakeTimers()
  vi.setSystemTime(0)
  try {
    const dns = Object.assign(new Error('getaddrinfo EAI_AGAIN transient.example.test'), { code: 'EAI_AGAIN' })
    const attempts: number[] = []
    const result = Promise.allSettled([
      mintGatewayWsTicketWithRetries('https://transient.example.test', {
        ensureNativeAccessToken: async () => null,
        fetchJson: vi.fn(),
        fetchJsonViaOauthSession: async () => {
          attempts.push(Date.now())
          if (Date.now() < 100) {
            throw dns
          }
          return { ticket: 'recovered' }
        }
      })
    ])
    await vi.runAllTimersAsync()
    expect(await result).toEqual([{ status: 'fulfilled', value: 'recovered' }])
    expect(attempts).toEqual([0, 250])
  } finally {
    vi.useRealTimers()
  }
})

test.each([
  { code: 'ENOTFOUND', initial: [0, 0, 0], next: 1_000 },
  { code: 'EAI_AGAIN', initial: [0, 0, 0, 250], next: 1_250 }
])('startup and socket callers share subsequent probes during $code', async ({ code, initial, next }) => {
  vi.useFakeTimers()
  vi.setSystemTime(0)
  try {
    const baseUrl = `https://multidial-${code.toLowerCase()}.example.test`
    const dns = Object.assign(new Error(`getaddrinfo ${code}`), { code })
    const attempts: number[] = []
    const mintHttp = async () => {
      attempts.push(Date.now())
      throw dns
    }
    const mint = () =>
      mintGatewayWsTicketWithRetries(baseUrl, {
        ensureNativeAccessToken: async () => null,
        fetchJson: mintHttp,
        fetchJsonViaOauthSession: mintHttp
      })
    // Native startup verifies the descriptor, while two windows refresh their own
    // socket tickets. They share the main process but not a renderer retry lock.
    const results = Promise.allSettled([
      resolveRemoteOauthTicket(baseUrl, {}, { hasNativeSession: () => false, mintGatewayWsTicket: mint }),
      mint(),
      mint()
    ])
    await vi.runAllTimersAsync()
    expect(await results).toMatchObject([
      { status: 'rejected', reason: { cause: dns } },
      { status: 'rejected', reason: dns },
      { status: 'rejected', reason: dns }
    ])
    // Unknown routes allow one initial attempt per caller; after the first
    // DNS failure the whole route shares each retry, not one ladder per window.
    expect(attempts).toEqual(initial)
    const retry = Promise.allSettled([mint(), mint(), mint()])
    await vi.advanceTimersByTimeAsync(999)
    expect(attempts).toEqual(initial)
    await vi.advanceTimersByTimeAsync(1)
    expect(await retry).toEqual(Array.from({ length: 3 }, () => ({ status: 'rejected', reason: dns })))
    expect(attempts).toEqual([...initial, next])
  } finally {
    vi.useRealTimers()
  }
})

test('backs off repeat DNS failures up to a cap and recovers with fresh tickets on network return', async () => {
  vi.useFakeTimers()
  vi.setSystemTime(0)
  try {
    const baseUrl = 'https://recovering.example.test'
    const dns = Object.assign(new Error('getaddrinfo ENOTFOUND recovering.example.test'), { code: 'ENOTFOUND' })
    const attempts: number[] = []
    let online = false
    let tickets = 0
    const mintHttp = async () => {
      attempts.push(Date.now())
      if (!online) {
        throw dns
      }
      return { ticket: `ticket-${++tickets}` }
    }
    const mint = () =>
      mintGatewayWsTicketWithRetries(baseUrl, {
        ensureNativeAccessToken: async () => null,
        fetchJson: mintHttp,
        fetchJsonViaOauthSession: mintHttp
      })
    for (const delay of [0, 1_000, 2_000, 4_000, 8_000, 8_000]) {
      const failed = mint().catch(error => error)
      await vi.advanceTimersByTimeAsync(delay)
      expect(await failed).toBe(dns)
    }
    expect(attempts).toEqual([0, 1_000, 3_000, 7_000, 15_000, 23_000])

    const recovery = Promise.all([mint(), mint()])
    await vi.advanceTimersByTimeAsync(7_999)
    expect(attempts).toHaveLength(6)
    online = true
    await vi.advanceTimersByTimeAsync(1)
    expect(await recovery).toEqual(['ticket-1', 'ticket-2'])
    expect(attempts.slice(-2)).toEqual([31_000, 31_000])

    // A later DNS outage starts back at the first rung, not the old cap.
    online = false
    await expect(mint()).rejects.toBe(dns)
    const next = mint().catch(error => error)
    await vi.advanceTimersByTimeAsync(1_000)
    expect(await next).toBe(dns)
    expect(attempts.slice(-2)).toEqual([31_000, 32_000])
  } finally {
    vi.useRealTimers()
  }
})

test('a manual reconnect releases only its route from cooldown without duplicating a DNS check', async () => {
  vi.useFakeTimers()
  try {
    const url = 'https://manual.example.test/gateway'
    const otherUrl = 'https://manual.example.test/other-gateway'
    const dns = new Error('net::ERR_NAME_NOT_RESOLVED')
    const mintHttp = vi.fn(async (_url: string) => {
      throw dns
    })
    const mint = (baseUrl: string) =>
      mintGatewayWsTicketWithRetries(baseUrl, {
        ensureNativeAccessToken: async () => null,
        fetchJson: mintHttp,
        fetchJsonViaOauthSession: mintHttp
      })
    await expect(mint(url)).rejects.toBe(dns)
    await expect(mint(otherUrl)).rejects.toBe(dns)
    const ordinary = mint(url).catch(error => error)
    const other = mint(otherUrl).catch(error => error)
    const manual = asUserWake(true, () => mint(url)).catch(error => error)
    await vi.advanceTimersByTimeAsync(0)
    expect(mintHttp.mock.calls.map(args => args[0])).toEqual([
      `${url}/api/auth/ws-ticket`,
      `${otherUrl}/api/auth/ws-ticket`,
      `${url}/api/auth/ws-ticket`
    ])
    expect(await Promise.all([ordinary, manual])).toEqual([dns, dns])
    await vi.advanceTimersByTimeAsync(1_000)
    expect(await other).toBe(dns)
    expect(mintHttp).toHaveBeenLastCalledWith(`${otherUrl}/api/auth/ws-ticket`, expect.any(Object))
  } finally {
    vi.useRealTimers()
  }
})

test('switching URL or attaching to an SSH tunnel does not wait for the offline route', async () => {
  vi.useFakeTimers()
  try {
    const url = 'https://old-gateway.example.test'
    const nextUrl = 'https://new-gateway.example.test'
    const dns = new Error('net::ERR_NAME_NOT_RESOLVED')
    const mintHttp = vi.fn(async (requestUrl: string) => {
      if (requestUrl === `${nextUrl}/api/auth/ws-ticket`) {
        return { ticket: 'new-gateway-ticket' }
      }
      throw dns
    })
    const mint = (baseUrl: string) =>
      mintGatewayWsTicketWithRetries(baseUrl, {
        ensureNativeAccessToken: async () => null,
        fetchJson: mintHttp,
        fetchJsonViaOauthSession: mintHttp
      })
    await expect(mint(url)).rejects.toBe(dns)
    const old = mint(url).catch(error => error)
    const ssh = createBootstrapCoordinator().start('ssh:test', 'test-config', () =>
      resolveTestWsUrl('http://127.0.0.1:12345', 'token', 'synthetic-tunnel-token', { mintTicket: mint })
    )
    expect(await Promise.all([ssh, mint(nextUrl)])).toEqual([
      'ws://127.0.0.1:12345/api/ws?token=synthetic-tunnel-token',
      'new-gateway-ticket'
    ])
    expect(mintHttp).toHaveBeenCalledTimes(2)
    await vi.advanceTimersByTimeAsync(1_000)
    expect(await old).toBe(dns)
    await expect(mint(nextUrl)).resolves.toBe('new-gateway-ticket')
  } finally {
    vi.useRealTimers()
  }
})

test('keeps auth rejection private to its caller and reports DNS as transport failure across IPC', async () => {
  const url = 'https://per-window-auth.example.test'
  const refused = httpStatusError(401, 'unauthenticated')
  const mint = (fetchJsonViaOauthSession: () => Promise<unknown>) =>
    mintGatewayWsTicketWithRetries(url, {
      ensureNativeAccessToken: async () => null,
      fetchJson: vi.fn(),
      fetchJsonViaOauthSession
    })
  const requests = Promise.allSettled([
    mint(async () => {
      throw refused
    }),
    mint(async () => ({ ticket: 'other-window-ticket' }))
  ])
  expect(await requests).toEqual([
    { status: 'rejected', reason: refused },
    { status: 'fulfilled', value: 'other-window-ticket' }
  ])
  expect(
    await gatewayWsUrlIpcResult(() =>
      mint(async () => {
        throw new Error('net::ERR_NAME_NOT_RESOLVED')
      })
    )
  ).toMatchObject({
    hermesIpc: 'ok',
    value: { ok: false, error: expect.stringContaining('the hostname could not be resolved (DNS)') }
  })
})

const agentSet = (overrides: Partial<NativeTokenSet> = {}): NativeTokenSet => ({
  accessToken: 'AGENT-AT-1',
  refreshToken: '',
  expiresAt: 10_000,
  provider: 'hermes-cloud-agent',
  userId: 'agt_1',
  ...overrides
})

interface Scenario {
  stored: NativeTokenSet
  exchange: () => Promise<NativeTokenSet>
  bindingCurrent?: () => boolean
  cookieWorks?: boolean
  mintWithBearer: (bearer: string) => Promise<unknown>
}

async function mintThroughMainWiring(scenario: Scenario) {
  const store = new Map<string, NativeTokenSet>([[AGENT_URL, scenario.stored]])
  const calls = { exchanges: 0, cookieMints: 0, bearerMints: [] as string[], cleared: 0, sleeps: 0 }

  const coordinator = createNativeAccessTokenCoordinator(
    createNativeTokenCoordinatorDeps({
      loadTokens: url => store.get(url) ?? null,
      storeTokens: (url, tokens) => void store.set(url, tokens),
      clearTokens: url => {
        calls.cleared++
        store.delete(url)
      },
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      nowSeconds: () => NOW,
      tokenNeedsRefresh,
      refreshGatewayTokens: async () => {
        throw new Error('a cloud agent never uses /auth/native/refresh')
      },
      isCloudAgentUrl: url => url === AGENT_URL,
      confirmedCloudAgentId: async () => 'agt_1',
      isCloudBindingCurrent: () => scenario.bindingCurrent?.() ?? true,
      exchangeForAgent: async () => {
        calls.exchanges++

        return scenario.exchange()
      },
      hasLivePortalSession: () => true
    })
  )

  let ticket: string | undefined
  let failure: any

  try {
    ticket = await mintGatewayWsTicketWithRetries(
      AGENT_URL,
      {
        ensureNativeAccessToken: coordinator.ensure,
        fetchJson: async (_url, _token, options) => {
          calls.bearerMints.push(options.bearer)

          return scenario.mintWithBearer(options.bearer)
        },
        fetchJsonViaOauthSession: async () => {
          calls.cookieMints++

          if (scenario.cookieWorks) {
            return { ticket: 'COOKIE-TICKET' }
          }

          // Cloud connections never have a cookie session: an empty jar 401s.
          throw httpStatusError(401, 'no_cookie')
        }
      },
      {},
      {
        sleep: async () => {
          calls.sleeps++
        }
      }
    )
  } catch (error) {
    failure = gatewayTicketFailure(error, 'AUTH', 'TRANSPORT')
  }

  return { ticket, failure, calls, stored: store.get(AGENT_URL) }
}

test('a Cloud exchange 429 is a temporary failure, never a sign-in latch', async () => {
  const { ticket, failure, calls, stored } = await mintThroughMainWiring({
    stored: agentSet({ expiresAt: 1 }),
    exchange: async () => {
      throw cloudExchangeRateLimitedError(30)
    },
    mintWithBearer: async () => ({ ticket: 'never' })
  })

  expect(ticket).toBeUndefined()
  expect(failure.isReauthRequired).toBeUndefined()
  expect(failure.needsOauthLogin).toBeUndefined()
  expect(failure.message).toBe('TRANSPORT')
  expect(failure.statusCode).toBe(429)
  expect(isCloudRateLimited(failure.cause)).toBe(true)
  // Not hammered: one exchange, no transient retry loop, and the set is kept.
  expect(calls.exchanges).toBe(1)
  expect(calls.sleeps).toBe(0)
  expect(calls.cleared).toBe(0)
  expect(stored?.accessToken).toBe('AGENT-AT-1')
})

test('a structured 401 on an unexpired bearer forces exactly one re-exchange, then mints', async () => {
  const { ticket, failure, calls, stored } = await mintThroughMainWiring({
    stored: agentSet(),
    exchange: async () => agentSet({ accessToken: 'AGENT-AT-2' }),
    mintWithBearer: async bearer => {
      if (bearer === 'AGENT-AT-1') {
        throw httpStatusError(401, JSON.stringify({ error: 'invalid_token' }))
      }

      return { ticket: `TICKET-FOR-${bearer}` }
    }
  })

  expect(failure).toBeUndefined()
  expect(ticket).toBe('TICKET-FOR-AGENT-AT-2')
  expect(calls.exchanges).toBe(1)
  expect(calls.bearerMints).toEqual(['AGENT-AT-1', 'AGENT-AT-2'])
  expect(calls.cookieMints).toBe(0)
  expect(stored?.accessToken).toBe('AGENT-AT-2')
})

test('a binding change mid-exchange never crosses into the cookie jar or latches sign-in', async () => {
  for (const cookieWorks of [true, false]) {
    const { ticket, failure, calls } = await mintThroughMainWiring({
      stored: agentSet({ expiresAt: 1 }),
      exchange: async () => agentSet({ accessToken: 'AGENT-AT-2' }),
      bindingCurrent: () => false,
      cookieWorks,
      mintWithBearer: async () => ({ ticket: 'never' })
    })

    expect(ticket).toBeUndefined()
    expect(failure.cause).toBeInstanceOf(NativeAuthChangedError)
    expect(failure.isReauthRequired).toBeUndefined()
    expect(failure.needsOauthLogin).toBeUndefined()
    expect(calls.cookieMints).toBe(0)
    expect(calls.sleeps).toBe(0)
  }
})

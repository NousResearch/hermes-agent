// @vitest-environment jsdom
import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { webappSignInRequired } from '@/lib/browser-launch-session'
import { UnservedProfileError } from '@/lib/browser-served-profiles'
import {
  BrowserApiError,
  BrowserNetworkError,
  BrowserReauthRequiredError,
  BrowserTimeoutError
} from '@/lib/browser-transport'
import { RECONNECT_ATTEMPT_TIMEOUT_MS } from '@/lib/with-timeout'

import {
  decideBootRetry,
  isRetryableWebappMintError,
  mintBootGatewayWsUrl,
  WEBAPP_BOOT_RETRY_BASE_DELAY_MS,
  WEBAPP_BOOT_RETRY_CAP_MS,
  WEBAPP_BOOT_RETRY_MAX_ELAPSED_MS
} from './webapp-boot-mint-retry'

afterEach(() => {
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  delete (window as Window & { __HERMES_AUTH_REQUIRED__?: boolean; __HERMES_UI_SURFACE__?: string })
    .__HERMES_AUTH_REQUIRED__
  delete (window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__
  vi.restoreAllMocks()
})

describe('isRetryableWebappMintError', () => {
  it.each([502, 503, 504])('allows BrowserApiError(%i)', status => {
    expect(isRetryableWebappMintError(new BrowserApiError(status, 'upstream'))).toBe(true)
  })

  it('allows BrowserNetworkError and BrowserTimeoutError', () => {
    expect(isRetryableWebappMintError(new BrowserNetworkError('/api/webapp/socket-ticket'))).toBe(true)
    expect(isRetryableWebappMintError(new BrowserTimeoutError('/api/webapp/socket-ticket', 20_000))).toBe(true)
  })

  it('rejects reauth, 4xx/500, unserved profiles, malformed responses, programming TypeErrors, and caller cancellation', () => {
    const aborted = new AbortController()
    aborted.abort()

    expect(
      isRetryableWebappMintError(new BrowserTimeoutError('/api/webapp/socket-ticket', 20_000), aborted.signal)
    ).toBe(false)
    expect(isRetryableWebappMintError(new GatewayReauthRequiredError('expired'))).toBe(false)
    expect(isRetryableWebappMintError(webappSignInRequired())).toBe(false)
    expect(isRetryableWebappMintError(new BrowserReauthRequiredError('expired', 'https://host/login'))).toBe(false)
    expect(isRetryableWebappMintError(new BrowserApiError(401, 'Unauthorized'))).toBe(false)
    expect(isRetryableWebappMintError(new BrowserApiError(403, 'Forbidden'))).toBe(false)
    expect(isRetryableWebappMintError(new BrowserApiError(404, 'Not Found'))).toBe(false)
    expect(isRetryableWebappMintError(new BrowserApiError(429, 'Too Many Requests'))).toBe(false)
    expect(isRetryableWebappMintError(new BrowserApiError(500, 'Internal Server Error'))).toBe(false)
    expect(isRetryableWebappMintError(new UnservedProfileError('solo'))).toBe(false)
    expect(isRetryableWebappMintError(new TypeError('Cannot read properties of undefined'))).toBe(false)
    expect(isRetryableWebappMintError(new SyntaxError('Unexpected token'))).toBe(false)
    expect(isRetryableWebappMintError(new DOMException('aborted', 'AbortError'))).toBe(false)
    expect(isRetryableWebappMintError(new Error('502: plain untyped error'))).toBe(false)
  })
})

describe('decideBootRetry', () => {
  it('uses faster Webapp backoff with full jitter and bounds total elapsed budget', async () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.spyOn(Math, 'random').mockReturnValue(0.5)

    const decision0 = await decideBootRetry({
      attempt: 0,
      bootFailureIsRetryable: async () => false,
      connection: { connectionId: 'local' },
      defaultBaseDelayMs: 2_000,
      error: new BrowserApiError(502, 'Bad Gateway'),
      maxAttempts: 5,
      now: 1_000,
      stage: 'minting',
      startedAt: 1_000
    })

    expect(decision0).toEqual({ delayMs: WEBAPP_BOOT_RETRY_BASE_DELAY_MS * 0.5, retry: true })

    const decision4 = await decideBootRetry({
      attempt: 4,
      bootFailureIsRetryable: async () => false,
      connection: { connectionId: 'local' },
      defaultBaseDelayMs: 2_000,
      error: new BrowserApiError(503, 'Unavailable'),
      maxAttempts: 5,
      now: 2_000,
      stage: 'minting',
      startedAt: 1_000
    })

    expect(decision4).toEqual({ delayMs: WEBAPP_BOOT_RETRY_CAP_MS * 0.5, retry: true })

    const budgetExhausted = await decideBootRetry({
      attempt: 2,
      bootFailureIsRetryable: async () => false,
      connection: { connectionId: 'local' },
      defaultBaseDelayMs: 2_000,
      error: new BrowserTimeoutError('/api/webapp/socket-ticket', 20_000),
      maxAttempts: 5,
      now: 1_000 + WEBAPP_BOOT_RETRY_MAX_ELAPSED_MS,
      stage: 'minting',
      startedAt: 1_000
    })

    expect(budgetExhausted).toEqual({ retry: false })
  })

  it('does not apply Webapp mint retry to native hosts or relayed secondary connections', async () => {
    const nativeDecision = await decideBootRetry({
      attempt: 0,
      bootFailureIsRetryable: async () => false,
      connection: { connectionId: 'local' },
      defaultBaseDelayMs: 2_000,
      error: new BrowserApiError(502, 'Bad Gateway'),
      maxAttempts: 5,
      stage: 'minting',
      startedAt: 0
    })

    expect(nativeDecision).toEqual({ retry: false })

    document.documentElement.dataset.hermesDesktopHost = 'browser'

    const relayedDecision = await decideBootRetry({
      attempt: 0,
      bootFailureIsRetryable: async () => false,
      connection: { connectionId: 'remote-box', registryScoped: true },
      defaultBaseDelayMs: 2_000,
      error: new BrowserApiError(502, 'Bad Gateway'),
      maxAttempts: 5,
      stage: 'minting',
      startedAt: 0
    })

    expect(relayedDecision).toEqual({ retry: false })
  })
})

describe('mintBootGatewayWsUrl', () => {
  it('lets a slow first local mint outlast the reconnect budget', async () => {
    vi.useFakeTimers()

    try {
      const url = 'ws://127.0.0.1:1234/api/ws'

      const desktop = {
        getGatewayWsUrl: () =>
          new Promise<string>(resolve => setTimeout(() => resolve(url), RECONNECT_ATTEMPT_TIMEOUT_MS + 5_000))
      } as unknown as Window['hermesDesktop']

      const minted = mintBootGatewayWsUrl(
        desktop,
        { mode: 'local', profile: 'default', wsUrl: url } as Parameters<typeof mintBootGatewayWsUrl>[1],
        new AbortController().signal
      )

      const outcome = expect(minted).resolves.toBe(url)
      await vi.advanceTimersByTimeAsync(RECONNECT_ATTEMPT_TIMEOUT_MS + 5_000)
      await outcome
    } finally {
      vi.useRealTimers()
    }
  })
})

it('a start on an SSH machine being updated keeps redialing long after the retry budget, any other failure stops', async () => {
  const input = {
    attempt: 99,
    bootFailureIsRetryable: async () => true,
    connection: null,
    stage: 'resolving' as const,
    startedAt: null
  }

  const updating = new Error(
    "Error invoking remote method 'hermes:connection': Error: Hermes on “studio” is being updated. Its chats open again when the update finishes."
  )

  expect(await decideBootRetry({ ...input, error: updating })).toMatchObject({ retry: true })
  expect(await decideBootRetry({ ...input, error: new Error('connect ECONNREFUSED') })).toEqual({ retry: false })
})

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  consumeHostedLaunchMarker,
  HOSTED_FIRST_REPLY_BODY,
  HOSTED_FIRST_REPLY_ENDPOINT,
  HOSTED_LAUNCH_TTL_MS,
  isHostedAgentOrigin,
  noteHostedFirstReply
} from './hosted-first-reply'

const HOSTED = 'https://alpha.agents.nousresearch.com'
const realLocation = window.location
const T0 = 1_800_000_000_000

function at(url: string) {
  const parsed = new URL(url)

  Object.defineProperty(window, 'location', { configurable: true, value: parsed })
  vi.spyOn(window.history, 'replaceState').mockImplementation((_state, _unused, next) => {
    Object.defineProperty(window, 'location', { configurable: true, value: new URL(String(next), parsed.origin) })
  })
}

function privacy({ dnt, gpc }: { dnt?: string; gpc?: boolean } = {}) {
  Object.defineProperty(navigator, 'globalPrivacyControl', { configurable: true, value: gpc })
  Object.defineProperty(navigator, 'doNotTrack', { configurable: true, value: dnt ?? null })
}

const yes = () => true
let fetchMock: ReturnType<typeof vi.fn>

beforeEach(() => {
  sessionStorage.clear()
  privacy()
  fetchMock = vi.fn(async () => new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetchMock)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Object.defineProperty(window, 'location', { configurable: true, value: realLocation })
})

describe('isHostedAgentOrigin', () => {
  it.each([
    ['https://alpha.agents.nousresearch.com', true],
    ['https://a-1.agents.nousresearch.com', true],
    ['https://a.b.agents.nousresearch.com', false],
    ['https://agents.nousresearch.com', false],
    ['http://alpha.agents.nousresearch.com', false],
    ['https://alpha.agents.nousresearch.com:8443', false],
    ['https://alpha.agents.nousresearch.com.evil.test', false],
    ['https://portal.nousresearch.com', false],
    ['http://127.0.0.1:9119', false]
  ])('%s -> %s', (url, expected) => {
    expect(isHostedAgentOrigin(new URL(url))).toBe(expected)
  })
})

describe('consumeHostedLaunchMarker', () => {
  it('strips the marker from the query, keeping other params and the HashRouter route', () => {
    at(`${HOSTED}/app/?a=1&hermes_launch=1&b=2#/chat/s1?x=y`)

    expect(consumeHostedLaunchMarker(T0)).toBe(true)
    expect(window.location.href).toBe(`${HOSTED}/app/?a=1&b=2#/chat/s1?x=y`)
    expect(Object.values(sessionStorage).join()).toBe(String(T0 + HOSTED_LAUNCH_TTL_MS))
  })

  it('strips a marker inside the hash route query', () => {
    at(`${HOSTED}/#/chat?hermes_launch=1`)

    expect(consumeHostedLaunchMarker(T0)).toBe(true)
    expect(window.location.href).toBe(`${HOSTED}/#/chat`)
  })

  it('strips but does not arm a non-true marker', () => {
    at(`${HOSTED}/?hermes_launch=0`)

    expect(consumeHostedLaunchMarker(T0)).toBe(false)
    expect(window.location.href).toBe(`${HOSTED}/`)
    expect(sessionStorage.length).toBe(0)
  })

  it('leaves self-hosted and unrelated hosts untouched', () => {
    for (const url of ['http://127.0.0.1:9119/?hermes_launch=1', 'https://hermes.example.com/?hermes_launch=1']) {
      at(url)
      expect(consumeHostedLaunchMarker(T0)).toBe(false)
      expect(window.location.href).toBe(url)
      expect(window.history.replaceState).not.toHaveBeenCalled()
    }

    expect(sessionStorage.length).toBe(0)
  })

  it('never arms native Desktop', () => {
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {}
    at(`${HOSTED}/?hermes_launch=1`)

    expect(consumeHostedLaunchMarker(T0)).toBe(false)
  })
})

describe('noteHostedFirstReply', () => {
  function armed() {
    at(`${HOSTED}/?hermes_launch=1`)
    consumeHostedLaunchMarker(T0)
  }

  it('sends one credentialed no-referrer text/plain CORS POST with the fixed body', () => {
    armed()

    expect(noteHostedFirstReply({ consented: yes, now: T0 + 1000 })).toBe(true)
    expect(noteHostedFirstReply({ consented: yes, now: T0 + 2000 })).toBe(false)
    expect(fetchMock).toHaveBeenCalledTimes(1)

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]

    expect(url).toBe(HOSTED_FIRST_REPLY_ENDPOINT)
    expect(init).toMatchObject({
      body: HOSTED_FIRST_REPLY_BODY,
      credentials: 'include',
      headers: { 'Content-Type': 'text/plain' },
      method: 'POST',
      mode: 'cors',
      redirect: 'error',
      referrerPolicy: 'no-referrer'
    })
    expect(HOSTED_FIRST_REPLY_BODY).toBe('first_reply')
  })

  it('sends nothing without a launch marker', () => {
    at(`${HOSTED}/`)
    consumeHostedLaunchMarker(T0)

    expect(noteHostedFirstReply({ consented: yes, now: T0 })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('sends nothing without consent, and does not send later retrospectively', () => {
    armed()

    expect(noteHostedFirstReply({ consented: () => false, now: T0 + 1 })).toBe(false)
    expect(noteHostedFirstReply({ consented: yes, now: T0 + 2 })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each([{ gpc: true }, { dnt: '1' }])('honours %o', signal => {
    armed()
    privacy(signal)

    expect(noteHostedFirstReply({ consented: yes, now: T0 + 1 })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('expires after 24 hours', () => {
    armed()

    expect(noteHostedFirstReply({ consented: yes, now: T0 + HOSTED_LAUNCH_TTL_MS })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('rejects an armed record that outlives the 24h cap', () => {
    at(`${HOSTED}/`)
    sessionStorage.setItem('hermes.hostedFirstReply.armedUntil', String(T0 + 10 * HOSTED_LAUNCH_TTL_MS))

    expect(noteHostedFirstReply({ consented: yes, now: T0 })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('never sends from another host even when armed', () => {
    armed()
    at('https://hermes.example.com/')

    expect(noteHostedFirstReply({ consented: yes, now: T0 + 1 })).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('swallows a network failure', async () => {
    armed()
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'))

    expect(noteHostedFirstReply({ consented: yes, now: T0 + 1 })).toBe(true)
    await Promise.resolve()
  })
})

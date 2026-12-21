// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { admissionObserver } = vi.hoisted(() => ({
  admissionObserver: { current: null as ((id: string, status: string) => void) | null }
}))

vi.mock('@/api/canonical-protocol', () => ({
  observeCanonicalAdmissions: (observer: (id: string, status: string) => void) => {
    admissionObserver.current = observer

    return () => undefined
  }
}))

import {
  answerHostedReceipt,
  consumeHostedLaunchMarker,
  HOSTED_FIRST_REPLY_BODY,
  HOSTED_FIRST_REPLY_ENDPOINTS,
  HOSTED_LAUNCH_TTL_MS,
  HOSTED_RECEIPT_NOTICE_ID,
  hostedReceiptEndpoint,
  isHostedAgentOrigin,
  noteHostedFirstReply,
  resetHostedFirstReplyForTests
} from './hosted-first-reply'
import { $notifications, dismissNotification } from './notifications'

const HOSTED = 'https://alpha.agents.nousresearch.com'
const realLocation = window.location
const T0 = 1_800_000_000_000

function at(url: string) {
  const parsed = new URL(url)

  Object.defineProperty(window, 'location', { configurable: true, value: parsed })
  vi.spyOn(window.history, 'replaceState').mockImplementation((_state: unknown, _unused: string, next?: null | string | URL) => {
    Object.defineProperty(window, 'location', { configurable: true, value: new URL(String(next), parsed.origin) })
  })
}

function privacy({ dnt, gpc }: { dnt?: string; gpc?: boolean } = {}) {
  Object.defineProperty(navigator, 'globalPrivacyControl', { configurable: true, value: gpc })
  Object.defineProperty(navigator, 'doNotTrack', { configurable: true, value: dnt ?? null })
}

const notice = () => $notifications.get().find(item => item.id === HOSTED_RECEIPT_NOTICE_ID)
const admitted = (id: string, status = 'started') => admissionObserver.current?.(id, status)
let fetchMock: ReturnType<typeof vi.fn>

function armed() {
  at(`${HOSTED}/?hermes_launch=1`)
  consumeHostedLaunchMarker(T0)
}

beforeEach(() => {
  sessionStorage.clear()
  resetHostedFirstReplyForTests()
  $notifications.set([])
  privacy()
  fetchMock = vi.fn(async () => new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetchMock)
  vi.spyOn(Date, 'now').mockReturnValue(T0 + 1000)
  vi.stubEnv('VITE_HOSTED_FIRST_REPLY_RECEIPT', '1')
  // The Webapp's browser bridge marks the host and installs its own window.hermesDesktop.
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {}
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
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
    ['https://alpha.agents.staging-nousresearch.com', true],
    ['https://a.b.agents.staging-nousresearch.com', false],
    ['https://alpha.agents.staging-nousresearch.com.evil.test', false],
    ['http://127.0.0.1:9119', false]
  ])('%s -> %s', (url: string, expected: boolean) => {
    expect(isHostedAgentOrigin(new URL(url))).toBe(expected)
  })
})

describe('hostedReceiptEndpoint', () => {
  it('pairs each hosted zone with its own Portal and nothing else', () => {
    expect(hostedReceiptEndpoint(new URL('https://alpha.agents.nousresearch.com'))).toBe(
      'https://portal.nousresearch.com/api/first-use/reply'
    )
    expect(hostedReceiptEndpoint(new URL('https://alpha.agents.staging-nousresearch.com'))).toBe(
      'https://portal.staging-nousresearch.com/api/first-use/reply'
    )
    expect(hostedReceiptEndpoint(new URL('https://alpha.agents.staging.nousresearch.com'))).toBeNull()
    expect(hostedReceiptEndpoint(new URL('https://alpha.example.com'))).toBeNull()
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

  it('strips but does not arm a non-true marker, or under GPC', () => {
    at(`${HOSTED}/?hermes_launch=0`)
    expect(consumeHostedLaunchMarker(T0)).toBe(false)
    expect(window.location.href).toBe(`${HOSTED}/`)

    privacy({ gpc: true })
    at(`${HOSTED}/?hermes_launch=1`)
    expect(consumeHostedLaunchMarker(T0)).toBe(false)
    expect(window.location.href).toBe(`${HOSTED}/`)
    expect(sessionStorage.length).toBe(0)
  })

  it('strips but never arms a bundle built without the deploy switch', () => {
    vi.stubEnv('VITE_HOSTED_FIRST_REPLY_RECEIPT', '')
    at(`${HOSTED}/?hermes_launch=1`)

    expect(consumeHostedLaunchMarker(T0)).toBe(false)
    expect(window.location.href).toBe(`${HOSTED}/`)
    expect(sessionStorage.length).toBe(0)
  })

  it('clears a previous build’s arm on a marker-free disabled reload', () => {
    armed()
    expect(sessionStorage.length).toBe(1)
    vi.stubEnv('VITE_HOSTED_FIRST_REPLY_RECEIPT', '')
    expect(consumeHostedLaunchMarker(T0 + 1)).toBe(false)
    expect(sessionStorage.length).toBe(0)
    admitted('adm-1')
    expect(noteHostedFirstReply('adm-1')).toBe(false)
    expect(notice()).toBeUndefined()
  })

  it('checks deployment again before sending a previously offered receipt', () => {
    armed()
    admitted('adm-1')
    expect(noteHostedFirstReply('adm-1')).toBe(true)
    vi.stubEnv('VITE_HOSTED_FIRST_REPLY_RECEIPT', '')
    expect(answerHostedReceipt(true)).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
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
    delete document.documentElement.dataset.hermesDesktopHost
    at(`${HOSTED}/?hermes_launch=1`)

    expect(consumeHostedLaunchMarker(T0)).toBe(false)
  })
})

describe('hosted first-reply receipt', () => {
  it('asks once after this tab’s own reply and sends one credentialed no-referrer CORS POST on Allow', () => {
    armed()
    admitted('adm-1')

    expect(noteHostedFirstReply('adm-1')).toBe(true)
    expect(notice()?.persistent).toBe(true)
    expect(fetchMock).not.toHaveBeenCalled()

    notice()!.action!.onClick()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(notice()).toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]

    expect(url).toBe(HOSTED_FIRST_REPLY_ENDPOINTS['agents.nousresearch.com'])
    expect(init).toMatchObject({
      body: HOSTED_FIRST_REPLY_BODY,
      credentials: 'include',
      headers: { 'Content-Type': 'text/plain' },
      method: 'POST',
      mode: 'cors',
      redirect: 'error',
      referrerPolicy: 'no-referrer'
    })

    // Once per launch: a later reply neither asks nor sends.
    admitted('adm-2')
    expect(noteHostedFirstReply('adm-2')).toBe(false)
    expect(notice()).toBeUndefined()
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('handles the completion arriving before its admission receipt', () => {
    armed()

    expect(noteHostedFirstReply('adm-race')).toBe(false)
    expect(notice()).toBeUndefined()

    admitted('adm-race', 'queued')
    expect(notice()).toBeDefined()
  })

  it('ignores completions that are not this tab’s submits (cron, other tab, unknown, missing id)', () => {
    armed()

    expect(noteHostedFirstReply(undefined)).toBe(false)
    expect(noteHostedFirstReply('cron-turn')).toBe(false)
    admitted('other-status', 'deduplicated')
    expect(noteHostedFirstReply('other-status')).toBe(false)
    expect(notice()).toBeUndefined()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('sends nothing without a launch marker, even for an own reply', () => {
    at(`${HOSTED}/`)
    consumeHostedLaunchMarker(T0)
    admitted('adm-1')

    expect(noteHostedFirstReply('adm-1')).toBe(false)
    expect(notice()).toBeUndefined()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each([
    ['No thanks', () => notice()!.secondaryAction!.onClick()],
    ['dismissing', () => dismissNotification(HOSTED_RECEIPT_NOTICE_ID)]
  ])('%s sends nothing and disarms', (_label: string, decline: () => void) => {
    armed()
    admitted('adm-1')
    noteHostedFirstReply('adm-1')
    decline()

    expect(answerHostedReceipt(true)).toBe(false)
    admitted('adm-2')
    expect(noteHostedFirstReply('adm-2')).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
    expect(sessionStorage.length).toBe(0)
  })

  it('Allow with no qualifying reply sends nothing', () => {
    armed()

    expect(answerHostedReceipt(true)).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each([{ gpc: true }, { dnt: '1' }])('honours %o set after launch', (signal: { dnt?: string; gpc?: boolean }) => {
    armed()
    privacy(signal)
    admitted('adm-1')
    expect(noteHostedFirstReply('adm-1')).toBe(false)
    expect(sessionStorage.length).toBe(0)

    expect(notice()).toBeUndefined()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each([{ gpc: true }, { dnt: '1' }])('rechecks %o after a notice or early completion', signal => {
    armed()
    admitted('first')
    noteHostedFirstReply('first')
    expect(notice()).toBeDefined()
    privacy(signal)
    expect(answerHostedReceipt(true)).toBe(false)
    privacy({})
    armed()
    noteHostedFirstReply('early')
    privacy(signal)
    admitted('early')
    expect(notice()).toBeUndefined()
    expect(sessionStorage.length).toBe(0)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each(['?hermes_launch=1&hermes_launch=0', '?hermes_launch=0#/chat?hermes_launch=1'])(
    'rejects conflicting flags in %s', query => {
      at(`${HOSTED}/${query}`)
      expect(consumeHostedLaunchMarker(T0)).toBe(false)
      expect(sessionStorage.length).toBe(0)
    }
  )

  it('expires after 24 hours', () => {
    armed()
    vi.mocked(Date.now).mockReturnValue(T0 + HOSTED_LAUNCH_TTL_MS)
    admitted('adm-1')

    expect(noteHostedFirstReply('adm-1')).toBe(false)
    expect(notice()).toBeUndefined()
  })

  it('rejects an armed record that outlives the 24h cap', () => {
    at(`${HOSTED}/`)
    sessionStorage.setItem('hermes.hostedFirstReply.armedUntil', String(T0 + 10 * HOSTED_LAUNCH_TTL_MS))
    admitted('adm-1')

    expect(noteHostedFirstReply('adm-1')).toBe(false)
  })

  it('never asks from another host even when armed', () => {
    armed()
    admitted('adm-1')
    at('https://hermes.example.com/')

    expect(noteHostedFirstReply('adm-1')).toBe(false)
    expect(notice()).toBeUndefined()
  })

  it('swallows a network failure', () => {
    armed()
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'))
    admitted('adm-1')
    noteHostedFirstReply('adm-1')

    expect(answerHostedReceipt(true)).toBe(true)
  })
})

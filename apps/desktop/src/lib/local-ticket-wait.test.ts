// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { mintSecondaryWsUrl } from '@/store/gateway-socket-entry'

import { resolveSiblingWsUrl } from './sibling-ws-url'
import { resolveSpeakStreamUrl } from './voice-playback'

// Main waits up to 10 s for a busy local gateway's ticket, 5 s longer than it did, before it starts a hung
// one again. A start that made it inside the window's limit before must still make it (#170866).
const URL_ = 'ws://127.0.0.1:5151/api/ws?native_dial=x'

function bridge(mode: 'local' | 'remote', mintMs: number) {
  const connection = { authMode: 'native', baseUrl: 'http://127.0.0.1:5151', mode, wsUrl: URL_ } as HermesConnection
  const mint = () => new Promise(resolve => setTimeout(() => resolve(URL_), mintMs))

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { getConnection: async () => connection, getGatewayWsUrl: mint }
  })

  return { connection, mint }
}

const outcome = async (dial: Promise<unknown>) => {
  const settled = dial.then(
    value => (value ? 'url' : 'none'),
    () => 'none'
  )

  await vi.advanceTimersByTimeAsync(60_000)

  return settled
}

beforeEach(() => void vi.useFakeTimers())

afterEach(() => {
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

// The slowest mint each limit let through before, and the same one 5 s later.
const DIALS = {
  dictation: { dial: () => resolveSiblingWsUrl({}, '/api/audio/transcribe-stream'), limit: 15_000 },
  speech: { dial: () => resolveSpeakStreamUrl(), limit: 20_000 }
}

for (const [name, { dial, limit }] of Object.entries(DIALS)) {
  it(`${name}: a local gateway started again still gets its URL to the window; a remote limit is unchanged`, async () => {
    bridge('local', limit - 1000 + 5000)
    expect(await outcome(dial())).toBe('url')
    bridge('remote', limit - 1000 + 5000)
    expect(await outcome(dial())).toBe('none')
  })
}

it('another agent: a local gateway started again still gets its URL to the window', async () => {
  const run = (mode: 'local' | 'remote') => {
    const { connection, mint } = bridge(mode, 24_000)

    return outcome(
      mintSecondaryWsUrl(
        { connectionId: null, profile: 'work' } as never,
        false,
        { getGatewayWsUrl: mint } as never,
        connection
      )
    )
  }

  expect([await run('local'), await run('remote')]).toEqual(['url', 'none'])
})

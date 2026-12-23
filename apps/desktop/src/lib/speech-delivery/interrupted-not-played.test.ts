// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as VoiceClientDirect from '@/lib/voice-client-direct'

const h = vi.hoisted(() => ({
  sockets: [] as Array<{ url: string }>
}))

vi.mock('@/lib/voice-client-direct', async importOriginal => {
  const actual = await importOriginal<typeof VoiceClientDirect>()

  return {
    ...actual,
    // No desktop-side direct TTS → the WS relay rung is exercised.
    directTtsConfig: async () => null
  }
})

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => {
    throw new Error('data-url rung must not be reached after a stop')
  })
}))

import { createDeliveryCore } from '@/lib/speech-delivery/core'
import type { SpanAttempt, SpanCommit, SpeechLedger, SpeechSinkPort } from '@/lib/speech-delivery/types'
import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'

class FakeWebSocket {
  static OPEN = 1
  static instances: FakeWebSocket[] = []

  binaryType = ''
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onopen: (() => void) | null = null
  readyState = FakeWebSocket.OPEN

  constructor(public url: string) {
    FakeWebSocket.instances.push(this)
    h.sockets.push(this)
  }

  close() {
    this.readyState = 3
  }

  send() {
    // The server never answers: no PCM ever reaches the speaker.
  }
}

const waitFor = async (cond: () => boolean, ms = 1000) => {
  const start = Date.now()

  while (!cond()) {
    if (Date.now() - start > ms) {
      throw new Error('waitFor timed out')
    }

    await new Promise(r => setTimeout(r, 5))
  }
}

const flush = () => new Promise(r => setTimeout(r, 0))

describe('interrupted stream is not reported as PLAYED', () => {
  beforeEach(() => {
    FakeWebSocket.instances.length = 0
    h.sockets.length = 0
    vi.stubGlobal('WebSocket', FakeWebSocket as unknown as typeof WebSocket)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        getConnection: async () => ({ authMode: 'token', baseUrl: 'http://127.0.0.1:5151', wsUrl: 'ws://127.0.0.1:5151/api/ws?token=x' }),
        getConnectionFor: async () => ({ authMode: 'token', baseUrl: 'http://127.0.0.1:5151', wsUrl: 'ws://127.0.0.1:5151/api/ws?token=x' }),
        getGatewayWsUrl: async () => ({ ok: true, wsUrl: 'ws://127.0.0.1:5151/api/ws?token=x' }),
        getGatewayWsUrlFor: async () => ({ ok: true, wsUrl: 'ws://127.0.0.1:5151/api/ws?token=x' })
      }
    })
  })

  it('a WS-relay clip stopped before its first PCM resolves NOT played', async () => {
    const play = playSpeechText('Alpha bravo charlie delta.', { messageId: 'a1', source: 'read-aloud' })

    // The relay session is open but no PCM has arrived (started === false).
    await waitFor(() => FakeWebSocket.instances.length === 1)
    await flush()

    stopVoicePlayback()

    expect(await play).toBe(false)
  })

  it('a no-start miss is re-driven and spoken (the newest turn is not lost)', async () => {
    // Core-level: a span whose sink attempt is a no-start miss must NOT be committed
    // 'played' from that attempt — the core retries and commits only the real play.
    const rows: SpanCommit[] = []
    let calls = 0

    const ledger: SpeechLedger = {
      cursor: async turnId => {
        const mine = rows.filter(r => r.turnId === turnId)

        return { heardText: [...mine].sort((a, b) => a.seq - b.seq).map(r => r.text).join(' '), committedCharEnd: mine.reduce((m, r) => Math.max(m, r.charRange.end), 0), committedSpans: mine.length }
      },
      commit: async entry => {
        rows.push({ ...entry })
      },
      bind: async () => undefined,
      halt: async () => undefined,
      claim: async () => true
    }

    const sink: SpeechSinkPort = {
      playSpan: async (span): Promise<SpanAttempt> => {
        calls += 1

        // First attempt: killed before any audio (no-start miss). Second: it plays.
        return calls === 1 ? { outcome: 'failed', started: false } : { outcome: 'ended', started: true }
      }
    }

    const core = createDeliveryCore({ chunk: text => [{ charRange: { end: text.length, start: 0 }, seq: 0, text }], ledger, sink })
    const user = { id: 'u1', role: 'user' as const, rowId: 1 }
    const assistant = { id: 'a1', role: 'assistant' as const, rowId: 2 }

    await core.sync({
      assistantId: 'a1',
      currentText: 'Hello there.',
      messages: [user, assistant],
      pending: false,
      sessionId: 's1'
    })

    expect(calls).toBe(2)
    expect(rows.map(r => r.status)).toEqual(['played'])
  })
})

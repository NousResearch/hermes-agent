// @vitest-environment jsdom
// The host's re-transcribe preview windows a long take itself, so the mic streams all of it, like a live wire.
import { afterEach, describe, expect, it, vi } from 'vitest'

const sent: unknown[] = []

class FakeSocket {
  static OPEN = 1
  binaryType = ''
  readyState = 1
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onopen: (() => void) | null = null

  constructor() {
    queueMicrotask(() => this.onopen?.())
  }

  close() {
    this.readyState = 3
  }

  send(data: unknown) {
    sent.push(data)
  }
}

vi.mock('@/api/canonical-protocol', () => ({ openGatewaySocket: () => new FakeSocket() }))
vi.mock('@/lib/sibling-ws-url', () => ({
  resolveSiblingWsUrl: async () => 'ws://127.0.0.1:9/api/audio/transcribe-stream'
}))

import { openDictationStream, PREVIEW_MAX_AUDIO_S } from './voice-stream'

const owner = { profile: 'default' } as never
const RATE = 16_000
const SECOND = new ArrayBuffer(RATE * 2)

afterEach(() => {
  sent.length = 0
})

describe('live words preview upload', () => {
  it('streams the whole take to a preview past its window, as to a live wire', async () => {
    vi.stubGlobal('WebSocket', FakeSocket)
    const preview = await openDictationStream(owner, RATE, undefined, 'dictation', true)

    for (let second = 0; second < PREVIEW_MAX_AUDIO_S + 10; second += 1) {
      preview!.pushAudio(SECOND)
    }

    expect(sent.filter(frame => frame instanceof ArrayBuffer)).toHaveLength(PREVIEW_MAX_AUDIO_S + 10)

    sent.length = 0
    const wire = await openDictationStream(owner, RATE, undefined, 'dictation', false)

    for (let second = 0; second < PREVIEW_MAX_AUDIO_S + 10; second += 1) {
      wire!.pushAudio(SECOND)
    }

    expect(sent.filter(frame => frame instanceof ArrayBuffer)).toHaveLength(PREVIEW_MAX_AUDIO_S + 10)
    vi.unstubAllGlobals()
  })
})

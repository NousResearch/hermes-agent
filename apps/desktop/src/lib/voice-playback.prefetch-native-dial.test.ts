// @vitest-environment jsdom

import { resolveGatewayWsUrl } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { speakText } from '@/hermes'

vi.mock('@/lib/voice-client-direct', () => ({
  cutSentences: (text: string) => [text],
  directTtsConfig: vi.fn(async () => null),
  synthesizeSpeechClientDirect: vi.fn(),
  TtsProviderError: class extends Error {}
}))

vi.mock('@/hermes', () => ({
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  speakText: vi.fn(async () => ({ data_url: 'data:audio/ogg;base64,AAAA' }))
}))

vi.mock('@hermes/shared', () => ({
  resolveGatewayWsUrl: vi.fn()
}))

import { playSpeechText, prefetchSpeechSpan, resolveSpeakStreamUrl, stopVoicePlayback } from './voice-playback'

const NATIVE_DIAL = 'ws://127.0.0.1:9/api/ws?native_dial=nonce&ticket=t'

const sockets: { protocols?: string | string[]; socket: { onclose?: () => void }; url: string }[] = []

class FakeAudio extends EventTarget {
  constructor(readonly src: string) {
    super()
  }

  play() {
    setTimeout(() => this.dispatchEvent(new Event('ended')), 0)

    return Promise.resolve()
  }

  pause() {}
}

const flush = () => new Promise(resolve => setTimeout(resolve, 10))

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('read-aloud on a native-dial desktop', () => {
  beforeEach(() => {
    sockets.length = 0
    vi.mocked(speakText).mockClear()
    vi.mocked(resolveGatewayWsUrl).mockResolvedValue(NATIVE_DIAL)
    vi.stubGlobal('WebSocket', class {
      static CONNECTING = 0
      static OPEN = 1
      readyState = 0

      onclose?: () => void

      constructor(url: string, protocols?: string | string[]) {
        sockets.push({ protocols, socket: this, url })
      }

      close() {}
      send() {}
    })
    vi.stubGlobal('Audio', FakeAudio)
    vi.stubGlobal('hermesDesktop', {
      getConnection: async () => ({}),
      getGatewayWsUrl: () => NATIVE_DIAL
    })
  })

  afterEach(() => {
    stopVoicePlayback()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('dials the speech socket with the ticket in the gateway subprotocol, never the URL', async () => {
    expect(await resolveSpeakStreamUrl()).toContain('/api/audio/speak-stream?native_dial=nonce')

    prefetchSpeechSpan('The next clip.', { prefetchKey: 'turn:7:1', source: 'read-aloud' })
    await flush()

    expect(sockets).toHaveLength(1)
    expect(sockets[0].url).not.toContain('ticket=')
    expect(new URL(sockets[0].url).pathname).toBe('/api/audio/speak-stream')
    expect(sockets[0].protocols).toEqual(['hermes-gateway-v1', 'hermes-gateway-ticket.t'])
  })

  it('a refused prefetch socket still synthesizes the next clip ahead, over REST', async () => {
    const key = 'turn:7:2'

    prefetchSpeechSpan('The clip after.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    // The gateway refuses the socket (no native audio grant): it closes without audio.
    sockets[0].socket.onclose?.()
    await flush()

    expect(speakText).toHaveBeenCalledTimes(1)

    await expect(playSpeechText('The clip after.', { prefetchKey: key, queued: true, source: 'read-aloud' })).resolves.toBe(true)

    expect(speakText).toHaveBeenCalledTimes(1)
  })

  it('without a stream URL, synthesizes the next clip ahead over REST and plays it once', async () => {
    vi.mocked(resolveGatewayWsUrl).mockResolvedValue('ws://127.0.0.1:9/not-the-gateway')
    const key = 'turn:7:1'

    prefetchSpeechSpan('The next clip.', { prefetchKey: key, source: 'read-aloud' })
    await flush()

    expect(speakText).toHaveBeenCalledTimes(1)

    await expect(playSpeechText('The next clip.', { prefetchKey: key, queued: true, source: 'read-aloud' })).resolves.toBe(true)

    expect(speakText).toHaveBeenCalledTimes(1)
    expect(sockets).toEqual([])
  })
})

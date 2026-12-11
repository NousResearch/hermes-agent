// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'

import { GeminiLiveSession } from './gemini-live'
import { type VoiceLiveHandlers } from './voice-live'

// A Gemini Live session is created on the chat OWNER's (connection, profile) —
// the Bot that owns the chat — never on the window's active scope, mirroring
// the TTS legs (#117014): two Bots with different voices configured must get
// their own voices.

const handlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

class FakeWebSocket {
  static readonly OPEN = 1
  static instances: FakeWebSocket[] = []

  binaryType = 'blob'
  readyState = 0
  sent: string[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null

  constructor() {
    FakeWebSocket.instances.push(this)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(): void {
    this.readyState = 3
  }

  openAndSetup(): void {
    this.readyState = FakeWebSocket.OPEN
    this.onopen?.(new Event('open'))
    this.onmessage?.({ data: JSON.stringify({ setupComplete: {} }) } as MessageEvent)
  }
}

function installApi() {
  const api = vi.fn(async (_request: unknown) => ({
    expires_at: '2099-01-01T00:00:00Z',
    model: 'gemini-3.1-flash-live-preview',
    ok: true,
    token: 'tok-1',
    voice: 'Aoede',
    ws_url: 'wss://generativelanguage.googleapis.com/ws/live'
  }))

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

function installMic() {
  const track = { enabled: true, stop: vi.fn() }

  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [track], getTracks: () => [track] }) }
  })
}

/** Start a session and answer the Gemini setup frame so `start()` resolves. */
async function startSession(session: GeminiLiveSession): Promise<void> {
  const before = FakeWebSocket.instances.length
  const starting = session.start([])

  await vi.waitFor(() => expect(FakeWebSocket.instances.length).toBeGreaterThan(before))
  FakeWebSocket.instances.at(-1)!.openAndSetup()
  await starting
}

beforeEach(() => {
  FakeWebSocket.instances = []
  vi.stubGlobal('WebSocket', FakeWebSocket)
  installMic()
})

afterEach(() => {
  vi.unstubAllGlobals()
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('Gemini Live owner routing', () => {
  it('creates the session on the chat owner (connection, profile) ahead of the active scope', async () => {
    const api = installApi()
    setApiRequestConnection('gw-active')
    setApiRequestProfile('research')

    const session = new GeminiLiveSession(handlers, { connectionId: 'gw-bots', profile: 'bot-adam' })
    await startSession(session)
    session.close()

    expect(api).toHaveBeenCalledTimes(1)
    const request = api.mock.calls[0][0] as { connectionId?: string; path: string; priority?: string; profile?: string }

    expect(request.path).toBe('/api/audio/voice-live/gemini/session')
    expect(request.profile).toBe('bot-adam')
    expect(request.connectionId).toBe('gw-bots')
    expect(request.priority).toBe('foreground')

    // Ownerless chats keep the active scope verbatim (the old bare profileScoped()).
    const ownerless = new GeminiLiveSession(handlers, null)
    await startSession(ownerless)
    ownerless.close()
    const plain = api.mock.calls[1][0] as { connectionId?: string; path: string; priority?: string; profile?: string }
    expect(plain.path).toBe('/api/audio/voice-live/gemini/session')
    expect(plain.profile).toBe('research')
    expect(plain.connectionId).toBe('gw-active')
    expect(plain.priority).toBeUndefined()
  })
})

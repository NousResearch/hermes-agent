// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type RealtimeSocketEngine, RealtimeSocketLiveSession } from './realtime-socket-live'
import type { VoiceLiveHandlers } from './voice-live'
import { clearLiveGrants } from './voice-live-grant'

// What the realtime-socket adapter (Grok Voice, ElevenLabs) puts on the wire: the
// server-built session.update verbatim (that is where the delegation policy and
// tools travel), the greeting, and tool calls turned into Hermes delegations with
// Hermes' reply spoken one sentence at a time.

class FakeSocket {
  static instances: FakeSocket[] = []
  readonly url: string
  readonly protocols: string[]
  readyState = 0
  sent: Array<Record<string, unknown>> = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: ((event: { reason?: string }) => void) | null = null

  constructor(url: string, protocols: string[]) {
    this.url = url
    this.protocols = protocols
    FakeSocket.instances.push(this)
  }

  send(raw: string): void {
    this.sent.push(JSON.parse(raw) as Record<string, unknown>)
  }

  close(): void {
    this.readyState = 3
  }

  open(): void {
    this.readyState = 1
    this.onopen?.()
  }

  receive(event: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(event) })
  }
}

const SESSION_UPDATE = {
  session: { instructions: 'persona + delegation policy', tools: [{ name: 'ask_hermes', type: 'function' }] },
  type: 'session.update'
}

function installApi(greeting = 'Hey, what can I do?') {
  const api = vi.fn(async (_request: Record<string, unknown>) => ({
    greeting,
    ok: true,
    session_update: SESSION_UPDATE,
    token: 'ephemeral-xai',
    url: 'wss://api.x.ai/v1/realtime?model=grok-voice-latest'
  }))

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

function handlers() {
  return {
    onClosed: vi.fn<VoiceLiveHandlers['onClosed']>(),
    onDelegation: vi.fn<VoiceLiveHandlers['onDelegation']>(),
    onError: vi.fn<VoiceLiveHandlers['onError']>()
  }
}

async function connect(h = handlers(), engine: RealtimeSocketEngine = 'grok-live') {
  const session = new RealtimeSocketLiveSession(engine, h)
  const started = session.start([])
  await vi.waitFor(() => expect(FakeSocket.instances).toHaveLength(1))
  const socket = FakeSocket.instances[0]
  socket.open()
  await started

  return { h, session, socket }
}

const forced = (socket: FakeSocket) =>
  socket.sent
    .filter(event => (event.item as { type?: string } | undefined)?.type === 'force_message')
    .map(event => ((event.item as { content: Array<{ text: string }> }).content[0] ?? { text: '' }).text)

beforeEach(() => {
  FakeSocket.instances = []
  clearLiveGrants()
  vi.stubGlobal('WebSocket', FakeSocket)
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }) }
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('RealtimeSocketLiveSession (Grok Voice)', () => {
  it('dials with the minted token and sends the server-built session.update first', async () => {
    const api = installApi()
    const { session, socket } = await connect()

    expect(api.mock.calls[0][0]).toMatchObject({ body: { engine: 'grok-live' }, path: '/api/audio/voice-live/session' })
    expect(socket.url).toBe('wss://api.x.ai/v1/realtime?model=grok-voice-latest')
    expect(socket.protocols).toEqual(['xai-client-secret.ephemeral-xai'])
    expect(socket.sent[0]).toEqual(SESSION_UPDATE)
    session.close()
  })

  it('greets once when the session is configured, and not at all when the greeting is off', async () => {
    installApi()
    const { session, socket } = await connect()
    socket.receive({ type: 'session.updated' })
    socket.receive({ type: 'session.updated' })
    expect(forced(socket)).toEqual(['Hey, what can I do?'])
    session.close()

    FakeSocket.instances = []
    installApi('')
    const quiet = await connect()
    quiet.socket.receive({ type: 'session.updated' })
    expect(forced(quiet.socket)).toEqual([])
    quiet.session.close()
  })

  it('turns ask_hermes into a delegation carrying the whole request and speaks the reply verbatim', async () => {
    installApi('')
    const { h, session, socket } = await connect()
    socket.receive({
      status: 'completed',
      transcript: 'what is on my calendar tomorrow',
      type: 'conversation.item.input_audio_transcription.completed'
    })
    socket.receive({ type: 'response.created' })
    socket.receive({
      arguments: JSON.stringify({ request: 'List the events on my calendar for tomorrow' }),
      call_id: 'call_1',
      name: 'ask_hermes',
      type: 'response.function_call_arguments.done'
    })

    expect(h.onDelegation).toHaveBeenCalledWith(
      'call_1',
      [expect.objectContaining({ speaker: 'user', text: expect.stringContaining('calendar tomorrow') })],
      { action: 'ask', request: 'List the events on my calendar for tomorrow' }
    )
    expect(socket.sent).toContainEqual({
      item: { call_id: 'call_1', output: JSON.stringify({ status: 'working' }), type: 'function_call_output' },
      type: 'conversation.item.create'
    })
    socket.receive({ type: 'response.done' })
    session.speak('call_1', 'You have two meetings tomorrow.')
    expect(forced(socket)).toEqual(['You have two meetings tomorrow.'])
    session.close()
  })

  it('a forced message waits for the one being spoken instead of cutting it off', async () => {
    installApi('')
    const { session, socket } = await connect()
    session.speak('call_1', 'Hestia, contemporary American.')
    session.speak('call_1', 'Which one would you like?')
    expect(forced(socket)).toEqual(['Hestia, contemporary American.'])
    socket.receive({ type: 'response.created' })
    socket.receive({ delta: 'Hestia', type: 'response.output_audio_transcript.delta' })
    socket.receive({ type: 'response.done' })
    expect(forced(socket)).toEqual(['Hestia, contemporary American.', 'Which one would you like?'])
    session.close()
  })

  it('a silent hand-off gets a model turn to restate the task once the tool-call response is done', async () => {
    installApi('')
    const { session, socket } = await connect()
    const creates = () => socket.sent.filter(event => event.type === 'response.create').length
    socket.receive({ type: 'response.created' })
    socket.receive({
      arguments: '{"request":"top three Hacker News stories"}',
      call_id: 'call_1',
      name: 'ask_hermes',
      type: 'response.function_call_arguments.done'
    })

    // A second response while one is still running is refused by xAI: wait for response.done.
    expect(creates()).toBe(0)
    socket.receive({ type: 'response.done' })
    expect(creates()).toBe(1)
    // No canned line: the model says its own restating acknowledgement.
    expect(forced(socket)).toEqual([])
    session.close()
  })

  it('a hand-off the model already acknowledged out loud asks for no extra turn', async () => {
    installApi('')
    const { session, socket } = await connect()
    socket.receive({ type: 'response.created' })
    socket.receive({ delta: "I'll grab the top three from Hacker News.", type: 'response.output_audio_transcript.delta' })
    socket.receive({
      arguments: '{"request":"top three Hacker News stories"}',
      call_id: 'call_1',
      name: 'ask_hermes',
      type: 'response.function_call_arguments.done'
    })
    socket.receive({ type: 'response.done' })

    expect(socket.sent.filter(event => event.type === 'response.create')).toHaveLength(0)
    session.close()
  })

  it('reports the user talking from server VAD and turns a progress request into one model turn', async () => {
    installApi('')
    const h = { ...handlers(), onUserSpeaking: vi.fn<NonNullable<VoiceLiveHandlers['onUserSpeaking']>>() }
    const { session, socket } = await connect(h)
    socket.receive({ type: 'input_audio_buffer.speech_started' })
    socket.receive({ type: 'input_audio_buffer.speech_stopped' })
    expect(h.onUserSpeaking.mock.calls).toEqual([[true], [false]])

    session.progress('call_1', 'Still working, nothing is finished yet. Now searching the web.')
    const [note, create] = socket.sent.slice(-2)
    expect(JSON.stringify(note)).toContain('Now searching the web.')
    expect((note.item as { role?: string }).role).toBe('system')
    expect(create).toEqual({ type: 'response.create' })
    session.close()
  })

  it('confirms a steer through the model and routes it to the running delegation', async () => {
    installApi('')
    const { h, session, socket } = await connect()
    socket.receive({
      arguments: '{"request":"book a table"}',
      call_id: 'c1',
      name: 'ask_hermes',
      type: 'response.function_call_arguments.done'
    })
    socket.receive({
      arguments: '{"message":"make it 8pm"}',
      call_id: 'c2',
      name: 'steer_hermes',
      type: 'response.function_call_arguments.done'
    })

    expect(h.onDelegation).toHaveBeenLastCalledWith('c1', [], { action: 'steer', request: 'make it 8pm' })
    expect(socket.sent.at(-1)).toEqual({ type: 'response.create' })
    session.close()
  })

  it('a forced message that never starts frees the queue even after an earlier spoken reply', async () => {
    vi.useFakeTimers()

    try {
      installApi('')
      const session = new RealtimeSocketLiveSession('grok-live', handlers())
      const started = session.start([])
      await vi.waitFor(() => expect(FakeSocket.instances).toHaveLength(1))
      const socket = FakeSocket.instances[0]
      socket.open()
      await started

      // An earlier model reply leaves its transcript behind.
      socket.receive({ type: 'response.created' })
      socket.receive({ delta: 'Sure, one sec.', type: 'response.output_audio_transcript.delta' })
      socket.receive({ type: 'response.done' })

      session.speak('call_1', 'First result.')
      // Dropped server-side: no response.created ever arrives for it.
      vi.advanceTimersByTime(3_000)
      session.speak('call_1', 'Second result.')

      expect(forced(socket)).toEqual(['First result.', 'Second result.'])
      session.close()
    } finally {
      vi.useRealTimers()
    }
  })

  it('a hangup during the handshake settles start instead of hanging it', async () => {
    installApi('')
    const session = new RealtimeSocketLiveSession('grok-live', handlers())
    let settled = false
    const started = session.start([]).then(
      () => (settled = true),
      () => (settled = true)
    )
    await vi.waitFor(() => expect(FakeSocket.instances).toHaveLength(1))

    session.close()
    await vi.waitFor(() => expect(settled).toBe(true), { timeout: 1_000 })
    await started
    expect(session.connected).toBe(false)
  })
})

describe('RealtimeSocketLiveSession (ElevenLabs)', () => {
  // ElevenLabs speaks the OpenAI Realtime protocol: the browser authenticates the way the OpenAI
  // SDK does, and with no force_message each reply sentence is a marked line plus one response.
  const said = (socket: FakeSocket) =>
    socket.sent
      .filter(event => (event.item as { role?: string } | undefined)?.role === 'system')
      .map(event => ((event.item as { content: Array<{ text: string }> }).content[0] ?? { text: '' }).text)
      .filter(text => text.startsWith('[Say to the user] '))

  it('dials with the OpenAI-Realtime subprotocols and mints for its own engine', async () => {
    const api = installApi('')
    const { session, socket } = await connect(handlers(), 'elevenlabs-live')

    expect(api.mock.calls[0][0]).toMatchObject({ body: { engine: 'elevenlabs-live' } })
    expect(socket.protocols).toEqual(['realtime', 'openai-insecure-api-key.ephemeral-xai'])
    expect(socket.sent[0]).toEqual(SESSION_UPDATE)
    session.close()
  })

  it('speaks each sentence as one marked line and one response, never two responses at once', async () => {
    installApi('')
    const { session, socket } = await connect(handlers(), 'elevenlabs-live')
    session.speak('call_1', 'Hestia, contemporary American.')
    session.speak('call_1', 'Which one would you like?')

    expect(said(socket)).toEqual(['[Say to the user] Hestia, contemporary American.'])
    expect(socket.sent.at(-1)).toEqual({ type: 'response.create' })
    expect(forced(socket)).toEqual([])
    socket.receive({ type: 'response.created' })
    socket.receive({ delta: 'Hestia', type: 'response.output_audio_transcript.delta' })
    socket.receive({ type: 'response.done' })
    expect(said(socket)).toEqual([
      '[Say to the user] Hestia, contemporary American.',
      '[Say to the user] Which one would you like?'
    ])
    expect(socket.sent.filter(event => event.type === 'response.create')).toHaveLength(2)
    session.close()
  })
})

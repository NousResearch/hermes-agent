// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RealtimeSocketLiveSession } from './realtime-socket-live'
import type { VoiceLiveHandlers } from './voice-live'
import { clearLiveGrants } from './voice-live-grant'
import { voiceFinishedNote } from './voice-progress'

// Protocol test: the real transport over a real WebSocket against a local server that replays
// the event sequences ElevenLabs and Fish document. ElevenLabs speaks the OpenAI Realtime
// protocol (https://elevenlabs.io/docs/eleven-agents/guides/openai-realtime-compatibility), so the
// shapes are the OpenAI Realtime GA server events: response.created → output_item.added →
// output_audio(_transcript).delta → output_item.done → response.done, function_call items ending
// `completed` / `incomplete`, responses ending `completed` / `cancelled`. The two ElevenLabs-specific
// closes come from its SDK and the pydantic-ai provider: 1000 at `max_duration_seconds`
// (elevenlabs-python types/open_ai_session_config_input.py) and 1002 after 60 s without a client
// message, pings not counted (pydantic-ai realtime/elevenlabs.py, `_keep_alive_after`).

// `ws` ships no types here; the same untyped dynamic import as `src/test/ws-gateway-fixture.ts`.
interface ServerSocket {
  close(code: number, reason: string): void
  on(event: 'message', handler: (raw: Buffer) => void): void
  on(event: 'close', handler: () => void): void
  send(data: string): void
}

interface Server {
  address(): { port: number }
  close(done: () => void): void
  on(event: 'connection', handler: (socket: ServerSocket, request: { headers: Record<string, unknown> }) => void): void
  once(event: 'listening', handler: () => void): void
}

interface WsModule {
  WebSocket: unknown
  WebSocketServer: new (options: Record<string, unknown>) => Server
}

async function wsModule(): Promise<WsModule> {
  const wsPackage = 'ws'

  return (await import(wsPackage)) as WsModule
}

interface Script {
  server: Server
  url: string
  received: Array<Record<string, unknown>>
  peer: () => ServerSocket
}

const SESSION = { instructions: 'persona', tools: [{ name: 'ask_hermes', type: 'function' }], type: 'realtime' }

async function startServer(protocol: 'bearer' | 'realtime', token: string): Promise<Script> {
  const received: Array<Record<string, unknown>> = []
  let peer: null | ServerSocket = null
  let lastClientMessage = Date.now()
  const { WebSocketServer } = await wsModule()
  const server = new WebSocketServer({
    handleProtocols: (protocols: Set<string>) => (protocols.has(protocol) ? protocol : false),
    host: '127.0.0.1',
    port: 0
  })

  server.on('connection', (socket, request) => {
    const secret = protocol === 'bearer' ? token : `openai-insecure-api-key.${token}`
    expect(String(request.headers['sec-websocket-protocol']).split(/,\s*/)).toEqual([protocol, secret])
    peer = socket
    socket.send(JSON.stringify({ session: { id: 'sess_1', ...SESSION }, type: 'session.created' }))
    socket.on('message', raw => {
      const event = JSON.parse(String(raw)) as Record<string, unknown>
      received.push(event)
      lastClientMessage = Date.now()

      if (event.type === 'session.update') {
        socket.send(JSON.stringify({ session: event.session, type: 'session.updated' }))
      }
    })
    if (protocol === 'bearer') {
      return
    }

    // The ElevenLabs idle rule, on the same clock the test moves.
    const idle = setInterval(() => {
      if (Date.now() - lastClientMessage >= 60_000) {
        socket.close(1002, 'idle')
      }
    }, 200)
    socket.on('close', () => clearInterval(idle))
  })
  await new Promise<void>(resolve => server.once('listening', () => resolve()))
  const { port } = server.address()

  return {
    peer: () => {
      if (!peer) {
        throw new Error('no client connected')
      }

      return peer
    },
    received,
    server,
    url: `ws://127.0.0.1:${port}/v1/${protocol === 'bearer' ? 'realtime?model=realtime-1-mini' : 'convai/realtime'}`
  }
}

const emit = (socket: ServerSocket, ...events: Array<Record<string, unknown>>) => {
  for (const event of events) {
    socket.send(JSON.stringify(event))
  }
}

/** One assistant reply as the OpenAI Realtime GA lifecycle sends it. */
function spokenResponse(id: string, transcript: string): Array<Record<string, unknown>> {
  const item = { id: `item_${id}`, role: 'assistant', type: 'message' }

  return [
    { response: { id, output: [], status: 'in_progress' }, type: 'response.created' },
    { item: { ...item, status: 'in_progress' }, response_id: id, type: 'response.output_item.added' },
    { content_index: 0, delta: 'AAAA', item_id: item.id, output_index: 0, response_id: id, type: 'response.output_audio.delta' },
    { delta: transcript, item_id: item.id, response_id: id, type: 'response.output_audio_transcript.delta' },
    { item: { ...item, status: 'completed' }, response_id: id, type: 'response.output_item.done' },
    { response: { id, output: [{ ...item, status: 'completed' }], status: 'completed' }, type: 'response.done' }
  ]
}

/** A response holding an ask_hermes call that ends `status` (`completed`, or cut by the user). */
function toolCallResponse(id: string, callId: string, request: string, status: 'cancelled' | 'completed') {
  const args = JSON.stringify({ request })
  const itemStatus = status === 'completed' ? 'completed' : 'incomplete'
  const item = { arguments: args, call_id: callId, id: `item_${id}`, name: 'ask_hermes', type: 'function_call' }

  return [
    { response: { id, output: [], status: 'in_progress' }, type: 'response.created' },
    { item: { ...item, status: 'in_progress' }, response_id: id, type: 'response.output_item.added' },
    { arguments: args, call_id: callId, item_id: item.id, name: 'ask_hermes', response_id: id, type: 'response.function_call_arguments.done' },
    ...(status === 'cancelled' ? [{ type: 'input_audio_buffer.speech_started' }] : []),
    { item: { ...item, status: itemStatus }, response_id: id, type: 'response.output_item.done' },
    { response: { id, output: [{ ...item, status: itemStatus }], status }, type: 'response.done' }
  ]
}

function handlers() {
  return {
    onClosed: vi.fn<VoiceLiveHandlers['onClosed']>(),
    onDelegation: vi.fn<VoiceLiveHandlers['onDelegation']>(),
    onError: vi.fn<VoiceLiveHandlers['onError']>(),
    onTranscript: vi.fn<NonNullable<VoiceLiveHandlers['onTranscript']>>()
  }
}

let script: Script

async function installServer(protocol: 'bearer' | 'realtime', token: string) {
  clearLiveGrants()
  // A real client socket (ws, the same browser-shaped onopen/onmessage/onclose surface); jsdom's
  // own WebSocket global mixes realms with Node's Event class.
  vi.stubGlobal('WebSocket', (await wsModule()).WebSocket)
  script = await startServer(protocol, token)
  const grant = {
    greeting: 'Hey, what can I do?',
    ok: true,
    session_update: { session: SESSION, type: 'session.update' },
    token,
    url: script.url
  }
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api: vi.fn(async () => grant) } })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }) }
  })
}

afterEach(async () => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
  await new Promise<void>(resolve => script.server.close(() => resolve()))
})

const sentOfType = (type: string) => script.received.filter(event => event.type === type)

const userTexts = () =>
  script.received
    .filter(event => (event.item as { role?: string } | undefined)?.role === 'user')
    .map(event => ((event.item as { content: Array<{ text: string }> }).content[0] ?? { text: '' }).text)

describe('ElevenLabs Realtime over a real socket (documented event sequences)', () => {
  beforeEach(() => installServer('realtime', 'ephemeral-11'))

  it('greets, runs only the completed tool call, and ends normally at the session limit', async () => {
    vi.useFakeTimers({ now: 1_000_000, toFake: ['Date'] })
    const h = handlers()
    const session = new RealtimeSocketLiveSession('elevenlabs-live', h)
    await session.start([])

    // session.update first, then (on session.updated) the greeting as one spoken line.
    await vi.waitFor(() => expect(sentOfType('response.create')).toHaveLength(1))
    expect(script.received[0]).toEqual({ session: SESSION, type: 'session.update' })
    expect(userTexts()).toEqual(['<system>Say this to the user now, word for word, then stop: Hey, what can I do?</system>'])
    const peer = script.peer()
    emit(peer, ...spokenResponse('resp_greet', 'Hey, what can I do?'))
    await vi.waitFor(() => expect(h.onTranscript).toHaveBeenCalled())

    // The user asks for work, then cuts the reply off before it ends: the call must not run.
    emit(
      peer,
      { type: 'input_audio_buffer.speech_started' },
      { type: 'input_audio_buffer.speech_stopped' },
      { item_id: 'item_u1', transcript: 'delete my old branches', type: 'conversation.item.input_audio_transcription.completed' },
      ...toolCallResponse('resp_cut', 'call_cut', 'delete the old branches', 'cancelled')
    )
    // Then asks again, and this time the call completes: it runs exactly once.
    emit(peer, { type: 'input_audio_buffer.speech_stopped' })
    emit(peer, ...toolCallResponse('resp_ok', 'call_ok', 'list my open pull requests', 'completed'))
    await vi.waitFor(() => expect(h.onDelegation).toHaveBeenCalledTimes(1))
    expect(h.onDelegation.mock.calls[0][0]).toBe('call_ok')
    expect(h.onDelegation.mock.calls[0][2]).toEqual({ action: 'ask', request: 'list my open pull requests' })
    await vi.waitFor(() => expect(sentOfType('conversation.item.create').length).toBeGreaterThan(1))
    const outputs = script.received.filter(event => (event.item as { type?: string } | undefined)?.type === 'function_call_output')
    expect(outputs.map(event => (event.item as { call_id: string }).call_id)).toEqual(['call_ok'])

    // The service ends the call at max_duration_seconds with 1000: a normal end, not a lost link.
    vi.setSystemTime(1_000_000 + 600_500)
    peer.close(1000, 'max duration reached')
    await vi.waitFor(() => expect(h.onClosed).toHaveBeenCalledTimes(1))
    expect(h.onClosed.mock.calls[0][0]).toBe('session_limit')
    expect(h.onError).not.toHaveBeenCalled()
  })

  it('a muted call survives the 60 s idle close; a close before the limit is told apart from a drop', async () => {
    vi.useFakeTimers({ now: 2_000_000, toFake: ['Date'] })
    const h = handlers()
    const session = new RealtimeSocketLiveSession('elevenlabs-live', h)
    await session.start([])
    session.setMuted(true)
    await vi.waitFor(() => expect(sentOfType('session.update')).toHaveLength(1))

    // 50 s with no mic frames: the transport's keep-alive goes out before the server's 60 s rule.
    vi.setSystemTime(2_000_000 + 50_000)
    await vi.waitFor(
      () => expect(script.received.some(e => e.type === 'input_audio_buffer.append' && e.audio === '')).toBe(true),
      { interval: 200, timeout: 8_000 }
    )
    vi.setSystemTime(2_000_000 + 65_000)
    await new Promise(resolve => setTimeout(resolve, 500))
    expect(h.onClosed).not.toHaveBeenCalled()

    // The server dropping the link (1006-style, here 1011) is a lost connection.
    script.peer().close(1011, 'server error')
    await vi.waitFor(() => expect(h.onClosed).toHaveBeenCalledTimes(1))
    expect(h.onClosed.mock.calls[0][0]).toBe('connection_lost')
  }, 15_000)
})

// https://docs.fish.audio/api-reference/endpoint/websocket/realtime#tool-calls
describe('Fish Audio Realtime over a real socket', () => {
  beforeEach(() => installServer('bearer', 'ek-fish-test'))

  async function expectReadout(count: number, passage: string) {
    await vi.waitFor(() => expect(sentOfType('response.create')).toHaveLength(count))
    const request = script.received.findLastIndex(event => event.type === 'response.create')
    expect(script.received[request - 1]).toMatchObject({
      item: { content: [{ text: expect.stringContaining(JSON.stringify(passage)) }], role: 'system' },
      type: 'conversation.item.create'
    })
    expect(script.received[request]).toMatchObject({ response: { tool_choice: 'none' } })
  }

  it('sends every sentence after the one-sentence status note, including streamed follow-ups', async () => {
    const session = new RealtimeSocketLiveSession('fish-live', handlers())
    await session.start([])

    try {
      await vi.waitFor(() => expect(sentOfType('response.create')).toHaveLength(1))
      const peer = script.peer()
      emit(peer, ...spokenResponse('greet', 'Hi.'))
      const opening = 'It leaves at noon.'
      const rest = 'Platform six. Bring your ticket.'
      const result = `${opening} ${rest}`

      session.think('task', voiceFinishedNote(result, false))
      session.speak('task', result)
      await expectReadout(2, result)
      emit(peer, ...spokenResponse('result', result))
      // When the opening arrived while Hermes was still writing, only the remainder is owed.
      session.speak('next', opening)
      session.think('next', voiceFinishedNote(result, false))
      session.speak('next', rest)
      await expectReadout(3, opening)
      emit(peer, ...spokenResponse('opening', opening))
      await expectReadout(4, rest)
      expect(userTexts()).toEqual([])
    } finally {
      session.close()
    }
  })

  it('acknowledges a hand-off immediately, uses the late transcript and lets Fish continue before reading the result', async () => {
    const h = handlers()
    const session = new RealtimeSocketLiveSession('fish-live', h)
    await session.start([])

    try {
      await vi.waitFor(() => expect(sentOfType('response.create')).toHaveLength(1))
      expect(script.received[0]).toEqual({ session: SESSION, type: 'session.update' })
      const afterGreeting = script.received.length
      const items = () => script.received.slice(afterGreeting).filter(event => event.type === 'conversation.item.create')
      const peer = script.peer()
      emit(
        peer,
        ...spokenResponse('greet', 'Hey, what can I do?'),
        { item_id: 'user_1', type: 'input_audio_buffer.speech_started' },
        { item_id: 'user_1', type: 'input_audio_buffer.speech_stopped' },
        ...toolCallResponse('ask', 'call_1', 'find my train', 'completed'),
        {
          item_id: 'user_1',
          transcript: 'Find my next train to Rome.',
          type: 'conversation.item.input_audio_transcription.completed'
        }
      )
      await vi.waitFor(() =>
        expect(sentOfType('conversation.item.create')).toContainEqual({
          item: { call_id: 'call_1', output: '{"status":"working"}', type: 'function_call_output' },
          type: 'conversation.item.create'
        })
      )
      await vi.waitFor(() => expect(h.onDelegation).toHaveBeenCalledTimes(1))
      expect(h.onDelegation.mock.calls[0][1]).toContainEqual(
        expect.objectContaining({ speaker: 'user', text: 'Find my next train to Rome. ' })
      )

      session.speak('call_1', 'It leaves at 12:34.')
      session.think('call_1', 'Found a train.')
      await vi.waitFor(() => expect(items()).toHaveLength(2))
      expect(items()[1]).toMatchObject({ item: { role: 'system' } })
      expect(sentOfType('response.create')).toHaveLength(1)
      const continuation = spokenResponse('auto', 'Checking the timetable.')
      emit(peer, ...continuation.slice(0, -1))
      await vi.waitFor(() =>
        expect(h.onTranscript).toHaveBeenCalledWith(
          expect.objectContaining({ speaker: 'assistant', text: 'Checking the timetable.' })
        )
      )
      session.speak('call_1', 'Platform six.')
      // The server can receive a quiet note while the voice is mid-sentence.
      session.think('call_1', 'Found the platform.')
      await vi.waitFor(() => expect(items()).toHaveLength(3))
      expect(sentOfType('response.create')).toHaveLength(1)
      emit(peer, continuation.at(-1)!)
      await expectReadout(2, 'It leaves at 12:34.')
      // Without fresh input after the tool continuation, Fish can complete the request silently.
      expect(items()).toHaveLength(4)
      emit(peer, ...spokenResponse('train', 'It leaves at 12:34.'))
      await expectReadout(3, 'Platform six.')
      emit(peer, ...spokenResponse('platform', 'Platform six.'))
      await vi.waitFor(() =>
        expect(h.onTranscript).toHaveBeenCalledWith(
          expect.objectContaining({ speaker: 'assistant', text: 'Platform six.', relayed: true })
        )
      )
      expect(userTexts()).toEqual([])
      peer.close(4008, 'session limit')
      await vi.waitFor(() => expect(h.onClosed).toHaveBeenCalledWith('session_limit', expect.any(Number)))
      expect(h.onError).not.toHaveBeenCalled()
    } finally {
      session.close()
    }
  })
})

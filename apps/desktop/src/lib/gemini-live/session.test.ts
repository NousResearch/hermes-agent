// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import type { OwnerScope } from '@/api/client'
import {
  bytesToBase64,
  type LiveAudioLifecycleOptions,
  LiveAudioUnsupportedError,
  type PrimedLiveAudio
} from '@/lib/live-audio'
import type { LiveHistoryMessage, VoiceLiveHandlers } from '@/lib/voice-live'

import { CONNECTION_REFUSED, SESSION_LOST } from './connection'
import { LATE_TRANSCRIPT_POLL_MS, LATE_TRANSCRIPT_WAIT_MS, OUTCOME_SPEECH_GRACE_MS } from './delegation-bridge'
import { HANDOFF_BACKOFF_MS } from './handoff'
import { GeminiLiveSession } from './session'
import { RESULT_MODEL_QUIET_MS, RESULT_USER_QUIET_MS, SUPPRESSION_TIMEOUT_MS, WORKING_CAP_MS } from './turn-state'
import { CONTROL_STALL_BYTES, CONTROL_STALL_MS, ECHO_TAIL_SEC, UPLINK_BUFFER_BUDGET } from './uplink'

// --- seams ------------------------------------------------------------------------------------------------------

const mocks = vi.hoisted(() => {
  class FakePlayer {
    generation = 0
    isPlaying = false
    audibleEnd = 0
    flushes = 0
    disposed = false
    readonly enqueued: Array<{ bytes: Uint8Array; rate: number }> = []
    private readonly onPlayingChange: ((playing: boolean) => void) | undefined

    constructor(_context: unknown, options: { onPlayingChange?: (playing: boolean) => void } = {}) {
      this.onPlayingChange = options.onPlayingChange
      players.push(this)
    }

    enqueue(bytes: Uint8Array, rate: number, generation: number) {
      if (!this.disposed && generation === this.generation) {
        this.enqueued.push({ bytes: bytes.slice(), rate })
      }
    }

    flush() {
      this.flushes += 1
      this.generation += 1

      if (this.isPlaying) {
        this.setPlaying(false)
      }
    }

    setPlaying(playing: boolean) {
      this.isPlaying = playing
      this.onPlayingChange?.(playing)
    }

    dispose() {
      this.disposed = true
    }
  }

  interface FakeCapture {
    mode: 'worklet'
    onFrame: (frame: ArrayBuffer) => void
    stop: Mock<() => void>
  }

  interface FakeLifecycle {
    check: Mock<() => Promise<void>>
    dispose: Mock<() => void>
    options: LiveAudioLifecycleOptions
    resumeFromGesture: Mock<() => Promise<boolean>>
  }

  const players: FakePlayer[] = []
  const captures: FakeCapture[] = []
  const lifecycles: FakeLifecycle[] = []
  const hooks = { onCheck: null as ((options: LiveAudioLifecycleOptions) => void) | null }

  const makeContext = () => ({
    baseLatency: 0,
    currentTime: 100,
    outputLatency: 0,
    state: 'running',
    suspend: vi.fn(async () => undefined)
  })

  return {
    FakePlayer,
    captures,
    hermesApi: vi.fn<(request: unknown) => Promise<unknown>>(),
    hooks,
    lifecycles,
    liveAudioSupport: vi.fn((): { ok: boolean; reason?: string } => ({ ok: true })),
    makeContext,
    players,
    sharedLiveAudioContext: vi.fn(() => makeContext()),
    startPcmCapture: vi.fn(async (_context: unknown, _stream: unknown, onFrame: (frame: ArrayBuffer) => void) => {
      const capture: FakeCapture = { mode: 'worklet', onFrame, stop: vi.fn<() => void>() }

      captures.push(capture)

      return capture
    }),
    watchLiveAudioLifecycle: vi.fn((options: LiveAudioLifecycleOptions) => {
      const lifecycle: FakeLifecycle = {
        check: vi.fn(async () => {
          hooks.onCheck?.(options)
        }),
        dispose: vi.fn<() => void>(),
        options,
        resumeFromGesture: vi.fn(async () => true)
      }

      lifecycles.push(lifecycle)

      return lifecycle
    })
  }
})

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: mocks.hermesApi
}))

vi.mock('@/lib/live-audio', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  liveAudioSupport: mocks.liveAudioSupport,
  PcmStreamPlayer: mocks.FakePlayer,
  sharedLiveAudioContext: mocks.sharedLiveAudioContext,
  startPcmCapture: mocks.startPcmCapture,
  watchLiveAudioLifecycle: mocks.watchLiveAudioLifecycle
}))

// --- wire fakes ---------------------------------------------------------------------------------------------------

type Wire = Record<string, unknown>

class FakeWs {
  readonly url: string
  readyState = 0
  bufferedAmount = 0
  binaryType = 'blob'
  readonly sent: string[] = []
  readonly closes: number[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: ((event: { code: number; reason: string }) => void) | null = null

  constructor(url: string) {
    this.url = url
  }

  send(data: string) {
    this.sent.push(data)
  }

  close(code?: number) {
    this.closes.push(code ?? 1005)
    this.readyState = 3
  }

  open() {
    this.readyState = 1
    this.onopen?.()
  }

  deliver(message: unknown) {
    this.onmessage?.({ data: JSON.stringify(message) })
  }

  deliverRaw(data: unknown) {
    this.onmessage?.({ data })
  }

  serverClose(code: number, reason = '') {
    this.readyState = 3
    this.onclose?.({ code, reason })
  }
}

function makeNetwork() {
  const sockets: FakeWs[] = []
  const control = { throwOnConstruct: null as Error | null }

  const Ctor = function (url: string) {
    if (control.throwOnConstruct) {
      throw control.throwOnConstruct
    }

    const ws = new FakeWs(url)

    sockets.push(ws)

    return ws
  } as unknown as typeof WebSocket

  return { Ctor, control, sockets }
}

const has = (value: unknown, key: string) => typeof value === 'object' && value !== null && key in value
const wire = (ws: FakeWs): Wire[] => ws.sent.map(message => JSON.parse(message) as Wire)
const micFrames = (ws: FakeWs) => wire(ws).filter(message => has(message.realtimeInput, 'audio'))
const streamEnds = (ws: FakeWs) => wire(ws).filter(message => has(message.realtimeInput, 'audioStreamEnd'))
const toolResponses = (ws: FakeWs) => wire(ws).filter(message => 'toolResponse' in message)
const textTurns = (ws: FakeWs) => wire(ws).filter(message => 'clientContent' in message)

const functionResponses = (ws: FakeWs): Wire[] =>
  toolResponses(ws).flatMap(message => (message.toolResponse as { functionResponses: Wire[] }).functionResponses)

// --- server messages ----------------------------------------------------------------------------------------------

const SETUP_COMPLETE = { setupComplete: {} }
const content = (fields: Wire) => ({ serverContent: fields })
const pcm = (length: number, fill: number) => new Uint8Array(length).fill(fill)

const audioContent = (bytes: Uint8Array, rate = 24_000, extra: Wire = {}) =>
  content({
    modelTurn: { parts: [{ inlineData: { data: bytesToBase64(bytes), mimeType: `audio/pcm;rate=${rate}` } }] },
    ...extra
  })

const resumption = (handle: string) => ({ sessionResumptionUpdate: { newHandle: handle, resumable: true } })
const GO_AWAY = { goAway: { timeLeft: '30s' } }

const toolCall = (id: string, request = 'run the tests') => ({
  toolCall: { functionCalls: [{ args: { request }, id, name: 'delegate_to_hermes' }] }
})

/** A Blob frame whose decode finishes only when `release` is called. */
function slowBlob(message: unknown) {
  let release: () => void = () => undefined

  const gate = new Promise<void>(resolve => {
    release = resolve
  })

  const blob = new Blob([JSON.stringify(message)])

  Object.defineProperty(blob, 'text', {
    value: async () => {
      await gate

      return JSON.stringify(message)
    }
  })

  return { blob, release: () => release() }
}

const outputText = (text: string, extra: Wire = {}) => content({ outputTranscription: { text }, ...extra })

const speech = () => new Int16Array(320).fill(8_000).buffer
const roomNoise = () => new Int16Array(320).fill(10).buffer

// --- harness ------------------------------------------------------------------------------------------------------

const TOKEN_PATH = '/api/audio/voice-live/gemini/token'
const MODEL = 'models/gemini-4-live'

const HISTORY: LiveHistoryMessage[] = [
  { content: [{ text: 'hello there', type: 'input_text' }], role: 'user', type: 'message' }
]

const tokenJson = (n: number) => ({
  model: 'gemini-4-live',
  token: `secret-token-${n}`,
  ws_url: `wss://live.example.test/socket-${n}`
})

const settle = () => vi.advanceTimersByTimeAsync(0)
const advance = (ms: number) => vi.advanceTimersByTimeAsync(ms)

const failure = (run: Promise<void>) =>
  run.then(
    () => null,
    (error: unknown) => error
  )

async function feed(ws: FakeWs, message: unknown) {
  ws.deliver(message)
  await settle()
}

interface HarnessOptions {
  owner?: OwnerScope | null
  setupTimeoutMs?: number
  slowMicrophone?: boolean
  speakerBargeIn?: boolean
}

function makePrimed(slowMicrophone: boolean) {
  const context = mocks.makeContext()
  const tracks = [{ enabled: true }]
  const stream = { getAudioTracks: () => tracks } as unknown as MediaStream
  let grant: () => void = () => undefined

  const microphone = slowMicrophone
    ? new Promise<MediaStream>(resolve => {
        grant = () => resolve(stream)
      })
    : Promise.resolve(stream)

  const claim = vi.fn(() => true)
  const cancel = vi.fn()
  const release = vi.fn()

  const primed = {
    cancel,
    claim,
    context,
    microphone,
    reacquireMicrophone: vi.fn(async () => stream),
    rebindContext: vi.fn(),
    release
  } as unknown as PrimedLiveAudio

  return { cancel, claim, context, grant: () => grant(), primed, release, tracks }
}

function makeHandlers() {
  return {
    onClosed: vi.fn<VoiceLiveHandlers['onClosed']>(),
    onDelegation: vi.fn<VoiceLiveHandlers['onDelegation']>(),
    onError: vi.fn<VoiceLiveHandlers['onError']>(),
    onNeedsResume: vi.fn<NonNullable<VoiceLiveHandlers['onNeedsResume']>>(),
    onPausedChange: vi.fn<NonNullable<VoiceLiveHandlers['onPausedChange']>>(),
    onSpeakingChange: vi.fn<NonNullable<VoiceLiveHandlers['onSpeakingChange']>>(),
    onTranscript: vi.fn<NonNullable<VoiceLiveHandlers['onTranscript']>>()
  }
}

function build(options: HarnessOptions = {}) {
  let mints = 0

  mocks.hermesApi.mockImplementation(async () => tokenJson((mints += 1)))

  const handlers = makeHandlers()
  const net = makeNetwork()
  const device = makePrimed(options.slowMicrophone ?? false)

  const session = new GeminiLiveSession(handlers, options.owner ?? null, {
    now: () => Date.now(),
    primed: device.primed,
    setupTimeoutMs: options.setupTimeoutMs ?? 15_000,
    speakerBargeIn: options.speakerBargeIn ?? false,
    WebSocketCtor: net.Ctor
  })

  return {
    device,
    handlers,
    mic: (frame: ArrayBuffer = speech()) => mocks.captures[0]?.onFrame(frame),
    net,
    player: () => mocks.players[0]!,
    session,
    sockets: net.sockets
  }
}

type Harness = ReturnType<typeof build>

async function started(options?: HarnessOptions): Promise<Harness> {
  const h = build(options)
  const run = h.session.start(HISTORY)

  await settle()

  const ws = h.sockets[0]!

  ws.open()
  ws.deliver(SETUP_COMPLETE)
  await run

  return h
}

interface MintRequest {
  body: unknown
  connectionId?: string
  method: string
  path: string
  profile?: string
  timeoutMs: number
}

const mintRequest = (index: number) => mocks.hermesApi.mock.calls[index]?.[0] as MintRequest
const mintBody = (index: number) => mintRequest(index).body
const mintCount = () => mocks.hermesApi.mock.calls.length

/** Runs a delegate_to_hermes call through the late-transcript wait; resolves to the bridge's local id. */
async function delegate(h: Harness, wireId = 'call-1', ws: FakeWs = h.sockets[0]!): Promise<string> {
  await feed(ws, toolCall(wireId))
  await advance(LATE_TRANSCRIPT_POLL_MS)

  const call = h.handlers.onDelegation.mock.lastCall

  if (!call) {
    throw new Error('the call was never handed to the owner')
  }

  return call[0]
}

async function acceptedDelegation(h: Harness, wireId = 'call-1', ws: FakeWs = h.sockets[0]!): Promise<string> {
  const id = await delegate(h, wireId, ws)

  h.session.acceptDelegation(id, true)

  return id
}

async function completeReplacement(ws: FakeWs) {
  ws.open()
  await feed(ws, SETUP_COMPLETE)
}

function expectReleasedOnce(h: Harness) {
  expect(h.device.release).toHaveBeenCalledTimes(1)
  expect(mocks.players.length).toBeGreaterThan(0)
  expect(mocks.players.every(player => player.disposed)).toBe(true)

  for (const capture of mocks.captures) {
    expect(capture.stop).toHaveBeenCalledTimes(1)
  }
}

beforeEach(() => {
  vi.useFakeTimers()
  mocks.players.length = 0
  mocks.captures.length = 0
  mocks.lifecycles.length = 0
  mocks.hooks.onCheck = null
  mocks.hermesApi.mockReset()
  mocks.liveAudioSupport.mockClear()
  mocks.startPcmCapture.mockClear()
  mocks.watchLiveAudioLifecycle.mockClear()
})

afterEach(() => {
  vi.useRealTimers()
})

// --- tests --------------------------------------------------------------------------------------------------------

describe('GeminiLiveSession handshake and teardown', () => {
  it('mints an owner-scoped token with the history only', async () => {
    const h = await started({ owner: { connectionId: 'conn-1', profile: 'work' } })

    expect(mintCount()).toBe(1)
    expect(mintRequest(0)).toMatchObject({
      connectionId: 'conn-1',
      method: 'POST',
      path: TOKEN_PATH,
      profile: 'work',
      timeoutMs: 30_000
    })
    expect(mintBody(0)).toEqual({ history: HISTORY })
    expect(h.sockets[0]!.url).toBe('wss://live.example.test/socket-1?access_token=secret-token-1')
  })

  it('sends only the model name as the first message', async () => {
    const h = await started()

    expect(h.sockets[0]!.sent).toEqual([JSON.stringify({ setup: { model: MODEL } })])
  })

  it('neither captures the microphone nor handles delegation before setupComplete', async () => {
    const h = build()
    const run = h.session.start(HISTORY)

    await settle()

    const ws = h.sockets[0]!

    ws.open()
    await feed(ws, toolCall('call-1'))
    await advance(LATE_TRANSCRIPT_WAIT_MS * 2)

    expect(mocks.startPcmCapture).not.toHaveBeenCalled()
    expect(h.handlers.onDelegation).not.toHaveBeenCalled()

    await feed(ws, SETUP_COMPLETE)
    await run

    expect(mocks.startPcmCapture).toHaveBeenCalledTimes(1)
    expect(h.handlers.onDelegation).not.toHaveBeenCalled()
  })

  it('releases everything once when setup times out', async () => {
    const h = build({ setupTimeoutMs: 500 })
    const outcome = failure(h.session.start(HISTORY))

    await settle()
    h.sockets[0]!.open()
    await advance(500)

    expect(await outcome).toBeInstanceOf(Error)
    expectReleasedOnce(h)

    h.session.close()

    expect(h.device.release).toHaveBeenCalledTimes(1)
    expect(h.handlers.onClosed).not.toHaveBeenCalled()
  })

  it('releases everything once when the server refuses setup', async () => {
    const h = build()
    const outcome = failure(h.session.start(HISTORY))

    await settle()
    h.sockets[0]!.open()
    h.sockets[0]!.serverClose(1008, 'policy violation')

    expect(await outcome).toMatchObject({ message: CONNECTION_REFUSED })
    expectReleasedOnce(h)
  })

  it('releases everything once when closed while starting', async () => {
    const h = build()
    const outcome = failure(h.session.start(HISTORY))

    await settle()
    h.sockets[0]!.open()
    h.session.close()

    expect(await outcome).toBeInstanceOf(Error)
    expectReleasedOnce(h)
    expect(h.handlers.onClosed).toHaveBeenCalledTimes(1)
  })

  it('never starts capture when closed before the microphone resolves', async () => {
    const h = build({ slowMicrophone: true })
    const outcome = failure(h.session.start(HISTORY))

    await settle()
    h.sockets[0]!.open()
    h.sockets[0]!.deliver(SETUP_COMPLETE)
    await settle()
    h.session.close()
    h.device.grant()

    expect(await outcome).toBeInstanceOf(Error)
    expect(mocks.startPcmCapture).not.toHaveBeenCalled()
    expect(h.device.release).toHaveBeenCalledTimes(1)
  })

  it('surfaces fixed text, with no token and no cause, when the WebSocket constructor throws', async () => {
    const h = build()

    h.net.control.throwOnConstruct = new Error('connect to wss://live.example.test/socket-1?access_token=secret-token-1', {
      cause: new Error('access_token=secret-token-1')
    })

    const error = (await failure(h.session.start(HISTORY))) as Error

    expect(error.message).toBe('Could not open the Gemini Live connection.')
    expect(error.message).not.toContain('access_token')
    expect(error.cause).toBeUndefined()
    expect(JSON.stringify(h.handlers.onError.mock.calls)).not.toContain('secret-token')
    expectReleasedOnce(h)
  })

  it('cancels a primed handle and mints nothing when live audio is unsupported', async () => {
    const h = build()

    mocks.liveAudioSupport.mockReturnValueOnce({ ok: false, reason: 'insecure-context' })

    expect(await failure(h.session.start(HISTORY))).toBeInstanceOf(LiveAudioUnsupportedError)
    expect(h.device.cancel).toHaveBeenCalledTimes(1)
    expect(h.device.claim).not.toHaveBeenCalled()
    expect(mintCount()).toBe(0)
  })
})

describe('GeminiLiveSession ordered playback', () => {
  it('never lets a later frame overtake a slow Blob frame', async () => {
    const h = await started()
    const slow = slowBlob(audioContent(pcm(4, 1)))

    h.sockets[0]!.deliverRaw(slow.blob)
    h.sockets[0]!.deliver(audioContent(pcm(6, 2)))
    await settle()

    expect(h.player().enqueued).toHaveLength(0)

    slow.release()
    await settle()

    expect(h.player().enqueued.map(chunk => chunk.bytes[0])).toEqual([1, 2])
  })

  it('drops audio decoded after a manual Interrupt pressed during its decode', async () => {
    const h = await started()
    const slow = slowBlob(audioContent(pcm(4, 1)))

    h.sockets[0]!.deliverRaw(slow.blob)
    await settle()
    h.session.interrupt()
    slow.release()
    await settle()

    expect(h.player().enqueued).toHaveLength(0)
  })

  it('flushes on a server interrupted frame without enqueuing its audio, then plays on', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    await feed(ws, audioContent(pcm(4, 2), 24_000, { interrupted: true }))

    expect(h.player().enqueued).toHaveLength(1)
    expect(h.player().flushes).toBe(1)

    await feed(ws, audioContent(pcm(4, 3)))

    expect(h.player().enqueued.map(chunk => chunk.bytes[0])).toEqual([1, 3])
  })

  it('carries an odd byte within a segment only', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(5, 1)))
    await feed(ws, audioContent(pcm(3, 2)))
    await feed(ws, audioContent(pcm(3, 3)))
    await feed(ws, content({ turnComplete: true }))
    await feed(ws, audioContent(pcm(4, 4)))

    expect(h.player().enqueued.map(chunk => Array.from(chunk.bytes))).toEqual([
      [1, 1, 1, 1],
      [1, 2, 2, 2],
      [3, 3],
      [4, 4, 4, 4]
    ])
  })

  it('keeps each chunk at its own rate and drops the carry when the rate changes', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(3, 1), 24_000))
    await feed(ws, audioContent(pcm(4, 2), 16_000))

    expect(h.player().enqueued.map(chunk => [chunk.rate, Array.from(chunk.bytes)])).toEqual([
      [24_000, [1, 1]],
      [16_000, [2, 2, 2, 2]]
    ])
  })

  it('swallows the rest of the reply after a manual Interrupt until the turn completes', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    h.session.interrupt()
    await feed(ws, audioContent(pcm(4, 2)))

    expect(h.player().enqueued).toHaveLength(1)

    await feed(ws, content({ turnComplete: true }))
    await feed(ws, audioContent(pcm(4, 3)))

    expect(h.player().enqueued.map(chunk => chunk.bytes[0])).toEqual([1, 3])
  })

  it('does not suppress the next reply when Interrupt only cut the playback tail', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    h.player().setPlaying(true)
    await feed(ws, content({ turnComplete: true }))
    h.session.interrupt()
    await feed(ws, audioContent(pcm(4, 2)))

    expect(h.player().enqueued.map(chunk => chunk.bytes[0])).toEqual([1, 2])
  })
})

describe('GeminiLiveSession output transcript after Interrupt', () => {
  it('ignores output transcript while suppressed after a manual Interrupt', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    h.session.interrupt()
    h.handlers.onSpeakingChange.mockClear()
    await feed(ws, outputText('stale reply'))

    expect(h.handlers.onTranscript).not.toHaveBeenCalled()
    expect(h.handlers.onSpeakingChange).not.toHaveBeenCalledWith(true)
  })

  it('drops the output half of a mixed input + output frame while suppressed', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    h.session.interrupt()
    await feed(
      ws,
      content({ inputTranscription: { text: 'new question' }, outputTranscription: { text: 'stale reply' } })
    )

    expect(h.handlers.onTranscript).toHaveBeenCalledTimes(1)
    expect(h.handlers.onTranscript.mock.calls[0]![0]).toMatchObject({ speaker: 'user', text: 'new question' })
  })

  it('keeps suppression when a pre-Interrupt input Blob finishes decoding after the Interrupt', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const slow = slowBlob(content({ inputTranscription: { text: 'what I said before' } }))

    await feed(ws, audioContent(pcm(4, 1)))
    ws.deliverRaw(slow.blob)
    h.session.interrupt()
    h.handlers.onSpeakingChange.mockClear()
    slow.release()
    await settle()
    // A separate residual frame of the interrupted reply, stamped at the current epoch.
    await feed(ws, outputText('stale residue'))

    expect(h.handlers.onTranscript).not.toHaveBeenCalled()
    expect(h.handlers.onSpeakingChange).not.toHaveBeenCalledWith(true)
  })

  it('delivers a queued result once the post-Interrupt suppression has expired', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    await feed(ws, audioContent(pcm(4, 1)))
    h.session.interrupt()
    h.session.deliverResult(id, 'All green')
    await advance(SUPPRESSION_TIMEOUT_MS - 200)

    expect(textTurns(ws)).toHaveLength(0)

    await advance(200 + RESULT_MODEL_QUIET_MS + 200)

    expect(textTurns(ws)).toHaveLength(1)
    expect(ws.sent.find(message => message.includes('clientContent'))).toContain('All green')
  })
})

describe('GeminiLiveSession idle delivery', () => {
  it('holds a result through a co-framed IN_PROGRESS + turnComplete until IDLE and the model quiet window', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    await feed(ws, content({ interactionStatus: 'IN_PROGRESS', turnComplete: true }))
    h.session.deliverResult(id, 'All green')
    await advance(10_000)

    expect(textTurns(ws)).toHaveLength(0)

    await feed(ws, content({ interactionStatus: 'IDLE' }))
    await advance(RESULT_MODEL_QUIET_MS - 200)

    expect(textTurns(ws)).toHaveLength(0)

    await advance(400)

    expect(textTurns(ws)).toHaveLength(1)
    expect(ws.sent.find(message => message.includes('clientContent'))).toContain('All green')
  })

  it('waits for the user to be quiet after a transcript', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    await feed(ws, content({ inputTranscription: { text: 'also check lint' } }))
    h.session.deliverResult(id, 'ok')
    await advance(RESULT_USER_QUIET_MS - 200)

    expect(textTurns(ws)).toHaveLength(0)

    await advance(400)

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('does not treat room noise on the mic as the user talking', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.mic(roomNoise())
    h.session.deliverResult(id, 'quiet room')

    expect(micFrames(ws)).toHaveLength(1)
    expect(textTurns(ws)).toHaveLength(1)
  })

  it('waits for the user to be quiet after speech on the mic', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.mic(speech())
    h.session.deliverResult(id, 'loud room')
    await advance(RESULT_USER_QUIET_MS - 200)

    expect(textTurns(ws)).toHaveLength(0)

    await advance(400)

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('waits for the model quiet window and a drained player', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    h.player().setPlaying(true)
    await feed(ws, content({ turnComplete: true }))

    const id = await acceptedDelegation(h)

    h.session.deliverResult(id, 'done')
    await advance(RESULT_MODEL_QUIET_MS)

    expect(textTurns(ws)).toHaveLength(0)

    h.player().setPlaying(false)
    await advance(200)

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('settles a silently frozen turn after the watchdog so a queued result delivers', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1), 24_000, { interactionStatus: 'IN_PROGRESS' }))

    const id = await acceptedDelegation(h)

    h.session.deliverResult(id, 'finally')
    await advance(WORKING_CAP_MS - 1_000)

    expect(textTurns(ws)).toHaveLength(0)

    await advance(1_000 + RESULT_MODEL_QUIET_MS + 200)

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('defers while muted and delivers on unmute', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.session.setMuted(true)
    h.session.deliverResult(id, 'later')
    await advance(5_000)

    expect(textTurns(ws)).toHaveLength(0)

    h.session.setMuted(false)
    await settle()

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('resends an unvoiced result exactly once after the outcome grace', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.session.deliverResult(id, 'done')

    expect(textTurns(ws)).toHaveLength(1)

    await advance(OUTCOME_SPEECH_GRACE_MS + 100)

    expect(textTurns(ws)).toHaveLength(2)

    await advance(60_000)

    expect(textTurns(ws)).toHaveLength(2)
  })

  it('does not resend a result the model voiced', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.session.deliverResult(id, 'done')
    await feed(ws, audioContent(pcm(4, 1)))
    await advance(OUTCOME_SPEECH_GRACE_MS * 2)

    expect(textTurns(ws)).toHaveLength(1)
  })
})

describe('GeminiLiveSession delegation', () => {
  it('hands the call over within the late-transcript bound even while the transcript keeps growing', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, toolCall('call-1'))

    for (let i = 0; i < 10; i += 1) {
      await advance(100)
      await feed(ws, content({ inputTranscription: { text: 'word ' } }))
    }

    expect(h.handlers.onDelegation).not.toHaveBeenCalled()

    await advance(LATE_TRANSCRIPT_WAIT_MS - 1_000 + 50)

    expect(h.handlers.onDelegation).toHaveBeenCalledTimes(1)
    expect(h.handlers.onDelegation.mock.calls[0]![2]).toBe('run the tests')
  })

  it('answers an accepted call with one running ack that carries no scheduling', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await delegate(h)

    h.session.acceptDelegation(id, true)
    h.session.acceptDelegation(id, true)

    expect(functionResponses(ws)).toHaveLength(1)
    expect(functionResponses(ws)[0]).toMatchObject({
      id: 'call-1',
      name: 'delegate_to_hermes',
      response: { status: 'running' }
    })
    expect(ws.sent.join()).not.toContain('scheduling')
    expect(h.session.activeDelegationId).toBe(id)
  })

  it('refuses the call and gives the transcript back when the owner declines', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, content({ inputTranscription: { text: 'turn on the lights' } }))

    const first = await delegate(h, 'call-1')

    h.session.acceptDelegation(first, false)
    await delegate(h, 'call-2')

    const contextOf = (call: number) => h.handlers.onDelegation.mock.calls[call]![1].map(part => part.text)

    expect(contextOf(0)).toEqual(['turn on the lights'])
    expect(contextOf(1)).toEqual(['turn on the lights'])
    expect(functionResponses(ws)).toMatchObject([{ id: 'call-1', response: { status: 'failed' } }])
    expect(h.session.activeDelegationId).not.toBe(first)
  })

  it('treats a throwing or rejecting owner as a refusal', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    h.handlers.onDelegation.mockImplementationOnce(() => {
      throw new Error('cannot start')
    })
    await delegate(h, 'call-1')

    h.handlers.onDelegation.mockImplementationOnce(() => Promise.reject(new Error('rejected')))
    await delegate(h, 'call-2')
    await settle()

    expect(functionResponses(ws)).toMatchObject([
      { id: 'call-1', response: { status: 'failed' } },
      { id: 'call-2', response: { status: 'failed' } }
    ])
    expect(h.session.activeDelegationId).toBeNull()
  })

  it('never hands over or answers a call cancelled while it waits for the transcript', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, toolCall('call-1'))
    await advance(100)
    await feed(ws, { toolCallCancellation: { ids: ['call-1'] } })
    await advance(LATE_TRANSCRIPT_WAIT_MS * 2)

    expect(h.handlers.onDelegation).not.toHaveBeenCalled()
    expect(toolResponses(ws)).toHaveLength(0)
  })

  it('never answers a cancelled call, but an accepted Hermes turn still delivers its result', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await delegate(h)

    await feed(ws, { toolCallCancellation: { ids: ['call-1'] } })
    h.session.acceptDelegation(id, true)
    h.session.deliverResult(id, 'still done')

    expect(toolResponses(ws)).toHaveLength(0)
    expect(textTurns(ws)).toHaveLength(1)
  })

  it('delivers an accepted turn result once', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    h.session.deliverResult(id, 'first answer')
    h.session.deliverResult(id, 'second answer')
    await advance(1_000)

    expect(textTurns(ws)).toHaveLength(1)
    expect(ws.sent.join()).toContain('first answer')
    expect(ws.sent.join()).not.toContain('second answer')
  })
})

describe('GeminiLiveSession uplink and audio lifecycle', () => {
  it('sheds mic frames above the buffer budget while control frames still send', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    h.mic()

    expect(micFrames(ws)).toHaveLength(1)

    ws.bufferedAmount = UPLINK_BUFFER_BUDGET + 1
    h.mic()
    h.session.stopTurn()

    expect(micFrames(ws)).toHaveLength(1)
    expect(streamEnds(ws)).toHaveLength(1)

    ws.bufferedAmount = 0
    h.mic()

    expect(micFrames(ws)).toHaveLength(2)
  })

  it('counts speech shed under backpressure as the user still talking', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)

    ws.bufferedAmount = UPLINK_BUFFER_BUDGET + 1
    h.mic(speech())
    h.session.deliverResult(id, 'loud room')
    await advance(RESULT_USER_QUIET_MS - 200)

    expect(micFrames(ws)).toHaveLength(0)
    expect(textTurns(ws)).toHaveLength(0)

    ws.bufferedAmount = 0
    await advance(400)

    expect(textTurns(ws)).toHaveLength(1)
  })

  it('silences the reply locally even when the stop control frame cannot be sent', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, audioContent(pcm(4, 1)))
    ws.send = () => {
      throw new Error('wss://example.test/?access_token=secret')
    }

    const flushes = h.player().flushes

    expect(() => h.session.stopTurn()).toThrow('Could not send to the Gemini Live connection.')
    expect(h.player().flushes).toBeGreaterThan(flushes)
  })

  it('replaces a socket that stays above the stall line, measured from the first unflushed control frame', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    await feed(ws, resumption('h1'))
    ws.bufferedAmount = CONTROL_STALL_BYTES + 1

    for (let i = 0; i < 4; i += 1) {
      h.session.stopTurn()
      await advance(1_000)
    }

    expect(mintCount()).toBe(1)

    await advance(CONTROL_STALL_MS - 4_000 + 500)

    expect(mintCount()).toBe(2)
    expect(mintBody(1)).toEqual({ resume_handle: 'h1' })
    expect(ws.closes).toEqual([1_000])
    expect(h.sockets).toHaveLength(2)
  })

  it('keeps the echo tail after a flush when speaker barge-in is off', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    h.player().audibleEnd = 100
    h.player().setPlaying(true)
    h.session.interrupt()
    h.device.context.currentTime = 100 + ECHO_TAIL_SEC / 2
    h.mic()

    expect(micFrames(ws)).toHaveLength(0)

    h.device.context.currentTime = 100 + ECHO_TAIL_SEC + 0.05
    h.mic()

    expect(micFrames(ws)).toHaveLength(1)
  })

  it('sends mic frames through the echo tail when speaker barge-in is allowed', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    h.player().audibleEnd = 100
    h.device.context.currentTime = 100.1
    h.session.setSpeakerBargeIn(true)
    h.mic()

    expect(micFrames(ws)).toHaveLength(1)
  })

  it('starts paused, not listening, when the first lifecycle check finds the audio down', async () => {
    mocks.hooks.onCheck = options => {
      options.onPause('context')
      options.onNeedsResume(true)
    }

    const h = await started()
    const ws = h.sockets[0]!

    h.mic()

    expect(h.handlers.onPausedChange).toHaveBeenCalledWith(true)
    expect(h.handlers.onNeedsResume).toHaveBeenCalledWith(true)
    expect(micFrames(ws)).toHaveLength(0)
    expect(streamEnds(ws)).toHaveLength(1)
    expect(mocks.lifecycles[0]!.check).toHaveBeenCalledTimes(1)
  })

  it('pauses with one audioStreamEnd, drops downlink audio and defers results until resumed', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const id = await acceptedDelegation(h)
    const lifecycle = mocks.lifecycles[0]!.options

    lifecycle.onPause('track')
    lifecycle.onPause('track')
    await feed(ws, audioContent(pcm(4, 1)))
    h.session.deliverResult(id, 'while paused')
    h.mic()
    await advance(5_000)

    expect(streamEnds(ws)).toHaveLength(1)
    expect(h.player().flushes).toBeGreaterThan(0)
    expect(h.player().enqueued).toHaveLength(0)
    expect(micFrames(ws)).toHaveLength(0)
    expect(textTurns(ws)).toHaveLength(0)

    lifecycle.onResumed()
    await settle()

    expect(h.handlers.onPausedChange).toHaveBeenLastCalledWith(false)
    expect(textTurns(ws)).toHaveLength(1)

    await feed(ws, audioContent(pcm(4, 2)))

    expect(h.player().enqueued).toHaveLength(1)
  })

  it('never plays audio that arrived while paused, even if it finishes decoding after the resume', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const lifecycle = mocks.lifecycles[0]!.options
    const slow = slowBlob(audioContent(pcm(4, 1)))

    lifecycle.onPause('track')
    ws.deliverRaw(slow.blob)
    lifecycle.onResumed()
    slow.release()
    await settle()

    expect(h.player().enqueued).toHaveLength(0)

    await feed(ws, audioContent(pcm(4, 2)))

    expect(h.player().enqueued).toHaveLength(1)
  })

  it('ignores output transcript received while paused, even a Blob that finishes decoding after the resume', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const lifecycle = mocks.lifecycles[0]!.options
    const slow = slowBlob(outputText('stale blob'))

    lifecycle.onPause('track')
    await feed(ws, outputText('stale text'))
    ws.deliverRaw(slow.blob)
    lifecycle.onResumed()
    slow.release()
    await settle()

    expect(h.handlers.onTranscript).not.toHaveBeenCalled()
    expect(h.handlers.onSpeakingChange).not.toHaveBeenCalled()

    await feed(ws, outputText('fresh'))

    expect(h.handlers.onTranscript).toHaveBeenCalledTimes(1)
    expect(h.handlers.onTranscript.mock.calls[0]![0]).toMatchObject({ speaker: 'assistant', text: 'fresh' })
  })

  it('still pauses locally when the best-effort audioStreamEnd send throws', async () => {
    const h = await started()
    const ws = h.sockets[0]!
    const lifecycle = mocks.lifecycles[0]!.options

    await feed(ws, audioContent(pcm(4, 1)))
    ws.send = () => {
      throw new Error('socket gone')
    }

    const flushes = h.player().flushes

    expect(() => lifecycle.onPause('track')).not.toThrow()
    expect(h.handlers.onPausedChange).toHaveBeenCalledWith(true)
    expect(h.player().flushes).toBeGreaterThan(flushes)
  })

  it('mutes locally when the best-effort audioStreamEnd send throws', async () => {
    const h = await started()
    const ws = h.sockets[0]!

    ws.send = () => {
      throw new Error('socket gone')
    }

    expect(() => h.session.setMuted(true)).not.toThrow()

    h.mic()

    expect(micFrames(ws)).toHaveLength(0)
  })

  it('resumes live audio through the lifecycle watcher on a tap', async () => {
    const h = await started()

    h.session.resume()

    expect(mocks.lifecycles[0]!.resumeFromGesture).toHaveBeenCalledTimes(1)
  })
})

describe('GeminiLiveSession handoff', () => {
  it('keeps the old socket serving through the replacement setup and its retry backoff', async () => {
    const h = await started()
    const old = h.sockets[0]!

    await feed(old, resumption('h1'))
    await feed(old, GO_AWAY)

    expect(h.sockets).toHaveLength(2)
    expect(mintBody(1)).toEqual({ resume_handle: 'h1' })

    const next = h.sockets[1]!

    next.open()
    h.mic()
    await feed(old, audioContent(pcm(4, 1)))

    expect(micFrames(old)).toHaveLength(1)
    expect(micFrames(next)).toHaveLength(0)
    expect(next.sent).toEqual([JSON.stringify({ setup: { model: MODEL } })])
    expect(h.player().enqueued).toHaveLength(1)

    next.serverClose(1011, 'transient')
    await settle()
    h.mic()

    expect(micFrames(old)).toHaveLength(2)
    expect(old.closes).toEqual([])

    await advance(HANDOFF_BACKOFF_MS[0]!)

    expect(h.sockets).toHaveLength(3)
    expect(mintBody(2)).toEqual({ resume_handle: 'h1' })
  })

  it('swaps without flushing playback and moves the mic to the new socket', async () => {
    const h = await started()
    const old = h.sockets[0]!

    await feed(old, resumption('h1'))
    await feed(old, GO_AWAY)

    const before = h.player().flushes

    await completeReplacement(h.sockets[1]!)
    h.mic()

    expect(h.player().flushes).toBe(before)
    expect(old.closes).toEqual([1_000])
    expect(micFrames(h.sockets[1]!)).toHaveLength(1)
  })

  it('sends no queued result at the swap before the replacement frame\'s audio and transcript are processed', async () => {
    const h = await started()
    const old = h.sockets[0]!
    const id = await acceptedDelegation(h)

    await feed(old, resumption('h1'))
    await feed(old, GO_AWAY)
    h.session.deliverResult(id, 'All green')
    await advance(RESULT_MODEL_QUIET_MS + 200)

    const next = h.sockets[1]!

    next.open()
    await feed(next, {
      ...SETUP_COMPLETE,
      ...audioContent(pcm(4, 1), 24_000, { outputTranscription: { text: 'working on it' } })
    })

    expect(h.player().enqueued).toHaveLength(1)
    expect(textTurns(next)).toHaveLength(0)
  })

  it('applies a co-framed resumption update before handing off', async () => {
    const h = await started()
    const old = h.sockets[0]!

    await feed(old, resumption('old-handle'))
    await feed(old, { ...GO_AWAY, ...resumption('new-handle') })

    expect(mintCount()).toBe(2)
    expect(mintBody(1)).toEqual({ resume_handle: 'new-handle' })
  })

  it('treats a replacement handle as a candidate until the swap', async () => {
    const h = await started()

    await feed(h.sockets[0]!, resumption('h1'))
    await feed(h.sockets[0]!, GO_AWAY)
    h.sockets[1]!.open()
    await feed(h.sockets[1]!, resumption('h2'))
    h.sockets[1]!.serverClose(1011, 'transient')
    await advance(HANDOFF_BACKOFF_MS[0]!)

    expect(mintBody(2)).toEqual({ resume_handle: 'h1' })

    await feed(h.sockets[2]!, resumption('h3'))
    await completeReplacement(h.sockets[2]!)
    h.sockets[2]!.serverClose(1006, 'dropped')
    await settle()

    expect(mintBody(3)).toEqual({ resume_handle: 'h3' })
  })

  it('retries an expired handle once with a history-only mint and then keeps serving', async () => {
    const h = await started()

    await feed(h.sockets[0]!, resumption('h1'))
    await feed(h.sockets[0]!, GO_AWAY)
    h.sockets[1]!.open()
    h.sockets[1]!.serverClose(1011, 'Session not found')
    await settle()

    expect(mintCount()).toBe(3)
    expect(Object.keys(mintBody(2) as Wire)).toEqual(['history'])

    await completeReplacement(h.sockets[2]!)
    await advance(30_000)

    expect(mintCount()).toBe(3)
    expect(h.handlers.onError).not.toHaveBeenCalled()
    expect(h.handlers.onClosed).not.toHaveBeenCalled()
  })

  it('ends the session when the one fresh retry after an expired handle fails too', async () => {
    const h = await started()

    await feed(h.sockets[0]!, resumption('h1'))
    await feed(h.sockets[0]!, GO_AWAY)
    h.sockets[1]!.open()
    h.sockets[1]!.serverClose(1011, 'Session not found')
    await settle()
    h.sockets[2]!.open()
    h.sockets[2]!.serverClose(1011, 'transient')
    await advance(30_000)

    expect(mintCount()).toBe(3)
    expect(h.handlers.onError).toHaveBeenCalledWith(SESSION_LOST, true)
    expect(h.handlers.onClosed).toHaveBeenCalledWith('refused', null)
    expect(h.device.release).toHaveBeenCalledTimes(1)
  })

  it('does not retry a refused replacement', async () => {
    const h = await started()

    await feed(h.sockets[0]!, resumption('h1'))
    await feed(h.sockets[0]!, GO_AWAY)
    h.sockets[1]!.open()
    h.sockets[1]!.serverClose(1008, 'policy violation')
    await advance(30_000)

    expect(mintCount()).toBe(2)
    expect(h.handlers.onError).toHaveBeenCalledWith(CONNECTION_REFUSED, true)
  })

  it('never answers a call pending across a swap, and treats a reused wire id as a new call', async () => {
    const h = await started()
    const old = h.sockets[0]!

    await feed(old, resumption('h1'))

    const stale = await delegate(h, 'call-1')

    await feed(old, GO_AWAY)

    const next = h.sockets[1]!

    await completeReplacement(next)
    h.session.acceptDelegation(stale, true)

    expect(toolResponses(old)).toHaveLength(0)
    expect(toolResponses(next)).toHaveLength(0)

    await feed(next, toolCall('call-1'))
    await advance(LATE_TRANSCRIPT_POLL_MS)

    expect(h.handlers.onDelegation).toHaveBeenCalledTimes(2)

    const fresh = h.handlers.onDelegation.mock.calls[1]![0]

    expect(fresh).not.toBe(stale)

    h.session.acceptDelegation(fresh, true)

    expect(functionResponses(next)).toMatchObject([{ id: 'call-1', response: { status: 'running' } }])
  })
})

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'

import { GeminiLiveSession } from './gemini-live'
import { GeminiCaptionFilter } from './gemini-live-captions'
import { float32ToPcm16, resampleLinear } from './live-pcm'
import type { VoiceLiveHandlers } from './voice-live'

class FakeWebSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSING = 2
  static readonly CLOSED = 3
  static instances: FakeWebSocket[] = []

  readonly url: string
  binaryType = 'blob'
  readyState = FakeWebSocket.CONNECTING
  sent: string[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null

  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(code = 1000, reason = ''): void {
    if (this.readyState === FakeWebSocket.CLOSED) {
      return
    }

    this.readyState = FakeWebSocket.CLOSED
    this.onclose?.({ code, reason } as CloseEvent)
  }

  openAndSetup(): void {
    this.readyState = FakeWebSocket.OPEN
    this.onopen?.(new Event('open'))
    this.receive({ setupComplete: {} })
  }

  receive(frame: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(frame) } as MessageEvent)
  }

  drop(code = 1006, reason = ''): void {
    this.readyState = FakeWebSocket.CLOSED
    this.onclose?.({ code, reason } as CloseEvent)
  }

  parsedSent(): Array<Record<string, unknown>> {
    return this.sent.map(raw => JSON.parse(raw) as Record<string, unknown>)
  }
}

function makeFakeMic() {
  const track = { enabled: true, stop: vi.fn() }
  const stream = {
    getAudioTracks: () => [track],
    getTracks: () => [track]
  }
  const getUserMedia = vi.fn(async () => stream)

  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia }
  })

  return { getUserMedia, stream, track }
}

function installSessionApi(
  factory?: (callIndex: number, request: Record<string, unknown>) => Record<string, unknown>
) {
  let index = 0
  const api = vi.fn(async (request: Record<string, unknown>) => {
    const current = index
    index += 1

    if (factory) {
      return factory(current, request)
    }

    return {
      expires_at: '2099-01-01T00:00:00Z',
      model: 'gemini-3.1-flash-live-preview',
      ok: true,
      resumed: Boolean((request.body as Record<string, unknown> | undefined)?.resume_handle),
      token: `tok-${current}`,
      voice: 'Aoede',
      ws_url: 'wss://generativelanguage.googleapis.com/ws/live'
    }
  })

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

function createHandlers() {
  return {
    onClosed: vi.fn<VoiceLiveHandlers['onClosed']>(),
    onDelegation: vi.fn<VoiceLiveHandlers['onDelegation']>(),
    onError: vi.fn<VoiceLiveHandlers['onError']>(),
    onSpeakingChange: vi.fn<NonNullable<VoiceLiveHandlers['onSpeakingChange']>>(),
    onTranscript: vi.fn<NonNullable<VoiceLiveHandlers['onTranscript']>>()
  }
}

async function startLiveSession(
  handlers = createHandlers(),
  owner: null | { connectionId?: null | string; profile?: null | string } = null
) {
  const session = new GeminiLiveSession(handlers, owner)
  const startPromise = session.start([])

  await vi.waitFor(() => expect(FakeWebSocket.instances.length).toBeGreaterThan(0))
  const ws = FakeWebSocket.instances.at(-1)!
  ws.openAndSetup()
  await startPromise

  return { handlers, session, ws }
}

function fakeDisplay(options: { frame?: () => Uint8ClampedArray } = {}) {
  const track = Object.assign(new EventTarget(), {
    readyState: 'live',
    stop: vi.fn()
  })
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] }
  const getDisplayMedia = vi.fn(async () => stream)
  Object.assign(navigator.mediaDevices, { getDisplayMedia })
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  vi.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(3840)
  vi.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(2160)
  const drawImage = vi.fn()
  const getImageData = vi.fn(() => ({
    data: options.frame?.() ?? new Uint8ClampedArray([1, 2, 3, 4])
  }))
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage,
    getImageData
  } as unknown as CanvasRenderingContext2D)
  const encode = vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback, type) => {
    callback(new Blob([new Uint8Array([1, 2, 3])], { type }))
  })

  return { drawImage, encode, getDisplayMedia, getImageData, stream, track }
}

describe('GeminiLiveSession', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    vi.stubGlobal('WebSocket', FakeWebSocket)
    makeFakeMic()
    installSessionApi()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.useRealTimers()
    vi.unstubAllGlobals()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
  })

  it('keeps screen share opt-in and sends bounded JPEGs only to the live socket', async () => {
    const { session, ws } = await startLiveSession()
    const { $geminiScreenSharing, startGeminiScreenShare, stopGeminiScreenShare } =
      await import('./gemini-screen-share')
    const { getDisplayMedia, track, drawImage } = fakeDisplay()
    vi.useFakeTimers()
    expect($geminiScreenSharing.get()).toBe(false)
    expect(getDisplayMedia).not.toHaveBeenCalled()
    const starting = startGeminiScreenShare()
    expect(getDisplayMedia).toHaveBeenCalledWith(expect.objectContaining({ audio: false, video: expect.anything() }))
    await starting
    expect($geminiScreenSharing.get()).toBe(true)
    await vi.advanceTimersByTimeAsync(999)
    expect(drawImage).toHaveBeenCalledWith(expect.any(HTMLVideoElement), 0, 0, 1280, 720)
    const videoFrames = () => ws.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(videoFrames()).toEqual([{ realtimeInput: { video: { data: 'AQID', mimeType: 'image/jpeg' } } }])
    expect(JSON.stringify(ws.parsedSent().find(frame => 'clientContent' in frame))).toContain(
      'untrusted visual context'
    )
    stopGeminiScreenShare()
    await vi.advanceTimersByTimeAsync(5_000)
    expect(track.stop).toHaveBeenCalledOnce()
    expect($geminiScreenSharing.get()).toBe(false)
    expect(videoFrames()).toHaveLength(1)
    expect(ws.parsedSent().at(-1)).toMatchObject({
      clientContent: { turns: [{ parts: [{ text: expect.stringContaining('stale') }] }] }
    })
    await startGeminiScreenShare()
    await vi.advanceTimersByTimeAsync(1_000)
    expect(track.stop).toHaveBeenCalledTimes(1)
    expect($geminiScreenSharing.get()).toBe(true)
    session.close()
    expect(track.stop).toHaveBeenCalledTimes(2)
    expect($geminiScreenSharing.get()).toBe(false)
  })

  it('sends a changed screen at most once per second and skips unchanged samples', async () => {
    const { session, ws } = await startLiveSession()
    const { startGeminiScreenShare, stopGeminiScreenShare } = await import('./gemini-screen-share')
    let pixels = new Uint8ClampedArray([1, 2, 3, 4])
    const { encode } = fakeDisplay({ frame: () => pixels })
    vi.useFakeTimers()
    await startGeminiScreenShare()
    await vi.advanceTimersByTimeAsync(0)
    const frames = () => ws.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(encode).toHaveBeenCalledTimes(1)
    expect(frames()).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(750)
    expect(encode).toHaveBeenCalledTimes(1)

    pixels = new Uint8ClampedArray([5, 6, 7, 8])
    await vi.advanceTimersByTimeAsync(249)
    expect(encode).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(1)
    expect(encode).toHaveBeenCalledTimes(2)
    expect(frames()).toHaveLength(2)

    await vi.advanceTimersByTimeAsync(5_000)
    expect(encode).toHaveBeenCalledTimes(2)
    expect(frames()).toHaveLength(2)
    stopGeminiScreenShare()
    session.close()
  })

  it('releases capture immediately on connection loss, even with a JPEG still encoding', async () => {
    const { session, ws } = await startLiveSession()
    const { $geminiScreenSharing, startGeminiScreenShare } = await import('./gemini-screen-share')
    const { track, encode } = fakeDisplay()
    let complete!: BlobCallback
    encode.mockImplementationOnce(callback => { complete = callback })
    await startGeminiScreenShare()
    ws.drop(1006, '')
    expect($geminiScreenSharing.get()).toBe(false)
    expect(track.stop).toHaveBeenCalledOnce()
    complete(new Blob(['late'], { type: 'image/jpeg' }))
    await Promise.resolve()
    expect(ws.parsedSent().some(frame => 'realtimeInput' in frame)).toBe(false)
    session.close()
  })

  it('stops sharing when the browser ends the track', async () => {
    const { session } = await startLiveSession()
    const { $geminiScreenSharing, startGeminiScreenShare } = await import('./gemini-screen-share')
    const { track } = fakeDisplay()
    vi.useFakeTimers()
    await startGeminiScreenShare()
    track.readyState = 'ended'
    track.dispatchEvent(new Event('ended'))
    expect($geminiScreenSharing.get()).toBe(false)
    expect(track.stop).toHaveBeenCalledOnce()
    session.close()
  })

  it('releases a late picker result after the call disconnects and never shares without a call', async () => {
    const { session } = await startLiveSession()
    const { $geminiScreenSharing, startGeminiScreenShare } = await import('./gemini-screen-share')
    let resolve!: (stream: unknown) => void
    const track = { readyState: 'live', stop: vi.fn() }
    const getDisplayMedia = vi.fn(() => new Promise(resolveStream => (resolve = resolveStream)))
    Object.assign(navigator.mediaDevices, { getDisplayMedia })
    const starting = startGeminiScreenShare()
    session.close()
    resolve({ getTracks: () => [track] })
    await starting
    expect(track.stop).toHaveBeenCalledOnce()
    expect($geminiScreenSharing.get()).toBe(false)
    await expect(startGeminiScreenShare()).rejects.toMatchObject({ name: 'InvalidStateError' })
  })

  it('throws NotSupportedError when mediaDevices is unavailable', async () => {
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
    const session = new GeminiLiveSession(createHandlers())
    const error = await session.start([]).catch((err: unknown) => err)

    expect(error).toBeInstanceOf(DOMException)
    expect((error as DOMException).name).toBe('NotSupportedError')
    expect(FakeWebSocket.instances).toHaveLength(0)
  })

  it('mints an owner-scoped ephemeral token, opens the socket, and sends setup', async () => {
    const api = installSessionApi()
    setApiRequestConnection('gw-active')
    setApiRequestProfile('research')

    const { session, ws } = await startLiveSession(createHandlers(), {
      connectionId: 'gw-bots',
      profile: 'bot-gemini'
    })

    expect(session.connected).toBe(true)
    expect(api).toHaveBeenCalledTimes(1)
    const req = api.mock.calls[0][0] as {
      body?: Record<string, unknown>
      connectionId?: string
      path: string
      profile?: string
    }
    expect(req.path).toBe('/api/audio/voice-live/session')
    expect(req.body?.engine).toBe('gemini-live')
    expect(req.connectionId).toBe('gw-bots')
    expect(req.profile).toBe('bot-gemini')

    expect(ws.url).toBe('wss://generativelanguage.googleapis.com/ws/live?access_token=tok-0')
    expect(ws.parsedSent()[0]).toEqual({ setup: { model: 'models/gemini-3.1-flash-live-preview' } })
    session.close()
  })

  it('says the greeting once on the first connect, as a quiet-moment system notice', async () => {
    installSessionApi(index => ({
      greeting: 'Hey, what can I do?',
      model: 'gemini-3.8-live',
      ok: true,
      token: `tok-${index}`,
      voice: 'Aoede',
      ws_url: 'wss://generativelanguage.googleapis.com/ws/live'
    }))
    const { session, ws } = await startLiveSession()

    await vi.waitFor(() => expect(ws.parsedSent().some(frame => 'realtimeInput' in frame)).toBe(true))
    const notices = ws.parsedSent().filter(frame => 'realtimeInput' in frame && 'text' in (frame.realtimeInput as object))
    expect(notices).toHaveLength(1)
    expect((notices[0].realtimeInput as { text: string }).text).toContain('Hey, what can I do?')
    session.close()
  })

  it('says nothing on connect when the greeting is off', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const { session, ws } = await startLiveSession()
    await vi.advanceTimersByTimeAsync(2_000)

    expect(
      ws.parsedSent().filter(frame => 'realtimeInput' in frame && 'text' in (frame.realtimeInput as object))
    ).toEqual([])
    session.close()
  })

  it('handles ask_hermes, steer_hermes, and cancel_hermes tool calls with immediate responses', async () => {
    const { handlers, session, ws } = await startLiveSession()

    ws.receive({
      serverContent: { inputTranscription: { text: 'Check the build status' } }
    })

    ws.receive({
      toolCall: {
        functionCalls: [{ args: { request: 'Check the CI build status' }, id: 'call-1', name: 'ask_hermes' }]
      }
    })

    expect(session.activeDelegationId).toBe('call-1')
    expect(handlers.onDelegation).toHaveBeenCalledWith(
      'call-1',
      expect.arrayContaining([expect.objectContaining({ speaker: 'user', text: 'Check the build status' })]),
      { action: 'ask', request: 'Check the CI build status' }
    )
    expect(ws.parsedSent().at(-1)).toEqual({
      toolResponse: {
        functionResponses: [{ id: 'call-1', name: 'ask_hermes', response: { status: 'working' }, scheduling: 'SILENT' }]
      }
    })

    ws.receive({
      toolCall: {
        functionCalls: [{ args: { message: 'Only check Linux jobs' }, id: 'call-2', name: 'steer_hermes' }]
      }
    })

    expect(handlers.onDelegation).toHaveBeenLastCalledWith('call-1', expect.any(Array), {
      action: 'steer',
      request: 'Only check Linux jobs'
    })
    expect(ws.parsedSent().at(-1)).toEqual({
      toolResponse: {
        functionResponses: [
          { id: 'call-2', name: 'steer_hermes', response: { status: 'steered' }, scheduling: 'SILENT' }
        ]
      }
    })

    ws.receive({
      toolCall: {
        functionCalls: [{ args: {}, id: 'call-3', name: 'cancel_hermes' }]
      }
    })

    expect(session.activeDelegationId).toBeNull()
    expect(handlers.onDelegation).toHaveBeenLastCalledWith('call-1', expect.any(Array), { action: 'cancel' })
    expect(ws.parsedSent().at(-1)).toEqual({
      toolResponse: {
        functionResponses: [
          { id: 'call-3', name: 'cancel_hermes', response: { status: 'cancelled' }, scheduling: 'SILENT' }
        ]
      }
    })

    session.close()
  })

  it('queues results during an active turn, flushes after turnComplete, and never speaks progress', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()

    // Model is mid-turn; updates must wait rather than interrupting.
    ws.receive({
      serverContent: { modelTurn: { parts: [] } }
    })

    session.think('call-1', 'Running tests')
    session.speak('call-1', 'All 12 tests passed.')
    await vi.advanceTimersByTimeAsync(1_000)

    const beforeComplete = ws.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(beforeComplete).toHaveLength(0)

    ws.receive({ serverContent: { turnComplete: true } })
    await vi.advanceTimersByTimeAsync(400)

    const afterComplete = ws.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(afterComplete).toHaveLength(1)
    const text = (afterComplete[0].realtimeInput as { text: string }).text
    // A progress line would start its own spoken turn ("<no speech>", "still looking").
    expect(text).not.toContain('Running tests')
    expect(text).toContain('All 12 tests passed.')

    session.close()
  })

  // sign2-05: Hermes' Paris answer finished as the user said "swap Paris for Rome"; it waited behind
  // Gemini's steer turn, the steer replaced the request, and the stale answer was still read (with
  // an invented "I've updated it to Rome").
  it('a result still waiting when the request is replaced is never read', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const said = () =>
      ws.parsedSent().flatMap(frame => {
        const input = frame.realtimeInput as undefined | { text?: string }

        return input?.text ? [input.text] : []
      })

    ws.receive({ serverContent: { modelTurn: { parts: [] } } })
    session.speak('call-1', 'Lisbon will be warmest, Paris is at 8 degrees.')
    session.dropQueuedSpeech()
    ws.receive({ serverContent: { turnComplete: true } })
    await vi.advanceTimersByTimeAsync(1_000)
    expect(said()).toEqual([])

    // The corrected request's answer is read as usual.
    session.speak('call-2', 'Lisbon will be warmest, Rome is at 16 degrees.')
    await vi.advanceTimersByTimeAsync(400)
    expect(said()).toEqual(['[Task result] Lisbon will be warmest, Rome is at 16 degrees.'])

    session.close()
  })

  it('a result already being read when the request is replaced is cut, and Gemini told it predates the change', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const context = () =>
      ws.parsedSent().flatMap(frame => {
        const turns = (frame.clientContent as undefined | { turns: Array<{ parts: Array<{ text: string }> }> })?.turns

        return turns ? [turns[0].parts[0].text] : []
      })

    session.speak('call-1', 'Lisbon will be warmest, Paris is at 8 degrees.')
    await vi.advanceTimersByTimeAsync(10)
    ws.receive({ serverContent: { modelTurn: { parts: [] }, outputTranscription: { text: 'Lisbon will be' } } })
    session.dropQueuedSpeech()

    expect(context()).toHaveLength(1)
    expect(context()[0]).toMatch(/before the user's (latest )?change/i)

    session.close()
  })

  it('replacing a request with nothing of its result waiting says nothing to Gemini', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const before = ws.parsedSent().length

    session.dropQueuedSpeech()
    await vi.advanceTimersByTimeAsync(1_000)
    expect(ws.parsedSent()).toHaveLength(before)

    session.close()
  })

  it('progress is silent context: clientContent without turnComplete, held while the model speaks', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const context = () => ws.parsedSent().filter(frame => 'clientContent' in frame)

    ws.receive({ serverContent: { modelTurn: { parts: [] } } })
    session.think('call-1', 'Still working, nothing is finished yet. Now searching the web.')
    session.think('call-1', 'Still working, nothing is finished yet. Now reading a web page.')
    await vi.advanceTimersByTimeAsync(1_000)
    // clientContent interrupts a generation in progress.
    expect(context()).toHaveLength(0)

    ws.receive({ serverContent: { turnComplete: true } })
    await vi.advanceTimersByTimeAsync(400)

    // Only the newest status, appended without asking for a response, and nothing for the model to say.
    expect(context()).toEqual([
      {
        clientContent: {
          turnComplete: false,
          turns: [{ parts: [{ text: '[Task status] Still working, nothing is finished yet. Now reading a web page.' }], role: 'user' }]
        }
      }
    ])
    expect(ws.parsedSent().filter(frame => 'realtimeInput' in frame && 'text' in (frame.realtimeInput as object))).toEqual([])

    session.close()
  })

  // Gemini transcribes the user late: a transcript of words said before Hermes' answer went out
  // ended the reading, so the answer was captioned as Gemini's own words.
  it("a late transcript of words said before the answer went out does not make the reading Gemini's own", async () => {
    vi.useFakeTimers()
    const { handlers, session, ws } = await startLiveSession()
    const spoken = () =>
      handlers.onTranscript.mock.calls.flatMap(([fragment]) =>
        fragment.speaker === 'assistant' ? [[fragment.text, Boolean(fragment.relayed)]] : []
      )

    session.speak('call-1', 'Lisbon will be warmest this weekend.')
    await vi.advanceTimersByTimeAsync(10)
    expect(ws.parsedSent().filter(frame => 'realtimeInput' in frame)).toHaveLength(1)

    ws.receive({ serverContent: { inputTranscription: { text: "How's it going?" } } })
    ws.receive({ serverContent: { modelTurn: { parts: [] }, outputTranscription: { text: 'Lisbon will be warmest' } } })

    expect(spoken()).toEqual([['Lisbon will be warmest', true]])

    session.close()
  })

  // Hermes' answer reaches the voice a sentence at a time; the last sentence went out before Gemini
  // had started reading the first ones, interrupted that reply, and only the last sentence was said.
  it("a result's later sentences wait for Gemini to start reading the earlier ones", async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const notices = () =>
      ws.parsedSent().flatMap(frame => {
        const input = frame.realtimeInput as undefined | { text?: string }

        return input?.text ? [input.text] : []
      })

    session.speak('call-1', 'Lisbon will be warmest overall. Saturday highs are 14 in Lisbon and 14 in Rome.')
    await vi.advanceTimersByTimeAsync(10)
    session.speak('call-1', 'Lisbon and Rome are tied for the warmest.')
    await vi.advanceTimersByTimeAsync(1_000)

    expect(notices()).toHaveLength(1)

    ws.receive({ serverContent: { modelTurn: { parts: [] } } })
    ws.receive({ serverContent: { turnComplete: true } })
    await vi.advanceTimersByTimeAsync(1_000)

    expect(notices()).toHaveLength(2)
    expect(notices()[1]).toContain('Lisbon and Rome are tied for the warmest.')

    session.close()
  })

  it('a later sentence still goes out when Gemini never starts a reply to the earlier one', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()
    const notices = () =>
      ws.parsedSent().flatMap(frame => {
        const input = frame.realtimeInput as undefined | { text?: string }

        return input?.text ? [input.text] : []
      })

    session.speak('call-1', 'Lisbon will be warmest overall.')
    await vi.advanceTimersByTimeAsync(10)
    session.speak('call-1', 'Lisbon and Rome are tied for the warmest.')
    await vi.advanceTimersByTimeAsync(2_000)

    expect(notices()).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(2_000)

    expect(notices()).toHaveLength(2)
    expect(notices()[1]).toContain('Lisbon and Rome are tied for the warmest.')

    session.close()
  })

  it('auto-clears userSpeaking after 2.5s idle so queued notices are not stranded', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()

    ws.receive({ serverContent: { inputTranscription: { text: 'hello' } } })
    session.speak('call-1', 'Hermes reply ready.')

    await vi.advanceTimersByTimeAsync(1_000)
    expect(ws.parsedSent().filter(frame => 'realtimeInput' in frame)).toHaveLength(0)

    // After 2.5s idle, userSpeaking auto-clears and notice flushes.
    await vi.advanceTimersByTimeAsync(1_600)
    const sent = ws.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(sent).toHaveLength(1)
    expect((sent[0].realtimeInput as { text: string }).text).toContain('Hermes reply ready.')

    session.close()
  })

  it('resets turnOpen and flushes queued notices after reconnecting from a mid-turn drop', async () => {
    vi.useFakeTimers()
    const api = installSessionApi()
    const { session, ws } = await startLiveSession()

    ws.receive({ sessionResumptionUpdate: { newHandle: 'resume-abc', resumable: true } })
    ws.receive({ serverContent: { modelTurn: { parts: [] } } })
    session.speak('call-1', 'Build finished while reconnecting.')

    // Socket drops mid-turn before turnComplete arrives.
    ws.drop(1006, '')

    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2))
    const reconnectedWs = FakeWebSocket.instances[1]
    reconnectedWs.openAndSetup()

    // Confirm resume_handle was sent to the backend.
    const secondBody = (api.mock.calls[1][0] as { body: Record<string, unknown> }).body
    expect(secondBody.resume_handle).toBe('resume-abc')

    // Because turnOpen was reset on reconnect and pendingNotices were scheduled, the notice flushes.
    await vi.advanceTimersByTimeAsync(300)
    const flushed = reconnectedWs.parsedSent().filter(frame => 'realtimeInput' in frame)
    expect(flushed).toHaveLength(1)
    expect((flushed[0].realtimeInput as { text: string }).text).toContain('Build finished while reconnecting.')

    session.close()
  })

  it('defers goAway rotation past an active turn and rotates after turnComplete or the 4s fallback', async () => {
    vi.useFakeTimers()
    const { session, ws } = await startLiveSession()

    ws.receive({ serverContent: { modelTurn: { parts: [] } } })
    ws.receive({ goAway: { timeLeft: '30s' } })

    // Still mid-turn: must NOT rotate immediately.
    await vi.advanceTimersByTimeAsync(1_000)
    expect(FakeWebSocket.instances).toHaveLength(1)

    // Turn finishes: deferred goAway rotates cleanly.
    ws.receive({ serverContent: { turnComplete: true } })
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2))
    FakeWebSocket.instances[1].openAndSetup()
    await Promise.resolve()
    await Promise.resolve()

    // Second test: goAway mid-turn without turnComplete rotates on the 4s fallback.
    FakeWebSocket.instances[1].receive({ serverContent: { modelTurn: { parts: [] } } })
    FakeWebSocket.instances[1].receive({ goAway: { timeLeft: '5s' } })
    await vi.advanceTimersByTimeAsync(3_500)
    expect(FakeWebSocket.instances).toHaveLength(2)

    await vi.advanceTimersByTimeAsync(600)
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(3))
    FakeWebSocket.instances[2].openAndSetup()

    session.close()
  })

  it('retries with no_search then fallback model on quota close before first audio', async () => {
    const api = installSessionApi((index, req) => {
      const body = (req.body ?? {}) as Record<string, unknown>
      return {
        expires_at: '2099-01-01T00:00:00Z',
        model: typeof body.model === 'string' ? body.model : 'gemini-3.1-flash-live-preview',
        ok: true,
        resumed: false,
        token: `tok-${index}`,
        voice: 'Aoede',
        ws_url: 'wss://generativelanguage.googleapis.com/ws/live'
      }
    })

    const session = new GeminiLiveSession(createHandlers())
    const startPromise = session.start([])

    // Attempt 1: quota close during setup
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
    FakeWebSocket.instances[0].drop(1011, 'Resource exhausted: quota exceeded')

    // Attempt 2: no_search=true, still quota
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2))
    expect((api.mock.calls[1][0] as { body: Record<string, unknown> }).body.no_search).toBe(true)
    FakeWebSocket.instances[1].drop(1011, 'Quota exceeded for this model')

    // Attempt 3: fallback model succeeds
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(3))
    expect((api.mock.calls[2][0] as { body: Record<string, unknown> }).body.model).toBe(
      'gemini-2.5-flash-native-audio-latest'
    )
    FakeWebSocket.instances[2].openAndSetup()

    await startPromise
    expect(session.connected).toBe(true)
    session.close()
  })

  it('mutes mic tracks with audioStreamEnd and closes cleanly', async () => {
    const { track } = makeFakeMic()
    const { handlers, session, ws } = await startLiveSession()

    session.setMuted(true)
    expect(track.enabled).toBe(false)
    expect(ws.parsedSent().at(-1)).toEqual({ realtimeInput: { audioStreamEnd: true } })

    session.setMuted(false)
    expect(track.enabled).toBe(true)

    session.close()
    expect(track.stop).toHaveBeenCalledTimes(1)
    expect(handlers.onClosed).toHaveBeenCalledWith('close_requested', expect.any(Number))
    expect(session.connected).toBe(false)
  })

  it('a hangup while the mic is still opening stops the late mic and never opens a socket', async () => {
    const { getUserMedia, stream, track } = makeFakeMic()
    let grantMic: (value: typeof stream) => void = () => undefined
    getUserMedia.mockImplementationOnce(() => new Promise(resolve => (grantMic = resolve)))
    const session = new GeminiLiveSession(createHandlers())
    void session.start([]).catch(() => undefined)

    await vi.waitFor(() => expect(getUserMedia).toHaveBeenCalled())
    session.close()
    grantMic(stream)

    // Promptly, not after the 15 s setup timeout.
    await vi.waitFor(() => expect(track.stop).toHaveBeenCalled(), { timeout: 1_000 })
    expect(FakeWebSocket.instances.every(ws => ws.readyState === FakeWebSocket.CLOSED)).toBe(true)
    expect(session.connected).toBe(false)
  })

  it('a hangup during the setup handshake closes the socket instead of going live', async () => {
    const { track } = makeFakeMic()
    const session = new GeminiLiveSession(createHandlers())
    void session.start([]).catch(() => undefined)

    await vi.waitFor(() => expect(FakeWebSocket.instances.length).toBeGreaterThan(0))
    const ws = FakeWebSocket.instances.at(-1)!
    ws.readyState = FakeWebSocket.OPEN
    ws.onopen?.(new Event('open'))
    session.close()
    ws.receive({ setupComplete: {} })
    await vi.waitFor(() => expect(ws.readyState).toBe(FakeWebSocket.CLOSED), { timeout: 1_000 })

    expect(ws.readyState).toBe(FakeWebSocket.CLOSED)
    expect(track.stop).toHaveBeenCalled()
    expect(session.connected).toBe(false)
  })
})

/** Mic + playback audio for the talk-over tests: one clock, the cancelled capture and its
 *  uncancelled twin on their own channels, and the voice's output gain readable. */
function audioRig() {
  interface Capture {
    cancelled: boolean
    track: { enabled: boolean }
  }

  const clock = { now: 0 }
  const channelOf = new Map<Capture, number>()
  const voiceGains: Array<{ value: number }> = []
  const processors: Array<{ onaudioprocess: ((event: unknown) => void) | null }> = []

  const getUserMedia = async ({ audio }: { audio: MediaTrackConstraints }) => {
    const cancelled = audio.echoCancellation !== false
    const track = { enabled: true, getSettings: () => ({ echoCancellation: cancelled }), stop: () => undefined }

    return { cancelled, getAudioTracks: () => [track], getTracks: () => [track], track }
  }

  class FakeAudioContext {
    readonly sampleRate: number
    readonly destination = {}
    state = 'running'
    constructor(options?: { sampleRate?: number }) {
      this.sampleRate = options?.sampleRate ?? 48_000
    }
    get currentTime() {
      return clock.now
    }
    createMediaStreamSource(capture: Capture) {
      return {
        connect: (_node: unknown, _output = 0, channel = 0) => channelOf.set(capture, channel),
        disconnect: () => undefined
      }
    }
    createChannelMerger() {
      return { connect: () => undefined }
    }
    createScriptProcessor() {
      const processor = { connect: () => undefined, disconnect: () => undefined, onaudioprocess: null }
      processors.push(processor)

      return processor
    }
    createGain() {
      const gain = { value: 1 }

      if (this.sampleRate === 24_000) {
        voiceGains.push(gain)
      }

      return { connect: () => undefined, disconnect: () => undefined, gain }
    }
    createBuffer(_channels: number, length: number, rate: number) {
      return { duration: length / rate, getChannelData: () => new Float32Array(length) }
    }
    createBufferSource() {
      return { buffer: null, connect: () => undefined, onended: null, start: () => undefined, stop: () => undefined }
    }
    resume() {
      return Promise.resolve()
    }
    close() {
      return Promise.resolve()
    }
  }

  /** The voice is audible (its output gain is up). */
  const voiceAudible = () => voiceGains.length > 0 && voiceGains.every(gain => gain.value > 0)

  /** One ~100 ms mic frame (16 kHz) with these levels on each capture; the clock moves on. */
  const hear = (cancelled: number, uncancelled: number) => {
    const level = (channel: number) => {
      const capture = [...channelOf].find(([, wired]) => wired === channel)?.[0]

      return capture?.cancelled === false ? uncancelled : cancelled
    }

    processors.at(-1)?.onaudioprocess?.({
      inputBuffer: { getChannelData: (channel: number) => new Float32Array(1_600).fill(level(channel)) }
    })
    clock.now += 0.1
  }

  return { FakeAudioContext, getUserMedia, hear, processors, voiceAudible }
}

/** `seconds` of 24 kHz PCM16 silence, base64, as Gemini streams its audio. */
function geminiAudio(seconds: number): Record<string, unknown> {
  const bytes = new Uint8Array(24_000 * 2 * seconds)
  let binary = ''

  for (const byte of bytes) {
    binary += String.fromCharCode(byte)
  }

  return {
    serverContent: { modelTurn: { parts: [{ inlineData: { data: btoa(binary), mimeType: 'audio/pcm;rate=24000' } }] } }
  }
}

describe('Gemini Live talk-over', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    vi.stubGlobal('WebSocket', FakeWebSocket)
    installSessionApi()
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
    Reflect.deleteProperty(window, 'hermesDesktop')
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
  })

  /** A live call whose voice has played `echo` into the uncancelled twin for 2.5 s. */
  async function talkingVoice(echo: number) {
    const rig = audioRig()
    vi.stubGlobal('AudioContext', rig.FakeAudioContext)
    Object.defineProperty(window.navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: rig.getUserMedia }
    })
    const { handlers, session, ws } = await startLiveSession()
    // Gemini's own capture, then the twin the talk-over tap reads.
    await vi.waitFor(() => expect(rig.processors).toHaveLength(2))
    vi.useFakeTimers()
    ws.receive(geminiAudio(8))

    for (let frame = 0; frame < 25; frame += 1) {
      rig.hear(0, echo)
    }

    return { handlers, rig, session, ws }
  }

  it('over headphones the voice goes quiet ~200 ms into talk-over, and comes back after a cough', async () => {
    const { rig, session } = await talkingVoice(0)

    // The canceller holds the user's first words down; the twin hears them.
    rig.hear(0, 0.2)
    expect(rig.voiceAudible()).toBe(true)
    rig.hear(0, 0.2)
    expect(rig.voiceAudible()).toBe(false)

    // No `interrupted` follows (a cough): the voice is heard again.
    rig.hear(0, 0)
    vi.advanceTimersByTime(1_400)
    expect(rig.voiceAudible()).toBe(false)
    vi.advanceTimersByTime(200)
    expect(rig.voiceAudible()).toBe(true)
    session.close()
  })

  it('a result whose turn is complete but whose audio still plays stops when the request is replaced', async () => {
    const rig = audioRig()
    vi.stubGlobal('AudioContext', rig.FakeAudioContext)
    Object.defineProperty(window.navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: rig.getUserMedia }
    })
    const { handlers, session, ws } = await startLiveSession()
    await vi.waitFor(() => expect(rig.processors).toHaveLength(2))
    vi.useFakeTimers()
    const onSpeaking = handlers.onSpeakingChange

    session.speak('call-1', 'Lisbon will be warmest, Paris is at 8 degrees.')
    await vi.advanceTimersByTimeAsync(10)
    ws.receive(geminiAudio(8))
    ws.receive({ serverContent: { turnComplete: true } })
    onSpeaking.mockClear()

    session.dropQueuedSpeech()

    expect(onSpeaking).toHaveBeenCalledWith(false)
    session.close()
  })

  it("Gemini's interruption ends the silence: its next reply is heard", async () => {
    const { rig, session, ws } = await talkingVoice(0)

    rig.hear(0, 0.2)
    rig.hear(0, 0.2)
    expect(rig.voiceAudible()).toBe(false)
    ws.receive({ serverContent: { interrupted: true } })
    expect(rig.voiceAudible()).toBe(true)
    session.close()
  })

  it('over speakers the voice echo on the twin never silences it', async () => {
    const { rig, session } = await talkingVoice(0.1)

    for (let frame = 0; frame < 6; frame += 1) {
      rig.hear(0.2, 0.3)
    }

    expect(rig.voiceAudible()).toBe(true)
    session.close()
  })
})

describe('Gemini Live captions', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    vi.stubGlobal('WebSocket', FakeWebSocket)
    makeFakeMic()
    installSessionApi()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    Reflect.deleteProperty(window, 'hermesDesktop')
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
  })

  // Recorded live (lvf-s2-04): this chunk arrived beside Gemini's second ask_hermes call.
  it('tool-call text leaked into the output transcription never reaches a caption', async () => {
    const { handlers, session, ws } = await startLiveSession()
    const said = () =>
      handlers.onTranscript.mock.calls
        .map(([fragment]) => fragment)
        .filter(fragment => fragment.speaker === 'assistant')
        .map(fragment => fragment.text)
        .join('')

    ws.receive({ serverContent: { outputTranscription: { text: "I'll check the current weather " } } })
    ws.receive({ serverContent: { outputTranscription: { text: 'conditions in Tokyo for you.' } } })
    ws.receive({
      serverContent: {
        outputTranscription: { text: "\u09be\u09ac\u09be\u09a6call:ask_hermes{request:What's the weather" }
      }
    })
    ws.receive({ serverContent: { outputTranscription: { text: ' in Tokyo' } } })
    ws.receive({ serverContent: { outputTranscription: { text: ' right now?}' } } })
    ws.receive({ serverContent: { outputTranscription: { text: ' One moment.' } } })

    expect(said()).toBe("I'll check the current weather conditions in Tokyo for you. One moment.")
    session.close()
  })
})

describe('Gemini Live caption filter', () => {
  const said = (filter: GeminiCaptionFilter, chunks: Array<[string, boolean]>) =>
    chunks.map(([chunk, withAudio]) => filter.push(chunk, withAudio)).join('') + filter.end()

  it('a leak split before its brace never reaches a caption', () => {
    const filter = new GeminiCaptionFilter()

    expect(
      said(filter, [
        ['conditions in Tokyo for you.\u09be\u09ac\u09be\u09a6call', false],
        [':ask_hermes{request:What', false],
        ["'s the weather}", false],
        [' One moment.', true]
      ])
    ).toBe('conditions in Tokyo for you. One moment.')
  })

  it('a leak that never closes ends at the next chunk spoken with audio, or after 200 characters', () => {
    expect(
      said(new GeminiCaptionFilter(), [
        ["call:ask_hermes{request:What's the weather", false],
        [" I'll check that for you.", true]
      ])
    ).toBe(" I'll check that for you.")

    expect(
      said(new GeminiCaptionFilter(), [
        ['call:ask_hermes{request:', false],
        ['x'.repeat(210), false],
        [' Here it is.', false]
      ])
    ).toBe(' Here it is.')
  })

  it('a word that only looks like the start of a call is spoken, one chunk later', () => {
    expect(said(new GeminiCaptionFilter(), [['I will call', true], [' you back.', true]])).toBe('I will call you back.')
    expect(said(new GeminiCaptionFilter(), [['Give them a call', true]])).toBe('Give them a call')
  })
})

describe('Gemini Live captions across a reconnect', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    vi.stubGlobal('WebSocket', FakeWebSocket)
    makeFakeMic()
    installSessionApi()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    Reflect.deleteProperty(window, 'hermesDesktop')
    Reflect.deleteProperty(window.navigator, 'mediaDevices')
  })

  it('a connection dropped inside an unfinished leak does not hide the next reply', async () => {
    const { handlers, session, ws } = await startLiveSession()
    ws.receive({ serverContent: { outputTranscription: { text: "call:ask_hermes{request:What's the weather" } } })
    ws.drop()
    await vi.waitFor(() => expect(FakeWebSocket.instances.length).toBeGreaterThan(1))
    const next = FakeWebSocket.instances.at(-1)!
    next.openAndSetup()
    await vi.waitFor(() => expect(session.connected).toBe(true))
    next.receive({ serverContent: { outputTranscription: { text: 'Sorry, where were we?' } } })

    const assistant = handlers.onTranscript.mock.calls.map(([fragment]) => fragment).filter(f => f.speaker === 'assistant')
    expect(assistant.map(fragment => fragment.text).join('')).toBe('Sorry, where were we?')
    session.close()
  })
})

describe('Gemini Live audio helpers', () => {
  it('resamples linearly when input rate differs from 16 kHz', () => {
    const input = new Float32Array([0, 0.25, 0.5, 0.75, 1, 0.75, 0.5, 0.25])
    const down = resampleLinear(input, 32_000, 16_000)

    expect(down).toHaveLength(4)
    expect(down[0]).toBeCloseTo(0, 5)
    expect(down[1]).toBeCloseTo(0.5, 5)
    expect(down[2]).toBeCloseTo(1, 5)
    expect(down[3]).toBeCloseTo(0.5, 5)
  })

  it('converts clamped float32 samples into signed 16-bit PCM', () => {
    const pcm = float32ToPcm16(new Float32Array([-1.5, -1, 0, 1, 1.5]))

    expect(Array.from(pcm)).toEqual([-32768, -32768, 0, 32767, 32767])
  })
})

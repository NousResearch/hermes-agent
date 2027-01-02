// Issue #119089: a dead client PCM chain must land the ear in an honest off
// state with the reason visible — not a "listening" toggle that can never fire.
// Phase 3 (#131518): the same capture chain now carries the first-utterance
// handoff — one offer per wake, pinned to the transport that armed the ear,
// single-use, and never re-minted after consumption.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

type CaptureOptions = {
  frameLength?: number
  onError?: (error: Error) => void
  onFrame?: (frame: Int16Array) => void
  request: (method: string, params?: Record<string, unknown>) => Promise<unknown>
}

const capture = vi.hoisted(() => ({
  calls: [] as CaptureOptions[],
  options: null as CaptureOptions | null,
  pauseFeed: vi.fn(),
  stop: vi.fn()
}))

vi.mock('@/lib/wake-client-capture', async () => ({
  ...(await vi.importActual<Record<string, unknown>>('@/lib/wake-client-capture')),
  startClientWakeCapture: vi.fn(async (options: CaptureOptions) => {
    capture.options = options
    capture.calls.push(options)

    return { active: true, feedRoundTripMs: () => 0, pauseFeed: capture.pauseFeed, stop: capture.stop }
  })
}))

// `onScreen` is the socket the agent on screen routes to right now; `release` drops a route hold.
const sockets = vi.hoisted(() => ({
  connectionId: null as null | string,
  onPrimary: true,
  onScreen: null as unknown,
  profile: 'work',
  release: vi.fn()
}))

vi.mock('@/store/gateway', () => ({
  $gateway: { get: () => sockets.onScreen },
  activeGatewayRoute: () => ({ connectionId: sockets.connectionId, profile: sockets.profile }),
  ensureActiveGatewayOpen: async () => sockets.onScreen,
  isActivePrimary: () => sockets.onPrimary,
  retainGatewayForAgent: vi.fn(async () => sockets.release)
}))

import { startClientWakeCapture, WakeFeedError } from '@/lib/wake-client-capture'
import { retainGatewayForAgent } from '@/store/gateway'

import {
  $wakeWord,
  applyWakeStartResult,
  applyWakeStatus,
  armWakeWord,
  cancelWakeUtteranceOffer,
  offerWakeUtterance,
  pauseWakeWord,
  peekWakeUtteranceOffer,
  releaseWakeForConnectionSwitch,
  releaseWakeUtteranceOffer,
  resetWakeWordState,
  resumeWakeAfterVoice,
  stopClientCapture,
  takeWakeUtteranceOffer,
  toggleWakeWord,
  wakeListenerConnectionId,
  wakeUtteranceHandoffPhase,
  wakeWordProblem,
  wakeWordUnheard
} from './wake-word'

const flush = () => new Promise<void>(resolve => setTimeout(resolve, 0))

beforeEach(() => {
  capture.calls = []
  capture.options = null
  capture.pauseFeed.mockClear()
  capture.stop.mockClear()
  resetWakeWordState()
})

describe('client capture failure surfacing (issue #119089)', () => {
  it('lands the ear off with the reason when the PCM chain dies after arming', async () => {
    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await flush()

    expect($wakeWord.get()).toMatchObject({ listening: true, notice: '' })
    expect(capture.options?.onError).toBeTypeOf('function')

    capture.options?.onError?.(new Error('client wake capture hears only silence'))

    expect(capture.stop).toHaveBeenCalled()
    expect($wakeWord.get()).toMatchObject({
      listening: false,
      notice: 'client wake capture hears only silence'
    })
  })
})

describe('an armed but failing engine (#127034)', () => {
  it('keeps the backend hint on a listening ear whose engine fails every frame', () => {
    const hint = 'The wake engine fails on every frame, so the phrase cannot be detected: RuntimeError: boom'

    applyWakeStatus({ available: true, enabled: true, engine_error: 'RuntimeError: boom', hint, listening: true })

    expect($wakeWord.get()).toMatchObject({ listening: true, notice: hint })
    // What the Portal wake menus show.
    expect(wakeWordProblem($wakeWord.get())).toBe(hint)

    // The engine scores again: the listening ear shows no problem.
    applyWakeStatus({ available: true, enabled: true, hint: '', listening: true })
    expect(wakeWordProblem($wakeWord.get())).toBe('')
  })
})

describe('the off reason wins over the unheard list', () => {
  const taken = [{ phrase: 'hey work', profile: 'work', reason: 'taken_by', taken_by: 'x' }]

  it('a mic denial after a start that carried unheard phrases shows the denial', async () => {
    vi.mocked(startClientWakeCapture).mockImplementationOnce(async () => {
      throw new Error('Permission denied')
    })

    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true, unheard: taken })
    await flush()

    const state = $wakeWord.get()
    expect(state.listening).toBe(false)
    expect(wakeWordUnheard(state)).toEqual([])
    expect(wakeWordProblem(state)).toBe('Permission denied')
  })

  it('an owned status after an unheard start shows its own reason', () => {
    applyWakeStartResult({ capture: 'local', phrase: 'hey hermes', started: true, unheard: taken })
    applyWakeStatus({ available: true, enabled: true, listening: false, reason: 'owned' } as never)

    const state = $wakeWord.get()
    expect(wakeWordUnheard(state)).toEqual([])
    expect(wakeWordProblem(state)).toBe('another surface owns the listener')
  })

  it('the no-phrase refusal keeps its list through a plain status, and never shows a raw code', () => {
    applyWakeStartResult({ reason: 'unheard', started: false, unheard: taken })
    applyWakeStatus({ available: true, enabled: true, listening: false, phrase: 'hey hermes' })

    const state = $wakeWord.get()
    expect(wakeWordUnheard(state)).toEqual(taken)
    expect(wakeWordProblem(state)).toBe('no wake phrase can be heard')
  })
})

describe('one socket per arm', () => {
  const fakeSocket = () => {
    const handlers = new Set<(state: string) => void>()
    const socket = {
      connectionState: 'open',
      onState: (handler: (state: string) => void) => {
        handlers.add(handler)
        handler(socket.connectionState)

        return () => handlers.delete(handler)
      },
      request: vi.fn(async (method: string) =>
        method === 'wake.status'
          ? { available: true, enabled: true, listening: false }
          : method === 'wake.start'
            ? { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }
            : { fed: true, paused: true, stopped: true }
      ),
      setState: (state: string) => {
        socket.connectionState = state
        handlers.forEach(handler => handler(state))
      }
    }

    return socket
  }

  const methods = (socket: ReturnType<typeof fakeSocket>) => socket.request.mock.calls.map(([method]) => method)

  beforeEach(() => {
    sockets.connectionId = null
    sockets.onPrimary = true
    sockets.release.mockClear()
  })

  it('feeds, pauses and stops over the socket that armed it after the agent on screen moves', async () => {
    // The backend leases the listener to the transport that sent wake.start and refuses the
    // rest from any other: following the route to the new agent's socket left the ear deaf
    // and every re-toggle answered "another surface owns the listener".
    const armed = fakeSocket()
    const next = fakeSocket()
    sockets.onScreen = armed

    await armWakeWord()
    await flush()
    sockets.onScreen = next
    await capture.options?.request('wake.feed', { pcm: 'AAAA', sample_rate: 16000 })
    await pauseWakeWord()
    await toggleWakeWord()

    expect(methods(armed)).toEqual(['wake.status', 'wake.start', 'wake.feed', 'wake.pause', 'wake.stop'])
    expect(next.request).not.toHaveBeenCalled()
    // Stopped: the held route is let go, and the next start arms the agent on screen.
    expect(sockets.release).toHaveBeenCalledTimes(1)
    await toggleWakeWord()
    expect(methods(next)).toEqual(['wake.start'])
  })

  it.each(['success', 'refusal', 'rejection', 'new profile', 'new connection', 'same home'])(
    'settles a delayed toggle only on its issuing home: %s',
    async outcome => {
      const armed = fakeSocket()
      const next = fakeSocket()
      sockets.onScreen = armed
      let finish!: () => void
      const gate = new Promise<void>(resolve => (finish = resolve))
      armed.request.mockImplementationOnce(async () => {
        await gate
        if (outcome === 'rejection') {
          throw new Error('disconnected')
        }

        return { capture: 'client', frame_length: 1280, phrase: 'hey slow', reason: 'owned', started: outcome !== 'refusal' }
      })

      vi.useFakeTimers()
      try {
        const toggle = toggleWakeWord()
        await vi.advanceTimersByTimeAsync(120_001)
        await toggle
        expect($wakeWord.get()).toMatchObject({ listening: false, pending: false })
        expect($wakeWord.get().notice).toContain('try again')
        expect(sockets.release).toHaveBeenCalledTimes(1)
        if (outcome === 'new profile') {
          sockets.profile = 'other'
        } else if (outcome === 'new connection') {
          sockets.connectionId = 'other'
        } else if (outcome !== 'same home') {
          sockets.onScreen = next
          applyWakeStatus({ available: true, listening: false, phrase: 'hey next' })
        }
        const before = $wakeWord.get()
        finish()
        await vi.advanceTimersByTimeAsync(0)

        if (outcome === 'same home') {
          expect($wakeWord.get()).toMatchObject({ listening: true, phrase: 'hey slow', notice: '' })
          sockets.onScreen = next
          await capture.options?.request('wake.feed')
          await pauseWakeWord()
          await toggleWakeWord()
          expect(methods(armed)).toEqual(['wake.start', 'wake.feed', 'wake.pause', 'wake.stop'])
          expect(next.request).not.toHaveBeenCalled()
        } else {
          expect(next.request).not.toHaveBeenCalled()
          expect(capture.options).toBeNull()
          expect($wakeWord.get()).toEqual(before)
          if (outcome !== 'refusal' && outcome !== 'rejection') {
            expect(methods(armed)).toEqual(['wake.start', 'wake.stop'])
            expect(armed.request).toHaveBeenLastCalledWith('wake.stop', {})
          } else {
            expect(methods(armed)).toEqual(['wake.start'])
          }
        }
      } finally {
        sockets.profile = 'work'
        vi.useRealTimers()
      }
    }
  )

  it('settles a toggle whose home a passive arm released before it answered, so the next click runs', async () => {
    const armed = fakeSocket()
    const next = fakeSocket()
    sockets.onScreen = armed
    let finish!: (result: unknown) => void
    armed.request.mockImplementation((async (method: string) => {
      if (method === 'wake.start') {
        return new Promise(resolve => (finish = resolve))
      }

      return method === 'wake.status' ? { available: false, listening: false } : { stopped: true }
    }) as never)

    const toggle = toggleWakeWord()
    await flush()
    sockets.profile = 'other'
    sockets.onScreen = next
    await armWakeWord()
    expect(sockets.release).toHaveBeenCalledTimes(1)
    finish({ capture: 'client', frame_length: 1280, phrase: 'hey slow', started: true })
    await toggle

    try {
      expect($wakeWord.get().pending).toBe(false)
      expect(armed.request).toHaveBeenLastCalledWith('wake.stop', {})
      await toggleWakeWord()
      expect(methods(next)).toContain('wake.start')
    } finally {
      sockets.profile = 'work'
    }
  })

  it('compares the released listener with its socket, not the foreground at retry', async () => {
    const armed = fakeSocket()
    const next = fakeSocket()
    sockets.onScreen = armed
    await armWakeWord()
    await flush()
    capture.options?.onError?.(new WakeFeedError('feed refused', 'not_owner'))
    capture.options = null
    sockets.onScreen = next
    armed.request.mockClear()
    let finish!: (result: unknown) => void
    armed.request.mockImplementationOnce((() => new Promise(resolve => (finish = resolve))) as never)
    vi.useFakeTimers()
    try {
      const toggle = toggleWakeWord()
      await vi.advanceTimersByTimeAsync(120_001)
      await toggle
      finish({ capture: 'client', frame_length: 1280, started: true })
      await vi.advanceTimersByTimeAsync(0)
      expect(methods(armed)).toEqual(['wake.start', 'wake.stop'])
      expect(capture.options).toBeNull()
      expect(next.request).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('leaves a newer click pending when an older moved reply lands', async () => {
    const armed = fakeSocket()
    const next = fakeSocket()
    sockets.onScreen = armed
    let finish!: (result: unknown) => void
    armed.request.mockImplementationOnce((() => new Promise(resolve => (finish = resolve))) as never)
    next.request.mockImplementationOnce((() => new Promise(() => undefined)) as never)

    vi.useFakeTimers()
    try {
      const first = toggleWakeWord()
      await vi.advanceTimersByTimeAsync(120_001)
      await first
      expect($wakeWord.get().pending).toBe(false)
      sockets.onScreen = next
      void toggleWakeWord()
      await vi.advanceTimersByTimeAsync(0)
      expect($wakeWord.get().pending).toBe(true)
      finish({ capture: 'client', frame_length: 1280, phrase: 'hey slow', started: true })
      await vi.advanceTimersByTimeAsync(0)
      expect(armed.request).toHaveBeenLastCalledWith('wake.stop', {})
      expect($wakeWord.get().pending).toBe(true)
    } finally {
      vi.useRealTimers()
    }
  })

  it('applies a late success sent through an explicit requester when nothing moved', async () => {
    const requester = vi.fn(async (method: string) =>
      method === 'wake.start'
        ? new Promise(resolve =>
            setTimeout(() => resolve({ capture: 'client', frame_length: 1280, phrase: 'hey slow', started: true }), 130_000)
          )
        : { stopped: true }
    )

    vi.useFakeTimers()
    try {
      const toggle = toggleWakeWord(requester as never)
      await vi.advanceTimersByTimeAsync(130_001)
      await toggle
      expect($wakeWord.get()).toMatchObject({ listening: true, phrase: 'hey slow' })
      expect(requester.mock.calls.map(([method]) => method)).toEqual(['wake.start'])
    } finally {
      vi.useRealTimers()
    }
  })

  it('re-arms on its own socket when that socket reconnects', async () => {
    // The backend drops the listener with the old connection; the foreground may be another
    // agent whose socket never blinked, so nothing else would re-arm it.
    const armed = fakeSocket()
    sockets.onScreen = armed

    await armWakeWord()
    await flush()
    sockets.onScreen = fakeSocket()
    armed.setState('closed')
    armed.setState('open')
    await flush()

    expect(methods(armed)).toEqual(['wake.status', 'wake.start', 'wake.status', 'wake.start'])
  })

  it('holds no backend when nothing armed, so a later start lands on the agent on screen', async () => {
    const unarmed = fakeSocket()
    unarmed.request.mockResolvedValueOnce({ available: false, enabled: false, listening: false })
    const next = fakeSocket()
    sockets.onScreen = unarmed

    await armWakeWord()
    sockets.onScreen = next
    await toggleWakeWord()

    expect(sockets.release).toHaveBeenCalledTimes(1)
    expect(methods(unarmed)).toEqual(['wake.status'])
    expect(methods(next)).toEqual(['wake.start'])
  })
})

describe('a client mic failure holds the ear off (#145749)', () => {
  const fakeSocket = () => {
    const handlers = new Set<(state: string) => void>()

    const socket = {
      connectionState: 'open',
      onState: (handler: (state: string) => void) => {
        handlers.add(handler)
        handler(socket.connectionState)

        return () => handlers.delete(handler)
      },
      request: vi.fn(async (method: string, _params?: Record<string, unknown>) =>
        method === 'wake.status'
          ? { available: true, capture: 'client', enabled: true, listening: false }
          : method === 'wake.start'
            ? { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }
            : { resumed: false, stopped: true }
      ),
      setState: (state: string) => {
        socket.connectionState = state
        handlers.forEach(handler => handler(state))
      }
    }

    return socket
  }

  const calls = (socket: ReturnType<typeof fakeSocket>) => socket.request.mock.calls.map(([m, p]) => [m, p ?? {}])

  beforeEach(() => {
    sockets.connectionId = null
    sockets.onPrimary = true
  })

  it('no passive arm re-opens a failed mic; only the toggle does', async () => {
    const socket = fakeSocket()
    sockets.onScreen = socket

    await armWakeWord()
    await flush()
    capture.options?.onError?.(new Error('microphone track ended during client wake capture'))
    await flush()

    // Released without persisting: the saved wake_word.enabled stays the user's.
    expect(calls(socket).at(-1)).toEqual(['wake.stop', {}])
    socket.request.mockClear()

    // Every passive trigger: the gateway-open effect, a reconnect of that socket, a voice turn ending.
    await armWakeWord()
    socket.setState('closed')
    socket.setState('open')
    await resumeWakeAfterVoice(socket.request as never)
    await flush()

    expect(socket.request).not.toHaveBeenCalled()
    expect($wakeWord.get()).toMatchObject({
      listening: false,
      notice: 'microphone track ended during client wake capture'
    })

    // The user turns it on again: that gesture arms, and capture opens.
    vi.mocked(startClientWakeCapture).mockClear()
    await toggleWakeWord()
    await flush()

    expect(calls(socket).map(([m]) => m)).toEqual(['wake.start'])
    expect(startClientWakeCapture).toHaveBeenCalledTimes(1)
    expect($wakeWord.get().listening).toBe(true)
  })

  it('an arm already waiting on its reply when the mic fails does not re-open it', async () => {
    const socket = fakeSocket()
    sockets.onScreen = socket

    await armWakeWord()
    await flush()

    // A second arm (a reconnect racing the gateway-open effect) is waiting on wake.status...
    let answer: (value: unknown) => void = () => undefined
    socket.request.mockImplementationOnce(() => new Promise(resolve => (answer = resolve)) as never)
    const late = armWakeWord()
    await flush()

    // ...when the mic fails. Its reply lands afterwards.
    capture.options?.onError?.(new Error('microphone track ended during client wake capture'))
    socket.request.mockClear()
    vi.mocked(startClientWakeCapture).mockClear()
    answer({ available: true, capture: 'client', enabled: true, listening: false })
    await late
    await flush()

    expect(calls(socket).map(([m]) => m)).not.toContain('wake.start')
    expect(startClientWakeCapture).not.toHaveBeenCalled()
    expect($wakeWord.get()).toMatchObject({
      listening: false,
      notice: 'microphone track ended during client wake capture'
    })
  })

  it("a late passive start's cleanup does not stop the listener the user turned back on", async () => {
    const socket = fakeSocket()
    sockets.onScreen = socket

    await armWakeWord()
    await flush()

    // A passive re-arm is waiting on its wake.start reply when the mic fails...
    let started: (value: unknown) => void = () => undefined
    socket.request
      .mockImplementationOnce(async () => ({ available: true, capture: 'client', enabled: true, listening: false }))
      .mockImplementationOnce(() => new Promise(resolve => (started = resolve)) as never)
    const late = armWakeWord()
    await flush()
    capture.options?.onError?.(new Error('microphone track ended during client wake capture'))

    // ...and the user turns the ear on again before that reply lands.
    await toggleWakeWord()
    await flush()
    socket.request.mockClear()
    started({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await late
    await flush()

    expect(calls(socket).map(([m]) => m)).not.toContain('wake.stop')
    expect($wakeWord.get().listening).toBe(true)
  })
})

describe('a lost link is not a dead mic (#145749 review)', () => {
  const linkSocket = () => {
    const handlers = new Set<(state: string) => void>()

    const socket = {
      connectionState: 'open',
      onState: (handler: (state: string) => void) => {
        handlers.add(handler)
        handler(socket.connectionState)

        return () => handlers.delete(handler)
      },
      request: vi.fn(async (method: string, _params?: Record<string, unknown>) => {
        if (socket.connectionState !== 'open') {
          throw new Error('socket is not open')
        }

        return method === 'wake.status'
          ? { available: true, capture: 'client', enabled: true, listening: false }
          : method === 'wake.start'
            ? { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }
            : { fed: true, stopped: true }
      }),
      setState: (state: string) => {
        socket.connectionState = state
        handlers.forEach(handler => handler(state))
      }
    }

    return socket
  }

  const refused = (reason: null | string = null) =>
    new WakeFeedError('client wake capture deaf: wake.feed refused 5 consecutive frames — re-toggle the ear to re-arm', reason)

  beforeEach(() => {
    sockets.connectionId = null
    sockets.onPrimary = true
  })

  it('a backend restart stops the capture, and the reconnect re-arms it', async () => {
    const socket = linkSocket()
    sockets.onScreen = socket
    await armWakeWord()
    await flush()
    capture.stop.mockClear()

    // hermes update / sleep / a Wi-Fi blip: the socket drops. Capture stops with it, and a
    // watchdog trip from the feeds that were already rejected changes nothing.
    socket.setState('closed')
    expect(capture.stop).toHaveBeenCalled()
    capture.options?.onError?.(refused())
    socket.request.mockClear()
    socket.setState('open')
    await flush()
    await armWakeWord() // the gateway-open effect too
    await flush()

    expect(socket.request.mock.calls.map(([m]) => m)).toContain('wake.start')
    expect($wakeWord.get().listening).toBe(true)
  })

  it('feeds refused on an open socket stop the capture without holding the ear off', async () => {
    const socket = linkSocket()
    sockets.onScreen = socket
    await armWakeWord()
    await flush()

    capture.options?.onError?.(refused())
    expect($wakeWord.get().listening).toBe(false)
    socket.request.mockClear()
    await armWakeWord()
    await flush()

    expect(socket.request.mock.calls.map(([m]) => m)).toEqual(['wake.status', 'wake.start'])
  })

  it('failing feeds on an open socket release this ear\'s detector; a not_owner refusal leaves the owner\'s alone', async () => {
    const socket = linkSocket()
    sockets.onScreen = socket
    await armWakeWord()
    await flush()

    // feed_audio raising (5026) or a hung backend timing out: still our lease, so stop it.
    socket.request.mockClear()
    capture.options?.onError?.(refused())
    await flush()
    expect(socket.request.mock.calls).toEqual([['wake.stop', {}]])

    // Another surface owns the listener: leave it running.
    await armWakeWord()
    await flush()
    socket.request.mockClear()
    capture.options?.onError?.(refused('not_owner'))
    await flush()
    expect(socket.request).not.toHaveBeenCalled()
  })

  it('`/wake on` after a mic failure lifts the hold, so the next voice turn re-arms', async () => {
    const request = vi.fn(async (method: string, _params?: Record<string, unknown>) =>
      method === 'wake.status'
        ? { available: true, capture: 'client', enabled: true, frame_length: 1280, listening: true }
        : method === 'wake.start'
          ? { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }
          : { fed: true, resumed: true, stopped: true }
    )

    sockets.onScreen = { connectionState: 'open', onState: (h: (s: string) => void) => (h('open'), () => undefined), request }
    await armWakeWord()
    await flush()
    capture.options?.onError?.(new Error('microphone track ended during client wake capture'))
    await flush()

    // slash.ts `/wake on`: wake.start persist:true, then applyWakeStartResult.
    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await flush()
    // "hey hermes" fires (client PCM stops), the voice turn ends.
    stopClientCapture()
    vi.mocked(startClientWakeCapture).mockClear()
    await resumeWakeAfterVoice()
    await flush()

    expect(startClientWakeCapture).toHaveBeenCalledTimes(1)
    expect($wakeWord.get().listening).toBe(true)
  })
})

describe('connection switch', () => {
  beforeEach(() => {
    sockets.onPrimary = true
    sockets.release.mockClear()
  })

  it("stops the outgoing backend's ear and re-homes the next arm on the new connection", async () => {
    // A primary-connection switch kept the old backend listening: its "hey hermes" then opened
    // the new connection's same-named agent.
    const ask = (socket: { request: ReturnType<typeof vi.fn> }) => socket.request.mock.calls.map(([m, p]) => [m, p])

    const socket = () => ({
      connectionState: 'open',
      onState: (handler: (state: string) => void) => (handler('open'), () => undefined),
      request: vi.fn(async (method: string) =>
        method === 'wake.status'
          ? { available: true, enabled: true, listening: false }
          : { capture: 'local', phrase: 'hey hermes', started: true, stopped: true }
      )
    })

    const outgoing = socket()
    const incoming = socket()
    sockets.connectionId = 'conn-a'
    sockets.onScreen = outgoing
    sockets.release.mockClear()

    await armWakeWord()
    expect(wakeListenerConnectionId()).toBe('conn-a')

    releaseWakeForConnectionSwitch()
    await flush()

    // Stopped without persisting "off", hold released, nothing armed until the new connection.
    expect(ask(outgoing).at(-1)).toEqual(['wake.stop', {}])
    expect(sockets.release).toHaveBeenCalledTimes(1)
    expect($wakeWord.get()).toMatchObject({ enabled: true, listening: false })
    expect(wakeListenerConnectionId()).toBeNull()

    sockets.connectionId = 'conn-b'
    sockets.onScreen = incoming
    await armWakeWord()

    expect(ask(incoming).map(([m]) => m)).toEqual(['wake.status', 'wake.start'])
    expect(wakeListenerConnectionId()).toBe('conn-b')
  })

  it('keeps a listener homed on a registered secondary the switch leaves running', async () => {
    // A connection apply closes the primary and the legacy profile pool only; a registered
    // remote backend stays connected, so its ear must not move.
    const remote = {
      connectionState: 'open',
      onState: (handler: (state: string) => void) => (handler('open'), () => undefined),
      request: vi.fn(async (method: string) =>
        method === 'wake.status'
          ? { available: true, enabled: true, listening: false }
          : { capture: 'local', phrase: 'hey hermes', started: true }
      )
    }
    sockets.connectionId = 'conn-b'
    sockets.onPrimary = false
    sockets.onScreen = remote

    await armWakeWord()
    releaseWakeForConnectionSwitch()
    await flush()

    expect(remote.request.mock.calls.map(([method]) => method)).toEqual(['wake.status', 'wake.start'])
    expect(sockets.release).not.toHaveBeenCalled()
    expect(wakeListenerConnectionId()).toBe('conn-b')
    expect($wakeWord.get()).toMatchObject({ listening: true })
  })

  it('does not start the old backend when the switch lands while wake.status is in flight', async () => {
    let answerStatus: (status: unknown) => void = () => undefined
    const outgoing = {
      connectionState: 'open',
      onState: (handler: (state: string) => void) => (handler('open'), () => undefined),
      request: vi.fn((method: string) =>
        method === 'wake.status'
          ? new Promise(resolve => (answerStatus = resolve))
          : Promise.resolve({ started: true, stopped: true })
      )
    }
    sockets.connectionId = 'conn-a'
    sockets.onScreen = outgoing

    const arming = armWakeWord()
    await flush()
    releaseWakeForConnectionSwitch()
    answerStatus({ available: true, enabled: true, listening: false })
    await arming

    expect(outgoing.request.mock.calls.map(([method]) => method)).toEqual(['wake.status', 'wake.stop'])
    expect($wakeWord.get()).toMatchObject({ listening: false })
  })

  it('a stale arm finishing late leaves the replacement arm its home', async () => {
    const pendingStatus = (answers: Array<(status: unknown) => void>) => ({
      connectionState: 'open',
      onState: (handler: (state: string) => void) => (handler('open'), () => undefined),
      request: vi.fn((method: string) =>
        method === 'wake.status'
          ? new Promise(resolve => answers.push(resolve))
          : Promise.resolve({ capture: 'local', phrase: 'hey hermes', started: true, stopped: true })
      )
    })
    const oldAnswers: Array<(status: unknown) => void> = []
    const newAnswers: Array<(status: unknown) => void> = []
    sockets.connectionId = 'conn-a'
    sockets.onScreen = pendingStatus(oldAnswers)
    const oldArm = armWakeWord()
    await flush()
    releaseWakeForConnectionSwitch()

    sockets.connectionId = 'conn-b'
    sockets.onScreen = pendingStatus(newAnswers)
    const newArm = armWakeWord()
    await flush()
    oldAnswers[0]?.({ available: true, enabled: true, listening: false })
    await oldArm

    expect(wakeListenerConnectionId()).toBe('conn-b')

    newAnswers[0]?.({ available: true, enabled: true, listening: false })
    await newArm

    expect($wakeWord.get()).toMatchObject({ listening: true })
    expect(wakeListenerConnectionId()).toBe('conn-b')
  })

  it("an old connection's mic failing late leaves the replacement listener alone", async () => {
    // getUserMedia was still pending when the switch landed; the new connection armed and opened
    // its own mic; then the old request failed. Its cleanup must not stop or unhome the new ear.
    let failOldMic: (error: Error) => void = () => undefined
    vi.mocked(startClientWakeCapture).mockImplementationOnce(
      () => new Promise((_resolve, reject) => (failOldMic = reject))
    )
    const socket = () => ({
      connectionState: 'open',
      onState: (handler: (state: string) => void) => (handler('open'), () => undefined),
      request: vi.fn(async (method: string) =>
        method === 'wake.status'
          ? { available: true, enabled: true, listening: false }
          : { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true, stopped: true }
      )
    })
    const outgoing = socket()
    const incoming = socket()
    sockets.connectionId = 'conn-a'
    sockets.onScreen = outgoing
    await armWakeWord()
    releaseWakeForConnectionSwitch()

    sockets.connectionId = 'conn-b'
    sockets.onScreen = incoming
    await armWakeWord()
    await flush()
    failOldMic(new Error('Requested device not found'))
    await flush()
    await flush()

    expect(incoming.request.mock.calls.map(([method]) => method)).toEqual(['wake.status', 'wake.start'])
    expect($wakeWord.get()).toMatchObject({ listening: true, notice: '' })
    expect(wakeListenerConnectionId()).toBe('conn-b')
  })

  it('drops an arm still dialing its route when the switch begins', async () => {
    // A late retain would restore the outgoing socket as home, and the next arm would reuse it.
    let finishDial: (release: () => void) => void = () => undefined
    vi.mocked(retainGatewayForAgent).mockImplementationOnce(
      () => new Promise<() => void>(resolve => (finishDial = resolve))
    )
    const outgoing = { connectionState: 'open', onState: vi.fn(), request: vi.fn() }
    sockets.connectionId = 'conn-a'
    sockets.onScreen = outgoing
    sockets.release.mockClear()

    const arming = armWakeWord()
    await flush()
    releaseWakeForConnectionSwitch()
    finishDial(sockets.release)
    await arming

    expect(sockets.release).toHaveBeenCalledTimes(1)
    expect(outgoing.request).not.toHaveBeenCalled()
    expect(outgoing.onState).not.toHaveBeenCalled()
    expect(wakeListenerConnectionId()).toBeNull()
  })
})

describe('one mic stream', () => {
  it('keeps one stream when two arms race to open it', async () => {
    // A reconnect re-arm and a foreground re-open can both start the capture; the stream that
    // opens after a newer start must close, or it keeps feeding past stop and voice.
    const opened: { active: boolean; pauseFeed: ReturnType<typeof vi.fn>; stop: ReturnType<typeof vi.fn> }[] = []
    const gates: (() => void)[] = []

    const racing = async () => {
      const handle = { active: true, feedRoundTripMs: () => 0, pauseFeed: vi.fn(), stop: vi.fn() }
      opened.push(handle)
      await new Promise<void>(resolve => gates.push(resolve))

      return handle
    }

    vi.mocked(startClientWakeCapture).mockImplementationOnce(racing).mockImplementationOnce(racing)
    const started = { capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true }

    applyWakeStartResult(started)
    applyWakeStartResult(started)
    await flush()
    gates.forEach(open => open())
    await flush()

    expect(opened).toHaveLength(2)
    expect(opened[0]?.stop).toHaveBeenCalled()
    expect(opened[1]?.stop).not.toHaveBeenCalled()
    stopClientCapture()
    expect(opened[1]?.stop).toHaveBeenCalled()
  })
})

describe('wake handoff offer orchestration (#131518)', () => {
  const fakeTransport = () => ({
    request: vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      if (method === 'wake.status') {
        // Config says the ear belongs OFF — a stale re-arm must respect it.
        return { available: true, enabled: false, listening: false, phrase: 'hey hermes' }
      }

      return { stopped: true, method, params }
    })
  })

  afterEach(() => {
    sockets.onScreen = null
  })

  const arm = async (transport = fakeTransport()) => {
    sockets.onScreen = transport as never
    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await flush()

    return transport
  }

  it('mints one offer per wake and never re-mints a consumed lease', async () => {
    await arm()

    const offer = offerWakeUtterance()

    expect(offer).not.toBeNull()
    // Duplicate wake events share the SAME offer (same generation) instead of
    // minting a second lease over the same retained PCM.
    expect(offerWakeUtterance()).toBe(offer)
    expect(peekWakeUtteranceOffer()).toBe(offer)
    // Pauses detector feeding WITHOUT stopping the capture chain — the lease
    // needs the same mic to keep producing the first utterance's samples.
    expect(capture.pauseFeed).toHaveBeenCalledOnce()

    expect(takeWakeUtteranceOffer()).toBe(offer)
    // Consumed: peek and take are dry, and the same lease is never offered
    // again — the voice conversation owns it now.
    expect(peekWakeUtteranceOffer()).toBeNull()
    expect(takeWakeUtteranceOffer()).toBeNull()
    expect(offerWakeUtterance()).toBeNull()
  })

  it('pins the wake to the transport that armed the ear, not ambient $gateway', async () => {
    const armTransport = fakeTransport()
    await arm(armTransport)

    const offer = offerWakeUtterance()
    expect(offer).not.toBeNull()

    // The socket moves (profile swap / reconnect) after the wake.
    const other = fakeTransport()
    sockets.onScreen = other as never

    await offer?.request('wake.resume', {})

    expect(armTransport.request).toHaveBeenCalledWith('wake.resume', {})
    expect(other.request).not.toHaveBeenCalled()
  })

  it('re-arms an expired unconsumed offer on the owning transport and respects wake-off', async () => {
    vi.useFakeTimers()
    const armTransport = fakeTransport()
    sockets.onScreen = armTransport as never
    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await vi.advanceTimersByTimeAsync(0)

    const offer = offerWakeUtterance()
    expect(offer).not.toBeNull()

    const other = fakeTransport()
    sockets.onScreen = other as never

    // Nobody consumed the offer — the TTL releases it and the orphaned
    // handoff re-arms the ear through the transport that armed it.
    await vi.advanceTimersByTimeAsync(11_000)
    await vi.advanceTimersByTimeAsync(0)

    expect(capture.stop).toHaveBeenCalled()
    expect(armTransport.request).toHaveBeenCalledWith('wake.resume', {})
    // The reconcile ran, saw enabled:false — the stale re-arm must NOT
    // restart the listener over an explicit wake-off.
    expect(armTransport.request).toHaveBeenCalledWith('wake.status', expect.anything())
    expect(armTransport.request.mock.calls.some(([method]) => method === 'wake.start')).toBe(false)
    expect(other.request).not.toHaveBeenCalled()
    expect($wakeWord.get().listening).toBe(false)
  })

  it('cancelling an offer releases the lease and leaves re-arm to the caller', async () => {
    const armTransport = fakeTransport()
    await arm(armTransport)

    const offer = offerWakeUtterance()
    expect(offer).not.toBeNull()

    cancelWakeUtteranceOffer()

    expect(offer?.lease.state).toBe('cancelled')
    expect(capture.stop).toHaveBeenCalled()
    // An explicit start owns re-arm — the offer release itself must not fire
    // wake.resume (it was handled, not orphaned).
    expect(armTransport.request).not.toHaveBeenCalledWith('wake.resume', {})
  })

  it('retires the previous capture on re-arm and its stale onError cannot kill the replacement', async () => {
    await arm()
    expect(capture.calls).toHaveLength(1)

    applyWakeStartResult({ capture: 'client', frame_length: 1280, phrase: 'hey hermes', started: true })
    await flush()

    // The first capture was retired exactly once; one live chain remains.
    expect(capture.calls).toHaveLength(2)
    expect(capture.stop).toHaveBeenCalledTimes(1)

    // A late error from the RETIRED capture must not kill its replacement.
    capture.calls[0]?.onError?.(new Error('stale failure from a dead chain'))

    expect(capture.stop).toHaveBeenCalledTimes(1)
    expect($wakeWord.get()).toMatchObject({ listening: true, notice: '' })
  })

  it('reports absent/offered/claimed/recording handoff phases for duplicate detection', async () => {
    expect(wakeUtteranceHandoffPhase()).toBe('absent')
    await arm()
    expect(wakeUtteranceHandoffPhase()).toBe('absent')

    const offer = offerWakeUtterance()
    expect(offer).not.toBeNull()
    expect(wakeUtteranceHandoffPhase()).toBe('offered')

    expect(takeWakeUtteranceOffer()).toBe(offer)
    expect(wakeUtteranceHandoffPhase()).toBe('claimed')

    expect(offer!.lease.begin()).not.toBeNull()
    expect(wakeUtteranceHandoffPhase()).toBe('recording')

    offer!.lease.finish()
    expect(wakeUtteranceHandoffPhase()).toBe('absent')
  })

  it('carries the wake route as the offer owner and resolves its scope key', async () => {
    await arm()

    const offer = offerWakeUtterance({ connectionId: 'conn-b', profile: 'Work ' })
    expect(offer).toMatchObject({ connectionId: 'conn-b', ownerKey: 'conn:conn-b::Work', profile: 'Work' })
  })

  it('releases a pending offer and re-arms the ear on the owning transport', async () => {
    const armTransport = fakeTransport()
    await arm(armTransport)
    const offer = offerWakeUtterance()

    expect(offer).not.toBeNull()
    expect(releaseWakeUtteranceOffer()).toBe(true)

    expect(offer?.lease.state).toBe('cancelled')
    expect(capture.stop).toHaveBeenCalled()
    await flush()
    await flush()

    expect(armTransport.request).toHaveBeenCalledWith('wake.resume', {})
    expect(armTransport.request).toHaveBeenCalledWith('wake.status', expect.anything())
    expect(armTransport.request.mock.calls.some(([method]) => method === 'wake.start')).toBe(false)
    expect(releaseWakeUtteranceOffer()).toBe(false)
  })
})

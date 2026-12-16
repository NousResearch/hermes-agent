// Local capture controller over synthetic media: no device and no
// MediaRecorder is ever opened. Late grants and late recorder events are
// driven by hand to prove a discarded take can never come back.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deriveMeetingAudioReadiness, type MeetingAudioReadiness } from './audio-readiness'
import { syntheticStream } from './audio-readiness-test-media'
import {
  type CaptureLifecycle,
  createLocalCaptureController,
  type LocalCaptureOptions,
  type RecorderLike
} from './local-capture'

type Listener = (event: { data?: Blob }) => void

function syntheticRecorder() {
  const listeners: Record<string, Listener[]> = {}

  const recorder = {
    state: 'inactive' as RecorderLike['state'],
    mimeType: 'audio/webm',
    start: vi.fn(() => {
      recorder.state = 'recording'
    }),
    pause: vi.fn(() => {
      recorder.state = 'paused'
    }),
    resume: vi.fn(() => {
      recorder.state = 'recording'
    }),
    // Like the real one: stop is async; the test flushes the final chunk + `stop`.
    stop: vi.fn(() => {
      recorder.state = 'inactive'
    }),
    addEventListener: (type: string, listener: Listener) => {
      ;(listeners[type] ??= []).push(listener)
    },
    fire: (type: 'dataavailable' | 'stop' | 'error', data?: Blob) => {
      for (const listener of listeners[type] ?? []) {
        listener({ data })
      }
    },
    chunk: (bytes: number) => recorder.fire('dataavailable', new Blob([new Uint8Array(bytes)]))
  }

  return recorder
}

function harness(overrides: Partial<LocalCaptureOptions> = {}) {
  const { stream, track } = syntheticStream()
  ;(stream as unknown as { getVideoTracks: () => unknown[] }).getVideoTracks = () => []
  const recorders: ReturnType<typeof syntheticRecorder>[] = []
  let resolveGrant: ((stream: MediaStream) => void) | null = null
  let rejectGrant: ((error: unknown) => void) | null = null
  let hidden: (() => void) | null = null
  const unsubscribeHidden = vi.fn()
  const urls = { created: [] as string[], revoked: [] as string[] }

  const lifecycle: CaptureLifecycle = {
    onHidden: listener => {
      hidden = listener

      return unsubscribeHidden
    }
  }

  const getUserMedia = vi.fn(
    () =>
      new Promise<MediaStream>((resolve, reject) => {
        resolveGrant = resolve
        rejectGrant = reject
      })
  )

  const controller = createLocalCaptureController({
    lifecycle,
    tickMs: 100,
    media: {
      getUserMedia,
      createRecorder: () => {
        const recorder = syntheticRecorder()
        recorders.push(recorder)

        return recorder
      },
      createObjectURL: () => {
        const url = `blob:local/${urls.created.length}`
        urls.created.push(url)

        return url
      },
      revokeObjectURL: url => urls.revoked.push(url)
    },
    ...overrides
  })

  return {
    controller,
    stream,
    track,
    recorders,
    urls,
    getUserMedia,
    unsubscribeHidden,
    hide: () => hidden?.(),
    grant: (s: MediaStream = stream) => resolveGrant?.(s),
    deny: (name: string) => rejectGrant?.(Object.assign(new Error(name), { name })),
    get recorder() {
      return recorders[recorders.length - 1]!
    }
  }
}

const ready: MeetingAudioReadiness = deriveMeetingAudioReadiness({
  mode: 'in-person',
  mic: { state: 'heard', peak: 0.2 },
  micOnlyConfirmed: true
})

async function recording(h: ReturnType<typeof harness>) {
  const started = h.controller.start({ readiness: ready, consent: true })
  h.grant()
  const result = await started
  expect(result.ok).toBe(true)

  return result
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('local capture controller', () => {
  it('never touches the mic without consent and verified mic-only readiness', async () => {
    const h = harness()

    const noConsent = await h.controller.start({ readiness: ready, consent: false })
    const online = await h.controller.start({
      readiness: deriveMeetingAudioReadiness({
        mode: 'online',
        mic: { state: 'heard', peak: 1 },
        micOnlyConfirmed: true
      }),
      consent: true
    })
    const unconfirmed = await h.controller.start({
      readiness: deriveMeetingAudioReadiness({
        mode: 'in-person',
        mic: { state: 'heard', peak: 1 },
        micOnlyConfirmed: false
      }),
      consent: true
    })

    expect([noConsent.error, online.error, unconfirmed.error]).toEqual(['consent-required', 'not-ready', 'not-ready'])
    expect(h.getUserMedia).not.toHaveBeenCalled()
    expect(h.recorders).toHaveLength(0)
  })

  it('records bounded chunks, pauses, resumes only explicitly, stops into local playback, discard revokes', async () => {
    const h = harness()
    await recording(h)

    expect(h.getUserMedia).toHaveBeenCalledWith({ audio: true, video: false })
    expect(h.recorder.start).toHaveBeenCalledWith(1000)
    h.recorder.chunk(100)
    vi.advanceTimersByTime(1000)
    h.controller.pause()
    vi.advanceTimersByTime(5000)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'paused', elapsedMs: 1000, chunks: 1, bytes: 100 })
    // Hidden-then-shown or time passing never resumes on its own.
    expect(h.recorder.resume).not.toHaveBeenCalled()

    h.controller.resume()
    vi.advanceTimersByTime(500)
    h.controller.stop()
    expect(h.track.stop).toHaveBeenCalled()
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'stopping', stopReason: 'user', elapsedMs: 1500 })
    h.recorder.chunk(50)
    h.recorder.fire('stop')

    expect(h.controller.getSnapshot()).toMatchObject({ status: 'stopped', bytes: 150, playbackUrl: 'blob:local/0' })
    // A take must be discarded before a new start.
    expect((await h.controller.start({ readiness: ready, consent: true })).error).toBe('unsaved-take')

    h.controller.discard()
    expect(h.urls.revoked).toEqual(['blob:local/0'])
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'idle', bytes: 0, chunks: 0, playbackUrl: null })
  })

  it('drops late callbacks after discard: grant, chunks, recorder stop', async () => {
    const h = harness()
    const pending = h.controller.start({ readiness: ready, consent: true })
    h.controller.discard()
    h.grant()
    await pending
    // Late grant after discard: tracks stopped, no recorder ever created.
    expect(h.track.stop).toHaveBeenCalled()
    expect(h.recorders).toHaveLength(0)

    const h2 = harness()
    await recording(h2)
    h2.recorder.chunk(10)
    h2.controller.discard()
    h2.recorder.chunk(99)
    h2.recorder.fire('stop')
    h2.recorder.fire('error')

    expect(h2.urls.created).toEqual([])
    expect(h2.controller.getSnapshot()).toMatchObject({ status: 'idle', bytes: 0, chunks: 0, playbackUrl: null })

    // Discard while stopping: the final flush cannot mint a URL.
    const h3 = harness()
    await recording(h3)
    h3.recorder.chunk(10)
    h3.controller.stop()
    h3.controller.discard()
    h3.recorder.chunk(10)
    h3.recorder.fire('stop')
    expect(h3.urls.created).toEqual([])
    expect(h3.controller.getSnapshot().status).toBe('idle')

    // A chunk after the take sealed does not grow it.
    const h4 = harness()
    await recording(h4)
    h4.recorder.chunk(10)
    h4.controller.stop()
    h4.recorder.fire('stop')
    h4.recorder.chunk(500)
    expect(h4.controller.getSnapshot()).toMatchObject({ status: 'stopped', bytes: 10 })
  })

  it('stops on hide, device end, owner change and disconnect; no retries after denial', async () => {
    const stops: string[] = []

    const triggers: ((h: ReturnType<typeof harness>) => void)[] = [
      h => h.hide(),
      h => h.track.end(),
      h => h.controller.setOwner('session-b'),
      h => h.controller.stop('disconnect')
    ]

    for (const trigger of triggers) {
      const h = harness()
      h.controller.setOwner('session-a')
      await recording(h)
      h.recorder.chunk(10)
      trigger(h)
      h.recorder.fire('stop')
      stops.push(String(h.controller.getSnapshot().stopReason))
      expect(h.controller.getSnapshot().status).toBe('stopped')
    }

    expect(stops).toEqual(['hidden', 'device-ended', 'owner-changed', 'disconnect'])

    const denied = harness()
    const pending = denied.controller.start({ readiness: ready, consent: true })
    denied.deny('NotAllowedError')
    expect((await pending).error).toBe('denied')
    vi.advanceTimersByTime(60_000)
    expect(denied.getUserMedia).toHaveBeenCalledTimes(1)
  })

  it('refuses a stream that is not mic-only and caps the in-memory buffer', async () => {
    const h = harness()
    const { stream: withVideo, track } = syntheticStream()
    ;(withVideo as unknown as { getVideoTracks: () => unknown[] }).getVideoTracks = () => [{}]
    const pending = h.controller.start({ readiness: ready, consent: true })
    h.grant(withVideo)
    expect((await pending).error).toBe('not-mic-only')
    expect(track.stop).toHaveBeenCalled()

    const capped = harness({ limits: { maxBytes: 250 } })
    await recording(capped)
    capped.recorder.chunk(200)
    capped.recorder.chunk(200)
    expect(capped.controller.getSnapshot()).toMatchObject({ status: 'stopping', stopReason: 'limit', bytes: 200 })
  })

  it('a recorder error keeps nothing: buffered and late audio are dropped, no playback is offered', async () => {
    const h = harness()
    await recording(h)
    h.recorder.chunk(100)
    h.recorder.fire('error')
    // The recorder's own final flush and `stop` after the error cannot revive the take.
    h.recorder.chunk(50)
    h.recorder.fire('stop')

    expect(h.track.stop).toHaveBeenCalled()
    expect(h.urls.created).toEqual([])
    expect(h.controller.getSnapshot()).toMatchObject({
      status: 'error',
      error: 'recorder-failed',
      stopReason: 'recorder-error',
      bytes: 0,
      chunks: 0,
      playbackUrl: null
    })
    // A fresh start is allowed again; nothing is waiting to be discarded.
    const again = h.controller.start({ readiness: ready, consent: true })
    expect(h.controller.getSnapshot().status).toBe('requesting')
    h.controller.discard()
    await again
  })

  it('dispose releases the mic, revokes playback and unsubscribes lifecycle', async () => {
    const h = harness()
    await recording(h)
    h.recorder.chunk(10)
    h.controller.stop()
    h.recorder.fire('stop')
    h.controller.dispose()
    expect(h.urls.revoked).toEqual(['blob:local/0'])
    expect(h.unsubscribeHidden).toHaveBeenCalled()
  })
})

describe('opt-in quiet watch', () => {
  const quiet = { warnAfterMs: 4_000, stopAfterMs: 6_000, threshold: 0.01 }

  function quietHarness(overrides: Partial<LocalCaptureOptions> = {}) {
    const meter = { level: 0 as number | null, read: vi.fn((): number | null => meter.level), close: vi.fn() }
    const meters: MediaStream[] = []
    const h = harness()
    // Reuse the harness media and add the level meter seam.
    const base = h
    const controller = createLocalCaptureController({
      ...overrides,
      lifecycle: { onHidden: () => () => undefined },
      tickMs: 100,
      media: {
        getUserMedia: base.getUserMedia,
        createRecorder: () => {
          const recorder = syntheticRecorder()
          base.recorders.push(recorder)

          return recorder
        },
        createObjectURL: () => 'blob:local/q',
        revokeObjectURL: () => undefined,
        createLevelMeter: stream => (meters.push(stream), meter)
      }
    })

    const start = async (config: typeof quiet | null = quiet) => {
      const pending = controller.start({ readiness: ready, consent: true, quiet: config })
      base.grant()
      expect((await pending).ok).toBe(true)
    }

    return { ...base, controller, meter, meters, start }
  }

  it('is off by default: no meter, no quiet state, silence never stops the take', async () => {
    const h = quietHarness()
    await h.start(null)
    vi.advanceTimersByTime(60_000)

    expect(h.meters).toHaveLength(0)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: null })
  })

  it('meters the granted stream itself, warns, then stops only after the full warning window', async () => {
    const h = quietHarness()
    await h.start()

    // One getUserMedia call: the meter reads the stream the recorder holds.
    expect(h.getUserMedia).toHaveBeenCalledTimes(1)
    expect(h.meters).toEqual([h.stream])

    vi.advanceTimersByTime(3_900)
    expect(h.controller.getSnapshot().quiet).toMatchObject({ warning: false, stopInMs: null })
    vi.advanceTimersByTime(200)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: { warning: true, stopInMs: 1_900 } })

    vi.advanceTimersByTime(1_800)
    expect(h.controller.getSnapshot().status).toBe('recording')
    vi.advanceTimersByTime(200)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'stopping', stopReason: 'silence' })
    expect(h.track.stop).toHaveBeenCalled()
    expect(h.meter.close).toHaveBeenCalled()
  })

  it('a measured sound and Keep recording both reset the timer; unmeasured time never counts', async () => {
    const h = quietHarness()
    await h.start()

    vi.advanceTimersByTime(3_000)
    h.meter.level = 0.05
    vi.advanceTimersByTime(100)
    expect(h.controller.getSnapshot().quiet?.quietMs).toBe(0)

    h.meter.level = 0
    vi.advanceTimersByTime(4_500)
    expect(h.controller.getSnapshot().quiet?.warning).toBe(true)
    h.controller.keepRecording()
    expect(h.controller.getSnapshot().quiet).toMatchObject({ quietMs: 0, warning: false })

    // A suspended meter (null) holds the timer instead of counting quiet.
    h.meter.level = null
    vi.advanceTimersByTime(60_000)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: { quietMs: 0, warning: false } })
  })

  it('pause holds the quiet timer, counts no paused time and is never resumed by it', async () => {
    const h = quietHarness()
    await h.start()

    vi.advanceTimersByTime(3_000)
    h.controller.pause()
    vi.advanceTimersByTime(60_000)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'paused', quiet: { quietMs: 3_000, warning: false } })
    expect(h.recorders.at(-1)!.resume).not.toHaveBeenCalled()

    h.controller.resume()
    vi.advanceTimersByTime(900)
    expect(h.controller.getSnapshot().quiet).toMatchObject({ quietMs: 3_900, warning: false })
  })

  it('never credits an unobserved gap between two quiet readings; continuous quiet still stops', async () => {
    // The clock jumps while no tick runs (machine sleep, a starved renderer).
    let skew = 0
    const h = quietHarness({ now: () => performance.now() + skew })
    await h.start({ warnAfterMs: 240_000, stopAfterMs: 300_000, threshold: 0.01 })

    vi.advanceTimersByTime(240_100)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: { warning: true } })
    const warnedQuietMs = h.controller.getSnapshot().quiet!.quietMs

    // Two quiet readings ~60 s apart with nothing sampled in between.
    skew += 60_000
    vi.advanceTimersByTime(100)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: { warning: true } })
    expect(h.controller.getSnapshot().quiet!.quietMs).toBeLessThanOrEqual(warnedQuietMs + 1_000)

    // The same gap across pause/resume adds nothing either.
    h.controller.pause()
    skew += 120_000
    h.controller.resume()
    vi.advanceTimersByTime(100)
    expect(h.controller.getSnapshot().quiet!.quietMs).toBeLessThanOrEqual(warnedQuietMs + 1_000)

    // Observed, continuous quiet still runs the warning window out.
    vi.advanceTimersByTime(58_000)
    expect(h.controller.getSnapshot().status).toBe('recording')
    vi.advanceTimersByTime(2_000)
    expect(h.controller.getSnapshot()).toMatchObject({ status: 'stopping', stopReason: 'silence' })
  })

  it('runs on a monotonic clock: a wall-clock jump moves neither elapsed nor quiet time', async () => {
    const h = quietHarness()
    await h.start()

    vi.advanceTimersByTime(1_000)
    vi.setSystemTime(Date.now() + 3 * 60 * 60 * 1_000)
    vi.advanceTimersByTime(100)
    expect(h.controller.getSnapshot()).toMatchObject({
      status: 'recording',
      elapsedMs: 1_100,
      quiet: { quietMs: 1_100 }
    })
  })

  it('records without a quiet stop, and says so, when the level cannot be measured', async () => {
    const h = quietHarness()
    const controller = createLocalCaptureController({
      lifecycle: null,
      tickMs: 100,
      media: {
        getUserMedia: h.getUserMedia,
        createRecorder: () => syntheticRecorder(),
        createLevelMeter: () => null
      }
    })
    const pending = controller.start({ readiness: ready, consent: true, quiet })
    h.grant()
    await pending
    vi.advanceTimersByTime(60_000)

    expect(controller.getSnapshot()).toMatchObject({ status: 'recording', quiet: { unavailable: true, quietMs: 0 } })
  })
})

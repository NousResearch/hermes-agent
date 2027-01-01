// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voiceSilenceMs } from '@/store/voice-prefs'
import { fakeSharedMic } from '@/test/fake-shared-mic'

import {
  bargeInTriggerLevels,
  DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER,
  monitorSpeechDuringPlayback
} from './voice-barge-in'

// Audio samples advance independently of Date.now() and animation frames.
const meter = vi.hoisted(() => ({
  onLevel: null as ((level: number, audioTimeMs: number) => void) | null,
  onError: null as (() => void) | null
}))

vi.mock('@/lib/voice-level-meter', () => ({
  startVoiceLevelMeter: (
    context: AudioContext,
    _source: MediaStreamAudioSourceNode,
    onLevel: (level: number, audioTimeMs: number, isCurrent: boolean) => void,
    onError: () => void
  ) => {
    meter.onLevel = (level, at) => onLevel(level, at, context.currentTime * 1_000 < at + 1_000 / 60)
    meter.onError = onError

    return {
      ready: Promise.resolve(true),
      stop: () => {
        meter.onLevel = null
        meter.onError = null
      }
    }
  }
}))

let now = 0
let captureClock = 0
let micLevel = 0

beforeEach(() => {
  now = 1_000_000
  captureClock = now
  micLevel = 0
  meter.onLevel = null
  meter.onError = null
  vi.spyOn(Date, 'now').mockReturnValue(1_000_000)
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  vi.stubGlobal(
    'AudioContext',
    class {
      get currentTime() {
        return captureClock / 1_000
      }
      state = 'running'

      createMediaStreamSource() {
        return { connect: () => undefined }
      }

      close() {
        return Promise.resolve()
      }
    }
  )
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getTracks: () => [{ stop: () => undefined }] }) }
  })
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

async function flushMicrotasks() {
  for (let i = 0; i < 5; i += 1) {
    await Promise.resolve()
  }
}

function advance(ms: number) {
  for (let elapsed = 0; elapsed < ms; elapsed += 16) {
    now += 16
    captureClock = Math.max(captureClock, now)
    meter.onLevel?.(Math.round(micLevel * 42) / 42, now)
  }
}

/** Quiet room, then TTS starts and the user talks over it at `speechLevel`. */
async function talkOverPlayback(speechLevel: number, thresholdMultiplier?: number | null) {
  let playing = false
  const onSpeech = vi.fn()
  const stop = monitorSpeechDuringPlayback({ isPlaying: () => playing, onSpeech, thresholdMultiplier })

  await flushMicrotasks()
  advance(600) // calibrate the quiet floor
  playing = true
  advance(700) // past the playback-onset grace window
  micLevel = speechLevel
  advance(800)
  stop()

  return onSpeech.mock.calls.length > 0
}

describe('monitorSpeechDuringPlayback — voice.barge_in_threshold_multiplier (#117801)', () => {
  // ~0.095: a Bluetooth HFP headset's speech level during playback, below the
  // stock playback clamp.
  const HFP_SPEECH_LEVEL = 0.095

  it('a quiet headset cannot interrupt playback at the stock sensitivity', async () => {
    expect(await talkOverPlayback(HFP_SPEECH_LEVEL)).toBe(false)
    expect(await talkOverPlayback(HFP_SPEECH_LEVEL, DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER)).toBe(false)
  })

  it('a lower configured multiplier lets the same headset interrupt playback', async () => {
    expect(await talkOverPlayback(HFP_SPEECH_LEVEL, 1.5)).toBe(true)
  })

  it('a higher configured multiplier makes playback harder to interrupt', async () => {
    const loud = bargeInTriggerLevels().playbackMinTrigger + 0.03

    expect(await talkOverPlayback(loud)).toBe(true)
    expect(await talkOverPlayback(loud, DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER * 2)).toBe(false)
  })

  it('keeps playback-onset grace when old microphone samples arrive after playback starts', async () => {
    let playing = false
    const onSpeech = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => playing, onSpeech })

    try {
      await flushMicrotasks()
      advance(600)
      // Playback starts before one second of queued quiet audio is delivered.
      captureClock = now + 1_000
      playing = true
      advance(1_000)
      micLevel = 0.4
      advance(320)
      expect(onSpeech).not.toHaveBeenCalled()

      // Genuine sustained speech still interrupts once onset grace has elapsed.
      advance(500)
      expect(onSpeech).toHaveBeenCalledOnce()
    } finally {
      stop()
    }
  })

  it('keeps the playback threshold for speaker bleed queued before a sentence gap', async () => {
    let playing = false
    const onSpeech = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => playing, onSpeech })

    try {
      await flushMicrotasks()
      advance(600)
      playing = true
      advance(700)
      // Playback ends before its queued, low-level speaker bleed is delivered.
      captureClock = now + 512
      playing = false
      micLevel = HFP_SPEECH_LEVEL
      advance(512)
      expect(onSpeech).not.toHaveBeenCalled()

      // The same level is genuine speech once captured in the quiet gap.
      advance(320)
      expect(onSpeech).toHaveBeenCalledOnce()
      expect(onSpeech).toHaveBeenCalledWith(false)
    } finally {
      stop()
    }
  })

  it('retains playback provenance for loud speech delivered during a sentence gap', async () => {
    let playing = false
    const onSpeech = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => playing, onSpeech })

    try {
      await flushMicrotasks()
      advance(600)
      playing = true
      advance(700)
      captureClock = now + 512
      playing = false
      micLevel = 0.2
      advance(512)
      expect(onSpeech).toHaveBeenCalledExactlyOnceWith(true)
    } finally {
      stop()
    }
  })

  it('invalid multipliers keep the stock trigger levels', () => {
    for (const value of [null, undefined, 0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(bargeInTriggerLevels(value)).toEqual(bargeInTriggerLevels(DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER))
    }
  })
})

class CaptureRecorder {
  static instances: CaptureRecorder[] = []
  static isTypeSupported = () => true
  state: RecordingState = 'inactive'
  mimeType = 'audio/webm'
  ondataavailable: ((event: { data: Blob }) => void) | null = null
  onstop: (() => void) | null = null
  stops = 0

  constructor() {
    CaptureRecorder.instances.push(this)
  }

  start() {
    this.state = 'recording'
  }

  emit(text: string) {
    this.ondataavailable?.({ data: new Blob([text], { type: this.mimeType }) })
  }

  stop() {
    this.stops++
    this.state = 'inactive'
    queueMicrotask(() => {
      this.emit('tail')
      this.onstop?.()
    })
  }
}

function blobText(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(reader.error)
    reader.readAsText(blob)
  })
}

describe('barge capture on the audio clock', () => {
  beforeEach(() => {
    CaptureRecorder.instances = []
    vi.stubGlobal('MediaRecorder', CaptureRecorder)
  })

  it('keeps the speech onset and delivers one complete utterance without paint frames', async () => {
    const onSpeech = vi.fn()
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech, onUtterance })
    await flushMicrotasks()
    advance(600)
    const recorder = CaptureRecorder.instances[0]
    recorder.emit('onset')
    micLevel = 0.2
    advance(500)
    expect(onSpeech).toHaveBeenCalledOnce()
    micLevel = 0
    advance($voiceSilenceMs.get() + 500)
    await flushMicrotasks()

    expect(recorder.stops).toBe(1)
    expect(onUtterance).toHaveBeenCalledOnce()
    expect(await blobText(onUtterance.mock.calls[0][0])).toBe('onsettail')
    advance(2_000)
    expect(onUtterance).toHaveBeenCalledOnce()
  })

  it('rotates quiet pre-roll without losing the next speech onset', async () => {
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    CaptureRecorder.instances[0].emit('old')
    advance(5_600)
    expect(CaptureRecorder.instances).toHaveLength(2)
    CaptureRecorder.instances[1].emit('onset')
    micLevel = 0.2
    advance(500)
    micLevel = 0
    advance($voiceSilenceMs.get() + 500)
    await flushMicrotasks()

    expect(onUtterance).toHaveBeenCalledOnce()
    expect(await blobText(onUtterance.mock.calls[0][0])).toBe('onsettail')
  })

  it('drains a quiet rotation boundary before deciding whether captured speech can be discarded', async () => {
    const onSpeech = vi.fn()
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech, onUtterance })
    await flushMicrotasks()
    advance(4_800)
    const recorder = CaptureRecorder.instances[0]

    // Audio capture continues through a renderer stall: speech begins at 5.2s,
    // but the quiet 5s report is not delivered until capture has reached 5.8s.
    captureClock += 1_000
    recorder.emit('onset')
    advance(400)
    expect(CaptureRecorder.instances).toHaveLength(1)
    expect(recorder.stops).toBe(0)
    micLevel = 0.2
    advance(600)
    expect(onSpeech).toHaveBeenCalledOnce()
    expect(recorder.state).toBe('recording')
    recorder.emit('command')
    micLevel = 0
    advance($voiceSilenceMs.get() + 500)
    await flushMicrotasks()

    expect(onUtterance).toHaveBeenCalledOnce()
    expect(await blobText(onUtterance.mock.calls[0][0])).toBe('onsetcommandtail')
  })

  it('does not end a captured utterance at historical silence before queued speech resumes', async () => {
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    advance(600)
    const recorder = CaptureRecorder.instances[0]
    recorder.emit('onset')
    micLevel = 0.2
    advance(500)
    const quietMs = $voiceSilenceMs.get() + 100
    captureClock += quietMs + 800
    micLevel = 0
    advance(quietMs)
    expect(recorder.stops).toBe(0)
    micLevel = 0.2
    advance(800)
    expect(recorder.state).toBe('recording')
    recorder.emit('continuation')
    micLevel = 0
    advance($voiceSilenceMs.get() + 500)
    await flushMicrotasks()

    expect(onUtterance).toHaveBeenCalledOnce()
    expect(await blobText(onUtterance.mock.calls[0][0])).toBe('onsetcontinuationtail')
  })

  it('bounds continuous speech by captured audio time, not the stalled wall clock', async () => {
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    advance(600)
    micLevel = 0.2
    advance(29_500)
    expect(onUtterance).not.toHaveBeenCalled()
    advance(1_500)
    await flushMicrotasks()

    expect(CaptureRecorder.instances[0].stops).toBe(1)
    expect(onUtterance).toHaveBeenCalledOnce()
  })

  it.each([false, true])('waits for current audio at the duration cap, unless cancelled: %s', async cancelled => {
    const onUtterance = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    advance(600)
    const recorder = CaptureRecorder.instances[0]
    recorder.emit('onset')
    micLevel = 0.2
    advance(29_500)

    captureClock += 2_000
    advance(1_000)
    expect(recorder.stops).toBe(0)
    expect(onUtterance).not.toHaveBeenCalled()

    if (cancelled) {
      stop()
    } else {
      advance(1_000)
    }

    await flushMicrotasks()
    expect(recorder.stops).toBe(1)
    expect(onUtterance).toHaveBeenCalledTimes(cancelled ? 0 : 1)
  })

  it('does not deliver an utterance when the owner cancels inside onSpeech', async () => {
    const onUtterance = vi.fn()
    const stop = monitorSpeechDuringPlayback({
      isPlaying: () => false,
      onSpeech: () => stop(),
      onUtterance
    })
    await flushMicrotasks()
    advance(600)
    micLevel = 0.2
    advance(500)
    await flushMicrotasks()

    expect(CaptureRecorder.instances[0].stops).toBe(1)
    expect(onUtterance).not.toHaveBeenCalled()
  })

  it('releases a pending conversation capture when the meter fails, without transcribing partial speech', async () => {
    const onUtterance = vi.fn()
    monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    advance(600)
    micLevel = 0.2
    advance(500)
    const fail = meter.onError!
    fail()
    fail()
    await flushMicrotasks()

    expect(onUtterance.mock.calls).toEqual([[null]])
    expect(CaptureRecorder.instances[0].stops).toBe(1)
  })

  it('cancels an endpoint whose native recorder stop event is still queued', async () => {
    const onUtterance = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => false, onSpeech: vi.fn(), onUtterance })
    await flushMicrotasks()
    advance(600)
    micLevel = 0.2
    advance(500)
    micLevel = 0
    advance($voiceSilenceMs.get() + 500)
    expect(CaptureRecorder.instances[0].state).toBe('inactive')
    stop()
    await flushMicrotasks()

    expect(onUtterance).not.toHaveBeenCalled()
  })
})

describe('monitorSpeechDuringPlayback — shared conversation mic', () => {
  async function msToTrip(echoCancellation: boolean) {
    const shared = fakeSharedMic({ audioTimeMs: () => captureClock, echoCancellation })
    const getUserMedia = vi.spyOn(navigator.mediaDevices, 'getUserMedia')
    let playing = false
    const onSpeech = vi.fn()
    const stop = monitorSpeechDuringPlayback({ isPlaying: () => playing, mic: shared.mic, onSpeech })

    const feed = (ms: number, level: number) => {
      for (let elapsed = 0; elapsed < ms; elapsed += 16) {
        now += 16
        captureClock = now
        shared.emitLevel(level, now)
      }
    }

    await flushMicrotasks()
    feed(600, 0) // calibrate the quiet floor
    playing = true
    feed(700, 0) // past the playback-onset grace window
    let speech = 0

    while (!onSpeech.mock.calls.length && speech < 1_000) {
      feed(16, 0.4)
      speech += 16
    }

    stop()
    expect(getUserMedia).not.toHaveBeenCalled()
    expect(shared.mic.release).not.toHaveBeenCalled()

    return speech
  }

  it('over speakers the reply’s own echo only mutes it for a moment, and a user who goes on talking barges in', async () => {
    const shared = fakeSharedMic()
    const onSpeech = vi.fn()
    const onDoubt = vi.fn()
    const silenced: boolean[] = []
    let clock = 0

    const levels = (level: number, ms: number) => {
      for (let at = 0; at < ms; at += 20) {
        clock += 20
        shared.emitLevel(level, clock)
      }
    }

    const arm = () => {
      const stop = monitorSpeechDuringPlayback({
        isPlaying: () => true,
        mic: { ...shared.mic, audioTimeMs: () => clock },
        onDoubt,
        onSpeech,
        onUtterance: vi.fn(),
        silencePlayback: next => silenced.push(next)
      })

      // Both captures carry the reply: there is an echo path.
      shared.emitTalk({ talkOver: false, talking: false, uncancelled: false })
      levels(0, 700)

      return stop
    }

    // The canceller slips; silenced, the reply leaves nothing to hear.
    let stop = arm()
    levels(0.4, 320)
    expect(silenced).toEqual([true])
    levels(0, 500)
    expect(silenced).toEqual([true, false])
    expect(onSpeech).not.toHaveBeenCalled()
    await vi.waitFor(() => expect(onDoubt).toHaveBeenCalledTimes(1))
    stop()

    // The user talks on over the silence.
    stop = arm()
    levels(0.4, 800)
    expect(onSpeech).toHaveBeenCalledTimes(1)
    expect(onDoubt).toHaveBeenCalledTimes(1)
    stop()
  })

  it('judges a microphone the call moved to by its own sound: soft speech barges in, the reply does not', async () => {
    const SOFT_SPEECH = 0.2
    let switchMic: () => void = () => undefined
    let playing = false
    let clock = now
    const shared = fakeSharedMic({
      audioTimeMs: () => clock,
      onSwitch: listener => ((switchMic = listener), () => undefined)
    })
    const onSpeech = vi.fn()
    const silencePlayback = vi.fn()

    const hear = (level: number, ms: number) => {
      for (let elapsed = 0; elapsed < ms; elapsed += 16) {
        clock += 16
        shared.emitLevel(level, clock)
      }
    }

    const callbacks = { isPlaying: () => playing, mic: shared.mic, onDoubt: vi.fn(), onSpeech, silencePlayback }
    const stop = monitorSpeechDuringPlayback(callbacks)
    await flushMicrotasks()

    // A noisy laptop microphone without an echo path, and a reply that has begun.
    hear(0.07, 600)
    shared.emitTalk({ talkOver: false, talking: false, uncancelled: true })
    playing = true
    hear(0.07, 700)
    switchMic()

    // The echo canceller starts over on the new one: a burst of the reply, then its steady rest.
    hear(0.3, 400)
    hear(0.1, 1_500)
    expect(onSpeech).not.toHaveBeenCalled()
    expect(silencePlayback).not.toHaveBeenCalled()

    // Whether the new one hears the reply is unknown again: silence it first, then barge in.
    hear(SOFT_SPEECH, 240)
    expect(silencePlayback).toHaveBeenLastCalledWith(true)
    expect(onSpeech).not.toHaveBeenCalled()
    hear(SOFT_SPEECH, 600)
    expect(onSpeech).toHaveBeenCalledOnce()
    stop()
  })

  it('mutes the reply ~200 ms into talk-over, barges in on half a second more of talking, and unmutes after a cough', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

    try {
      const shared = fakeSharedMic({ audioTimeMs: () => captureClock })
      const silenced: boolean[] = []
      const onSpeech = vi.fn()

      const stop = monitorSpeechDuringPlayback({
        isPlaying: () => true,
        mic: shared.mic,
        onSpeech,
        silencePlayback: next => void silenced.push(next)
      })

      // One ~100 ms frame of the uncancelled capture (trusted: no echo path).
      const talk = (talking: boolean, talkOver = false) => shared.emitTalk({ talkOver, talking, uncancelled: true })

      await flushMicrotasks()
      // A cough: ~200 ms over the voice, then quiet.
      talk(true)
      talk(true, true)
      expect(silenced).toEqual([true])
      talk(false)
      talk(false)
      vi.advanceTimersByTime(1_500)
      expect(silenced).toEqual([true, false])
      expect(onSpeech).not.toHaveBeenCalled()

      // The user goes on talking: the barge-in trips while the reply is muted, and owns it from there.
      talk(true, true)
      talk(true)
      talk(true)
      expect(onSpeech).not.toHaveBeenCalled()
      talk(true)
      expect(onSpeech).toHaveBeenCalledWith(true)
      // onSpeech stopped the muted reply; the answer to the barge-in is heard.
      expect(silenced).toEqual([true, false, true, false])
      vi.advanceTimersByTime(2_000)
      expect(silenced).toEqual([true, false, true, false])
      stop()
    } finally {
      vi.useRealTimers()
    }
  })

  it('interrupts echo-cancelled playback after ~180 ms of speech, keeping ~300 ms otherwise', async () => {
    expect(await msToTrip(true)).toBeLessThanOrEqual(200)
    expect(await msToTrip(false)).toBeGreaterThanOrEqual(240)
  })
})

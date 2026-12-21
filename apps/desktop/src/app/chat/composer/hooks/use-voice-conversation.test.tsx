import { act, cleanup, fireEvent, renderHook, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { endAudibleSpeech, markSpeechAudible } from '@/lib/voice-audible-speech'
import type { BargeMonitorCallbacks } from '@/lib/voice-barge-in'
import type { SpeechStreamSession } from '@/lib/voice-playback'
import { notify } from '@/store/notifications'
import { $voicePlayback } from '@/store/voice-playback'
import { $autoSpeakReplies, $bargeInEnabled } from '@/store/voice-prefs'
import { $voiceSpeechFailure } from '@/store/voice-speech-failure'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import { VoiceSpeechFailureNotice } from '../voice-speech-failure-notice'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

// The full-duplex contract: the barge monitor is live across the WHOLE agent
// turn — generation (thinking) and playback (speaking) — so speaking over the
// model interrupts it mid-generation instead of the mic being deaf until TTS
// starts (the Windows report: interruption "never works" because the deaf
// window covered generation, and playback bleed made the old monitor's
// trigger unreachable).

const monitorCalls: BargeMonitorCallbacks[] = []
const stopMonitor = vi.fn()

vi.mock('@/lib/voice-barge-in', () => ({
  monitorSpeechDuringPlayback: (callbacks: BargeMonitorCallbacks) => {
    monitorCalls.push(callbacks)

    return stopMonitor
  }
}))

const markVoicePlaybackInterrupted = vi.fn()
const stopVoicePlayback = vi.fn()
const takeVoicePlaybackInterrupted = vi.fn(() => true)

const playSpeechTextMock = vi.fn(async () => true)
const playVoiceAckMock = vi.fn(async () => true)
const startSpeechStreamMock = vi.fn<() => Promise<SpeechStreamSession | null>>(async () => null)

vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: () => markVoicePlaybackInterrupted(),
  // A turn that thinks past VOICE_ACK_DELAY_MS (a slow runner) says its acknowledgement
  // ("Got it", a progress line) through playSpeechText too. Those lines are prerendered
  // clips: keep them off the reply's mock, or the ack consumes a case's queued
  // *Once stub meant for the reply's first sentence.
  playSpeechText: (...args: unknown[]) =>
    (args[1] as { prerendered?: unknown } | undefined)?.prerendered
      ? playVoiceAckMock()
      : playSpeechTextMock(...(args as [])),
  startSpeechStream: (...args: unknown[]) => startSpeechStreamMock(...(args as [])),
  stopVoicePlayback: () => stopVoicePlayback(),
  takeVoicePlaybackInterrupted: () => takeVoicePlaybackInterrupted()
}))

vi.mock('@/lib/thinking-sound', () => ({
  startThinkingSound: vi.fn(),
  stopThinkingSound: vi.fn()
}))

// The agent's voice config as GET /api/audio/voice-config answers it (null = unreachable).
const voiceConfig = vi.hoisted(() => ({ value: null as unknown }))

vi.mock('@/lib/voice-client-direct', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceClientConfigFor: async () => voiceConfig.value
}))

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async (_options?: unknown) => undefined),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => null)
}

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({
    handle: micHandle,
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
    recording: false
  })
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      composer: { voiceSettings: 'Voice settings' },
      notifications: {
        voice: {
          bargeInUnavailable: 'barge-in unavailable',
          speechUnavailable: 'No voice',
          configureSpeechToText: 'configure STT',
          couldNotStartSession: 'could not start',
          microphoneFailed: 'mic failed',
          playbackFailed: 'playback failed',
          transcriptionFailed: 'transcription failed',
          unavailable: 'unavailable'
        }
      }
    }
  })
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

interface HookProps {
  busy: boolean
}

function renderConversation(
  overrides: {
    consumePendingResponse?: () => void
    onInterrupt?: () => void
    pendingResponse?: () => { id: string; pending: boolean; text: string } | null
    transcript?: string
    /** Transcripts after the kickoff turn, in order (overrides `transcript`). */
    transcripts?: string[]
  } = {}
) {
  const consumePendingResponse = overrides.consumePendingResponse ?? vi.fn()
  const onInterrupt = overrides.onInterrupt ?? vi.fn()

  // Mirrors the real app: submitting a turn makes the agent busy.
  const onBusyChange: { current: (busy: boolean) => void } = { current: () => undefined }

  const onSubmit = vi.fn(async () => {
    onBusyChange.current(true)
  })

  const onStopWord = vi.fn()

  // First transcription is the turn that starts the conversation; subsequent
  // ones are barge captures (the overridable transcript).
  let transcriptions = 0

  const onTranscribeAudio = vi.fn(async () => {
    const index = transcriptions++

    if (index === 0) {
      return 'kick off the task'
    }

    return overrides.transcripts?.[index - 1] ?? overrides.transcript ?? 'and another thing'
  })

  const pendingResponse = overrides.pendingResponse ?? (() => null)
  const reply = { id: 'reply-1', pending: false, text: 'Here is the answer.' }

  const hook = renderHook(
    ({ busy }: HookProps) =>
      useVoiceConversation({
        busy,
        consumePendingResponse,
        enabled: true,
        onInterrupt,
        onStopWord,
        onSubmit,
        onTranscribeAudio,
        pendingResponse
      }),
    { initialProps: { busy: false } }
  )

  onBusyChange.current = busy => hook.rerender({ busy })

  return { hook, onInterrupt, onBusyChange, onStopWord, onSubmit, onTranscribeAudio, reply }
}

/** Drive the hook into the generation phase (turn submitted, model working). */
async function enterThinking(hook: ReturnType<typeof renderConversation>['hook']) {
  await act(async () => {
    await hook.result.current.start()
  })
  await waitFor(() => expect(hook.result.current.status).toBe('listening'))

  micHandle.stop.mockResolvedValueOnce({
    audio: new Blob(['q'], { type: 'audio/webm' }),
    durationMs: 900,
    heardSpeech: true
  })

  await act(async () => {
    hook.result.current.stopTurn()
  })
  await waitFor(() => expect(hook.result.current.status).toBe('thinking'))
}

describe('useVoiceConversation full-duplex barge-in', () => {
  beforeEach(() => {
    monitorCalls.length = 0
    vi.clearAllMocks()
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
  })

  afterEach(cleanup)

  it('arms the barge monitor during generation (before any reply audio exists)', async () => {
    const { hook } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)

    await waitFor(() => expect(hook.result.current.status).toBe('thinking'))
    // busy=true + thinking → the full-duplex monitor must be live.
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))
  })

  it('never arms the barge monitor when voice.barge_in is false (#126708)', async () => {
    $bargeInEnabled.set(false)

    try {
      const { hook } = renderConversation()

      await act(async () => {
        await hook.result.current.start()
      })
      await enterThinking(hook)

      await waitFor(() => expect(hook.result.current.status).toBe('thinking'))
      // Give the drive effect a chance to arm — it must not.
      await act(async () => {
        await new Promise(resolve => setTimeout(resolve, 50))
      })
      expect(monitorCalls.length).toBe(0)
    } finally {
      $bargeInEnabled.set(true)
    }
  })

  it('a mid-generation trip cuts playback, and the words decide the turn: no aside seam means interrupt', async () => {
    const { hook, onInterrupt } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    act(() => {
      monitorCalls.at(-1)?.onSpeech(false)
    })

    // A side question must not cost the running task: nothing is interrupted before the words are known.
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(markVoicePlaybackInterrupted).toHaveBeenCalled()
    expect(stopVoicePlayback).toHaveBeenCalled()

    await act(async () => {
      monitorCalls.at(-1)?.onUtterance?.(new Blob(['x'], { type: 'audio/webm' }))
    })
    await waitFor(() => expect(onInterrupt).toHaveBeenCalledTimes(1))
  })

  it('submits the captured interruption once the interrupt settles (busy clears)', async () => {
    const { hook, onSubmit } = renderConversation({ transcript: 'no, do it differently' })

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    const monitor = monitorCalls.at(-1)

    act(() => {
      monitor?.onSpeech(false)
    })

    // Interrupt lands → the turn ends → busy flips false.
    hook.rerender({ busy: false })

    await act(async () => {
      monitor?.onUtterance?.(new Blob(['x'], { type: 'audio/webm' }))
    })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('no, do it differently'))
  })

  it('does not interrupt when speech trips during playback (turn already done)', async () => {
    const { hook, onInterrupt } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    // Turn finished; playback phase.
    hook.rerender({ busy: false })

    act(() => {
      monitorCalls.at(-1)?.onSpeech(true)
    })

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(stopVoicePlayback).toHaveBeenCalled()
  })

  /** Barge in with a captured utterance, then let the loop re-listen. */
  async function bargeWith(hook: ReturnType<typeof renderConversation>['hook']) {
    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    const monitor = monitorCalls.at(-1)
    const listens = micHandle.start.mock.calls.length

    act(() => {
      monitor?.onSpeech(false)
    })
    hook.rerender({ busy: false })

    await act(async () => {
      monitor?.onUtterance?.(new Blob(['s'], { type: 'audio/webm' }))
    })

    return listens
  }

  /** End the follow-up listening take with whatever the mic `heard`. */
  async function endFollowUpTake(listens: number, heardSpeech: boolean) {
    await waitFor(() => expect(micHandle.start.mock.calls.length).toBeGreaterThan(listens))
    const options = micHandle.start.mock.calls.at(-1)?.[0] as { onSilence?: () => void } | undefined

    micHandle.stop.mockResolvedValueOnce({
      audio: new Blob(['f'], { type: 'audio/webm' }),
      durationMs: 1_500,
      heardSpeech
    })
    await act(async () => {
      options?.onSilence?.()
    })
  }

  it('a spoken stop command in the barge capture ends the conversation when nothing follows', async () => {
    const { hook, onStopWord, onSubmit } = renderConversation({ transcript: 'stop' })
    const listens = await bargeWith(hook)

    expect(onStopWord).not.toHaveBeenCalled()
    await endFollowUpTake(listens, false)

    await waitFor(() => expect(onStopWord).toHaveBeenCalledTimes(1))
    // Only the kickoff turn was submitted — the "stop" capture never was.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit).not.toHaveBeenCalledWith('stop')
  })

  it('"Stop." then more words interrupts and handles the new request instead of ending the chat', async () => {
    const request = 'Actually, just tell me what time it is in Tokyo.'
    const { hook, onStopWord, onSubmit } = renderConversation({ transcripts: ['Stop.', request] })
    const listens = await bargeWith(hook)

    await endFollowUpTake(listens, true)

    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(request))
    expect(onStopWord).not.toHaveBeenCalled()
    expect(onSubmit).not.toHaveBeenCalledWith('Stop.')
  })

  it('muting mid-turn stops the barge monitor, so a muted user cannot interrupt', async () => {
    const { hook } = renderConversation()

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))
    stopMonitor.mockClear()

    act(() => {
      hook.result.current.toggleMute()
    })

    expect(stopMonitor).toHaveBeenCalled()
  })

  it('unmuting while the task still runs reopens the mic, so the user can interrupt by voice again', async () => {
    const { hook, onInterrupt } = renderConversation()

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    act(() => {
      hook.result.current.toggleMute()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('idle'))
    const armed = monitorCalls.length

    act(() => {
      hook.result.current.toggleMute()
    })

    await waitFor(() => expect(hook.result.current.status).toBe('thinking'))
    await waitFor(() => expect(monitorCalls.length).toBe(armed + 1))
    // It taps the conversation's reopened mic, not a second capture stream.
    expect(monitorCalls.at(-1)?.mic).toBeTruthy()

    act(() => {
      monitorCalls.at(-1)?.onSpeech(false)
    })
    await act(async () => {
      monitorCalls.at(-1)?.onUtterance?.(new Blob(['x'], { type: 'audio/webm' }))
    })
    await waitFor(() => expect(onInterrupt).toHaveBeenCalledTimes(1))
  })

  it('re-arms a single monitor per turn (idempotent ensure)', async () => {
    const { hook } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    const armed = monitorCalls.length

    // Effect re-runs (busy toggles, status changes) must not open more mics.
    hook.rerender({ busy: true })
    hook.rerender({ busy: true })

    expect(monitorCalls.length).toBe(armed)
  })

  it('disarms the live monitor when voice.barge_in flips off mid-turn (#126708)', async () => {
    const { hook } = renderConversation()

    try {
      await act(async () => {
        await hook.result.current.start()
      })
      await enterThinking(hook)
      await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))
      expect(stopMonitor).not.toHaveBeenCalled()

      // The config refresh lands mid-turn: barge-in off must stop the LIVE
      // monitor, not just gate future ones.
      act(() => {
        $bargeInEnabled.set(false)
      })

      await waitFor(() => expect(stopMonitor).toHaveBeenCalledTimes(1))
    } finally {
      act(() => {
        $bargeInEnabled.set(true)
      })
    }
  })
})

// A conversation unmounted mid-turn (chat closed while the agent works) goes
// quiet: its acknowledgement gate polls on a timer and must not say "Checking
// that now." from a composer that no longer exists.
describe('useVoiceConversation unmounted mid-turn', () => {
  beforeEach(() => {
    monitorCalls.length = 0
    vi.clearAllMocks()
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
  })

  afterEach(() => {
    vi.restoreAllMocks()
    cleanup()
  })

  it('says no acknowledgement after the hook unmounts', async () => {
    const { hook } = renderConversation()

    await enterThinking(hook)
    hook.unmount()
    // A slow runner may already have said the acknowledgement while mounted (a turn
    // thinking past VOICE_ACK_DELAY_MS); only lines after unmount count.
    playVoiceAckMock.mockClear()
    playSpeechTextMock.mockClear()

    // Every gate check from here on sees the acknowledgement (and progress) delays long past.
    const later = performance.now() + 60_000
    vi.spyOn(performance, 'now').mockImplementation(() => later)
    // Several of the gate's 100 ms polls.
    await new Promise(resolve => setTimeout(resolve, 400))

    expect(playVoiceAckMock).not.toHaveBeenCalled()
    expect(playSpeechTextMock).not.toHaveBeenCalled()
  })
})

// #126708 — over speakers the reply bleeds into the mic and trips the
// playback-phase barge. The CLI drops a capture that matches what it was
// speaking (speech/voice_mode_transcript.is_tts_echo); the desktop loop must
// too, instead of submitting Hermes' own words as an "interrupting" user turn.
describe('useVoiceConversation TTS echo guard (#126708)', () => {
  const spokenReply =
    "Sure, here's a summary of what we found. The build failed because of a missing dependency in the " +
    "lockfile. I've already gone ahead and regenerated it, and the tests are passing again locally."

  let replyReady: boolean
  // Audible spans are module state keyed by time: each test runs an hour after
  // the last, so one test's played reply is outside every later echo window.
  let clock = Date.now()

  beforeEach(() => {
    // Specs share module state (isolate: false): close any span another file's call left open,
    // or its never-ended audio overlaps every later echo window.
    endAudibleSpeech()
    // clearAllMocks keeps queued *Once implementations; a case that never consumed its
    // playback stub must not hand it to the next (shuffled) case.
    playSpeechTextMock.mockReset().mockImplementation(async () => true)
    startSpeechStreamMock.mockReset().mockImplementation(async () => null)
    vi.useFakeTimers({ shouldAdvanceTime: true, toFake: ['Date'] })
    clock += 3_600_000
    vi.setSystemTime(clock)
    replyReady = false
    monitorCalls.length = 0
    vi.clearAllMocks()
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
  })

  afterEach(() => {
    $voicePlayback.set({ ...$voicePlayback.get(), status: 'idle' })
    $autoSpeakReplies.set(false)
    cleanup()
    vi.useRealTimers()
  })

  /** Deliver a barge capture with playback provenance independent of current playback. */
  const bargeWith = async (
    transcript: string,
    { playing, duringPlayback = playing }: { playing: boolean; duringPlayback?: boolean }
  ) => {
    const convo = renderConversation({
      pendingResponse: () => (replyReady ? { id: 'reply-1', pending: false, text: spokenReply } : null),
      transcript
    })

    await act(async () => {
      await convo.hook.result.current.start()
    })
    await enterThinking(convo.hook)
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    const monitor = monitorCalls.at(-1)

    replyReady = true
    $voicePlayback.set({ ...$voicePlayback.get(), status: playing ? 'speaking' : 'idle' })

    act(() => {
      monitor?.onSpeech(duringPlayback)
    })
    // The barged reply is consumed (settleAfterSpeech) and the turn ends.
    replyReady = false
    convo.hook.rerender({ busy: false })

    const startsBefore = micHandle.start.mock.calls.length

    await act(async () => {
      monitor?.onUtterance?.(new Blob(['e'], { type: 'audio/webm' }))
    })
    await waitFor(() => expect(convo.onTranscribeAudio).toHaveBeenCalledTimes(2))

    return { ...convo, startsBefore }
  }

  it.each([true, false])('drops playback echo delivered with current playback %s', async playing => {
    const { onSubmit, startsBefore } = await bargeWith('the build failed because of a missing dependency', {
      playing,
      duringPlayback: true
    })

    // The mic re-arms for a real turn…
    await waitFor(() => expect(micHandle.start.mock.calls.length).toBeGreaterThan(startsBefore))
    // …and only the kickoff turn was ever submitted.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit).not.toHaveBeenCalledWith('the build failed because of a missing dependency')
    // The "user interrupted" latch is cleared so a later genuine turn isn't annotated.
    expect(takeVoicePlaybackInterrupted).toHaveBeenCalledTimes(1)
  })

  it.each([true, false])('submits a genuine playback interjection with current playback %s', async playing => {
    const { onSubmit } = await bargeWith('actually can you also check my calendar for tomorrow', {
      playing,
      duringPlayback: true
    })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('actually can you also check my calendar for tomorrow'))
    expect(takeVoicePlaybackInterrupted).not.toHaveBeenCalled()
  })

  it('does not apply the guard to a generation-phase trip (nothing audible to echo)', async () => {
    const { onSubmit } = await bargeWith('the build failed because of a missing dependency', { playing: false })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('the build failed because of a missing dependency'))
  })

  /** Kick off a turn, then let its reply start speaking (status `speaking`). */
  const speakReply = async (transcript: string, replyText = spokenReply) => {
    $autoSpeakReplies.set(true)
    const convo = renderConversation({
      pendingResponse: () => (replyReady ? { id: 'reply-1', pending: false, text: replyText } : null),
      transcript
    })

    await act(async () => {
      await convo.hook.result.current.start()
    })
    await enterThinking(convo.hook)
    replyReady = true
    convo.hook.rerender({ busy: false })

    return convo
  }

  // Nothing speaks from a composer that is gone. A reply still starting used to outlive the
  // hook: in the app it could speak after the composer closed, and here it took the next
  // case's queued playback stub (the echo-guard flakes on main).
  it('a reply still starting when the composer unmounts never speaks', async () => {
    let resolveStream: (session: null) => void = () => undefined
    startSpeechStreamMock.mockImplementationOnce(() => new Promise<null>(resolve => (resolveStream = resolve)))

    const { hook } = await speakReply('anything')

    await waitFor(() => expect(startSpeechStreamMock).toHaveBeenCalledTimes(1))
    const spokenBefore = playSpeechTextMock.mock.calls.length
    hook.unmount()
    // No stream backend: the reply would fall back to sentence-by-sentence playback.
    await act(async () => {
      resolveStream(null)
      await new Promise(resolve => setTimeout(resolve, 300))
    })

    expect(playSpeechTextMock).toHaveBeenCalledTimes(spokenBefore)
  })

  /** What the playback layer records for one sentence whose audio really
   *  started: `speaking`, an audible span for that text, then the end. */
  const playSentence = (text: string) => {
    $voicePlayback.set({ ...$voicePlayback.get(), status: 'speaking' })
    markSpeechAudible(text)()
    $voicePlayback.set({ ...$voicePlayback.get(), status: 'idle' })
  }

  const firstSentence = "Sure, here's a summary of what we found."
  const lastSentence = "I've already gone ahead and regenerated it, and the tests are passing again locally."

  // HADESK-565: the barge recorder's pre-roll holds the sentences that already
  // played, so a trip between two sentences (nothing playing that instant)
  // still transcribes the reply's own words. Before any audio played (slow TTS
  // setup) there is nothing to echo, and the same words are a real turn.
  it.each<[string, boolean]>([
    ['after a sentence played', true],
    ['while TTS setup is still pending', false]
  ])('a trip between sentences %s drops reply echo: %s', async (_label, audioPlayed) => {
    // The next sentence never resolves, so the loop stays in `speaking`.
    playSpeechTextMock.mockImplementationOnce(() => new Promise<boolean>(() => {}))

    const echo = "I've already gone ahead and regenerated it and the test are passing again"
    const { hook, onSubmit, onTranscribeAudio } = await speakReply(echo)

    await waitFor(() => expect(hook.result.current.status).toBe('speaking'))

    if (audioPlayed) {
      act(() => playSentence(lastSentence))
    }

    const monitor = monitorCalls.at(-1)

    act(() => {
      monitor?.onSpeech(false)
    })
    await act(async () => {
      monitor?.onUtterance?.(new Blob(['e'], { type: 'audio/webm' }))
    })
    await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalledTimes(2))

    if (audioPlayed) {
      // The dropped echo resumes the loop: `idle` for one render, then the mic re-arms
      // (`listening`). Polling for the transient `idle` alone races the re-arm.
      await waitFor(() => expect(['idle', 'listening']).toContain(hook.result.current.status))
      expect(onSubmit).not.toHaveBeenCalledWith(echo)
    } else {
      await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(echo))
    }
  })

  // HADESK-565: a take that opens right after playback ends still hears the
  // reply's tail over speakers; genuine short answers in the same spot are kept,
  // even when the reply itself was that word.
  it.each<[string, string, boolean]>([
    ["and the test are passing again locally. I've already gone ahead", spokenReply, false],
    ['yes', spokenReply, true],
    ['yes', 'Yes.', true]
  ])('post-playback take %j after reply %j is submitted: %s', async (transcript, replyText, submitted) => {
    playSpeechTextMock.mockImplementationOnce(async () => {
      playSentence(replyText)

      return true
    })

    const { hook, onSubmit, onTranscribeAudio } = await speakReply(transcript, replyText)

    // The reply finishes playing and the loop re-opens the mic.
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))

    micHandle.stop.mockResolvedValueOnce({
      audio: new Blob(['t'], { type: 'audio/webm' }),
      durationMs: 1_200,
      heardSpeech: true,
      speechStartedAt: Date.now()
    })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalledTimes(2))

    if (submitted) {
      await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(transcript))
    } else {
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      expect(onSubmit).not.toHaveBeenCalledWith(transcript)
    }
  })

  // HADESK-565 review: only text whose audio started may suppress. One played
  // sentence does not make the queued remainder audible, so a user who says
  // words from a sentence that never played is heard: in a sentence gap, while
  // the reply is still speaking, and after a synthesis stall longer than the
  // recorder's pre-roll (nothing audible in the capture at all).
  it.each<[boolean, number]>([
    [false, 0],
    [true, 0],
    [true, 6_000]
  ])(
    'a trip after only the first sentence played keeps words from the rest (during playback %s, gap %i ms)',
    async (duringPlayback, gapMs) => {
      playSpeechTextMock.mockImplementationOnce(() => new Promise<boolean>(() => {}))

      const said = 'the build failed because of a missing dependency'
      const { hook, onSubmit, onTranscribeAudio } = await speakReply(said)

      await waitFor(() => expect(hook.result.current.status).toBe('speaking'))
      act(() => playSentence(firstSentence))
      vi.setSystemTime(Date.now() + gapMs)

      const monitor = monitorCalls.at(-1)

      act(() => {
        monitor?.onSpeech(duringPlayback)
      })
      await act(async () => {
        monitor?.onUtterance?.(new Blob(['e'], { type: 'audio/webm' }))
      })
      await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalledTimes(2))
      await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(said))
    }
  )

  // HADESK-565 review: the post-playback window is measured from when speech
  // was captured, not when the mic opened. The mic re-opens right after the
  // question; the user answers eight seconds later, in the reply's own words.
  it.each<[string, number, boolean]>([
    ['at mic open', 0, false],
    ['eight seconds later', 8_000, true]
  ])('a take whose speech starts %s (+%i ms) after the reply is submitted: %s', async (_label, onsetMs, submitted) => {
    const question = 'Should I use the staging server or production?'
    const answer = 'Use the staging server'

    playSpeechTextMock.mockImplementationOnce(async () => {
      playSentence(question)

      return true
    })

    const { hook, onSubmit, onTranscribeAudio } = await speakReply(answer, question)

    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    const openedAt = Date.now()

    vi.setSystemTime(openedAt + onsetMs + 1_000)
    micHandle.stop.mockResolvedValueOnce({
      audio: new Blob(['t'], { type: 'audio/webm' }),
      durationMs: onsetMs + 1_000,
      heardSpeech: true,
      speechStartedAt: openedAt + onsetMs
    })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalledTimes(2))

    if (submitted) {
      await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(answer))
    } else {
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      expect(onSubmit).not.toHaveBeenCalledWith(answer)
    }
  })
})

// #44263 — the "Read replies aloud" toggle ($autoSpeakReplies, the store the
// settings toggle writes, seeded once from voice.auto_tts) must govern the
// voice-conversation loop too: with it off, Voice Chat runs STT-only and the
// reply stays text on screen — no TTS stream or sentence playback is started
// for it, and the loop re-arms the mic for the next turn.
describe('useVoiceConversation honors the read-aloud toggle (#44263)', () => {
  let replyReady: boolean

  beforeEach(() => {
    replyReady = false
    vi.clearAllMocks()
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
  })

  afterEach(() => {
    $autoSpeakReplies.set(false)
    cleanup()
  })

  const driveOneTurn = async () => {
    const { hook, onSubmit, onBusyChange, reply } = renderConversation({
      pendingResponse: () => (replyReady ? reply : null)
    })

    await act(async () => {
      await hook.result.current.start()
    })
    await enterThinking(hook)

    // The reply lands (still busy), then the turn completes — the order the
    // real app produces: streaming reply text arrives before busy clears.
    replyReady = true
    onBusyChange.current(false)

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))

    return { hook }
  }

  it('a call speaks its reply even with read-aloud off (the pref governs typed chats)', async () => {
    $autoSpeakReplies.set(false)

    await driveOneTurn()

    await waitFor(() => expect(startSpeechStreamMock).toHaveBeenCalled())
    await waitFor(() => expect(playSpeechTextMock).toHaveBeenCalled())
  })

  it('opens the live speech stream when read-aloud is on', async () => {
    $autoSpeakReplies.set(true)

    await driveOneTurn()

    await waitFor(() => expect(startSpeechStreamMock).toHaveBeenCalled())

    // The mocked stream session resolves null, so the loop falls back to
    // per-sentence playback — that too is TTS for the reply.
    await waitFor(() => expect(playSpeechTextMock).toHaveBeenCalled())
  })

  it('opens Voice settings on the calling tile’s connection and profile', async () => {
    const scope = { ...MAIN_COMPOSER_SCOPE, connectionId: 'bot-host', profile: 'research' }
    voiceConfig.value = { stt: { mode: 'relay' }, tts: { mode: 'relay', available: false } }
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    try {
      const { result } = renderHook(
        () => ({
          location: useLocation(),
          call: useVoiceConversation({
            busy: false,
            consumePendingResponse: vi.fn(),
            enabled: true,
            onSubmit: vi.fn(),
            onTranscribeAudio: vi.fn(),
            pendingResponse: () => null
          })
        }),
        {
          wrapper: ({ children }) => (
            <MemoryRouter initialEntries={['/chat']}>
              <ComposerScopeProvider value={scope}>
                {children}
                <VoiceSpeechFailureNotice />
              </ComposerScopeProvider>
            </MemoryRouter>
          )
        }
      )

      await act(async () => {
        await result.current.call.start()
      })
      fireEvent.click(await screen.findByRole('button', { name: 'Voice settings' }))
      expect(result.current.location.pathname).toBe('/settings')
      expect(Object.fromEntries(new URLSearchParams(result.current.location.search))).toMatchObject({
        tab: 'config:voice',
        connection: scope.connectionId,
        agentProfile: scope.profile
      })
    } finally {
      voiceConfig.value = null
      $voiceSpeechFailure.set(null)
    }
  })

  it('says at call start that the agent has no voice, and answers in text without trying TTS', async () => {
    $autoSpeakReplies.set(true)
    voiceConfig.value = { stt: { mode: 'relay' }, tts: { mode: 'relay', available: false } }
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    try {
      await driveOneTurn()
      await waitFor(() => expect($voiceSpeechFailure.get()?.reason).toBe('unavailable'))

      expect(startSpeechStreamMock).not.toHaveBeenCalled()
      expect(playSpeechTextMock).not.toHaveBeenCalled()
    } finally {
      voiceConfig.value = null
      $voiceSpeechFailure.set(null)
    }
  })
})

// #123357 Part 1 — when a barge capture genuinely cannot submit (live busy
// never clears within the settle window), the transcript must still reach the
// composer instead of vanishing: it is parked in the input so the user sees
// and can send it, and the loop goes back to listening.
describe('useVoiceConversation parks an undeliverable barge transcript (#123357)', () => {
  const parkText = vi.fn()
  const focusInput = vi.fn()

  beforeEach(() => {
    monitorCalls.length = 0
    vi.clearAllMocks()
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
  })

  afterEach(cleanup)

  it('parks the transcript in the composer when live busy never clears', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    parkText.mockClear()
    focusInput.mockClear()

    const submitted: string[] = []
    const transcriptions: string[] = ['kick off the task', 'what about the other approach']

    const hook = renderHook(
      ({ busy }: HookProps) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          focusInput,
          onSubmit: async text => {
            submitted.push(text)
            // Mirrors the real wiring: a submitted turn makes the agent busy
            // (renderConversation's onBusyChange), so the drive effect arms
            // the full-duplex monitor for the generation phase.
            hook.rerender({ busy: true })
          },
          onTranscribeAudio: async () => transcriptions.shift() ?? '',
          parkText,
          pendingResponse: () => null
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))

    micHandle.stop.mockResolvedValueOnce({
      audio: new Blob(['q'], { type: 'audio/webm' }),
      durationMs: 900,
      heardSpeech: true
    })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    expect(submitted).toEqual(['kick off the task'])

    // The turn stays busy the whole time; the monitor is armed mid-generation
    // by the drive effect above (busy=true while status is 'thinking').
    await waitFor(() => expect(monitorCalls.length).toBeGreaterThan(0))

    const monitor = monitorCalls.at(-1)

    act(() => {
      monitor?.onSpeech(false)
    })

    // The interrupt never settles: busy stays true through the whole window.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6_000)
    })
    await act(async () => {
      await monitor?.onUtterance?.(new Blob(['barge'], { type: 'audio/webm' }))
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6_000)
    })

    expect(parkText).toHaveBeenCalledTimes(1)
    expect(parkText).toHaveBeenCalledWith('what about the other approach')
    expect(focusInput).toHaveBeenCalled()
    expect(submitted).toEqual(['kick off the task'])

    vi.useRealTimers()
  })
})

describe('useVoiceConversation barge-in recovery, playback cancellation, and repetition guard (#164446)', () => {
  beforeEach(() => {
    monitorCalls.length = 0
    vi.clearAllMocks()
    $autoSpeakReplies.set(true)
    $bargeInEnabled.set(true)
    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
    micHandle.start.mockResolvedValue(undefined)
    micHandle.stop.mockResolvedValue(null)
    startSpeechStreamMock.mockReset().mockResolvedValue(null)
    playSpeechTextMock.mockReset().mockResolvedValue(true)
    stopVoicePlayback.mockReset().mockImplementation(() => {
      const current = $voicePlayback.get()
      $voicePlayback.set({ ...current, sequence: current.sequence + 1, status: 'idle' })
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    cleanup()
  })

  it('recovers from a pre-speech barge monitor failure by retrying and interrupts cleanly afterwards', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    let reply: { id: string; pending: boolean; text: string } | null = null
    const { hook, onBusyChange, onSubmit } = renderConversation({
      pendingResponse: () => reply,
      transcript: 'actually switch topics'
    })

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    // First monitor fails before speech detection.
    act(() => {
      monitorCalls[0]?.onFailure?.()
    })

    // Retry re-arms the monitor after the brief settle delay.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(monitorCalls).toHaveLength(2)
    expect(notify).not.toHaveBeenCalled()

    // Recovered monitor detects speech during playback and captures the interruption.
    let resolveSpeech!: (value: 'done' | 'fallback') => void
    startSpeechStreamMock.mockResolvedValueOnce({
      append: vi.fn(),
      done: new Promise<'done' | 'fallback'>(resolve => {
        resolveSpeech = resolve
      }),
      finish: vi.fn()
    })

    reply = { id: 'reply-recover', pending: false, text: 'Long answer that will be interrupted.' }
    act(() => {
      onBusyChange.current(false)
    })
    await waitFor(() => expect(startSpeechStreamMock).toHaveBeenCalledOnce())

    act(() => {
      monitorCalls[1]?.onSpeech(true)
      resolveSpeech('done')
    })

    expect(stopVoicePlayback).toHaveBeenCalled()
    expect(playSpeechTextMock).not.toHaveBeenCalled()

    await act(async () => {
      await monitorCalls[1]?.onUtterance?.(new Blob(['interruption'], { type: 'audio/webm' }))
    })

    expect(onSubmit).toHaveBeenLastCalledWith('actually switch topics')
  })

  it('warns once when the barge monitor fails persistently before speech detection', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    const { hook } = renderConversation()

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    act(() => {
      monitorCalls[0]?.onFailure?.()
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(monitorCalls).toHaveLength(2)

    // Retry also fails: surface a clear warning instead of silently dropping barge-in.
    act(() => {
      monitorCalls[1]?.onFailure?.()
    })

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({
        id: 'voice-barge-in-unavailable',
        kind: 'warning',
        message: 'barge-in unavailable'
      })
    )
    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('does not restart the old reply via fallback when a stream resolves fallback after barge-in', async () => {
    let reply: { id: string; pending: boolean; text: string } | null = null
    let resolveStream!: (value: 'done' | 'fallback') => void

    startSpeechStreamMock.mockResolvedValueOnce({
      append: vi.fn(),
      done: new Promise<'done' | 'fallback'>(resolve => {
        resolveStream = resolve
      }),
      finish: vi.fn()
    })

    const consumePendingResponse = vi.fn(() => {
      reply = null
    })

    const { hook, onBusyChange, onSubmit } = renderConversation({
      consumePendingResponse,
      pendingResponse: () => reply,
      transcript: 'stop and check logs instead'
    })

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    reply = { id: 'reply-direct', pending: false, text: 'Old reply that must never restart.' }
    act(() => {
      onBusyChange.current(false)
    })
    await waitFor(() => expect(startSpeechStreamMock).toHaveBeenCalledOnce())

    // Simulate a barge interrupting while stream setup/synthesis resolves 'fallback'.
    act(() => {
      monitorCalls[0]?.onSpeech(true)
      resolveStream('fallback')
    })

    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    expect(playSpeechTextMock).not.toHaveBeenCalled()

    await act(async () => {
      await monitorCalls[0]?.onUtterance?.(new Blob(['interruption'], { type: 'audio/webm' }))
    })

    expect(playSpeechTextMock).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenLastCalledWith('stop and check logs instead')
  })

  it('cancels queued fallback sentences immediately on barge-in without replaying the old reply', async () => {
    let reply: { id: string; pending: boolean; text: string } | null = null
    let resolveSentence1!: (value: boolean) => void

    playSpeechTextMock.mockImplementationOnce(
      () =>
        new Promise<boolean>(resolve => {
          resolveSentence1 = resolve
        })
    )

    const consumePendingResponse = vi.fn(() => {
      reply = null
    })

    const { hook, onBusyChange, onSubmit } = renderConversation({
      consumePendingResponse,
      pendingResponse: () => reply,
      transcript: 'skip that and summarize'
    })

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    reply = {
      id: 'reply-multi',
      pending: false,
      text: 'First sentence playing now. Second sentence queued right behind it.'
    }
    act(() => {
      onBusyChange.current(false)
    })
    await waitFor(() => expect(playSpeechTextMock).toHaveBeenCalledTimes(1))

    // Interrupt mid-sentence 1: current playback stops and sentence 2 must never start.
    act(() => {
      monitorCalls[0]?.onSpeech(true)
      resolveSentence1(false)
    })

    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    expect(playSpeechTextMock).toHaveBeenCalledTimes(1)

    await act(async () => {
      await monitorCalls[0]?.onUtterance?.(new Blob(['interruption'], { type: 'audio/webm' }))
    })

    expect(playSpeechTextMock).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenLastCalledWith('skip that and summarize')
  })

  it('does not start speaking a late partial reply after a generation-phase barge-in', async () => {
    let reply: { id: string; pending: boolean; text: string } | null = null
    const { hook, onBusyChange, onSubmit } = renderConversation({
      pendingResponse: () => reply,
      transcript: 'actually do the second option'
    })

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    act(() => {
      monitorCalls[0]?.onSpeech(false)
    })

    // A partial reply from the interrupted generation lands before onInterrupt finishes.
    reply = { id: 'reply-stale-partial', pending: true, text: 'Starting the first option now.' }
    act(() => {
      onBusyChange.current(false)
    })

    expect(startSpeechStreamMock).not.toHaveBeenCalled()
    expect(playSpeechTextMock).not.toHaveBeenCalled()

    await act(async () => {
      await monitorCalls[0]?.onUtterance?.(new Blob(['interruption'], { type: 'audio/webm' }))
    })

    expect(onSubmit).toHaveBeenLastCalledWith('actually do the second option')
  })

  it('drops repetitive background-video transcripts without submitting a turn and re-arms listening', async () => {
    const onSubmit = vi.fn()
    const onTranscribeAudio = vi.fn(async () => "I'll be right back. ".repeat(24))

    const hook = renderHook(
      ({ busy }: HookProps) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onSubmit,
          onTranscribeAudio,
          pendingResponse: () => null
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))

    micHandle.stop.mockResolvedValueOnce({
      audio: new Blob(['bg-video'], { type: 'audio/webm' }),
      durationMs: 3_000,
      heardSpeech: true
    })

    await act(async () => {
      hook.result.current.stopTurn()
    })

    await waitFor(() => expect(micHandle.start).toHaveBeenCalledTimes(2))
    expect(onSubmit).not.toHaveBeenCalled()
    expect(hook.result.current.status).toBe('listening')
  })

  it('drops repetitive transcripts captured on barge-in and clears the interruption latch', async () => {
    const { hook, onBusyChange, onSubmit } = renderConversation({
      transcript: 'Thank you for watching. '.repeat(15)
    })

    await enterThinking(hook)
    await waitFor(() => expect(monitorCalls).toHaveLength(1))

    act(() => {
      monitorCalls[0]?.onSpeech(true)
      onBusyChange.current(false)
    })

    takeVoicePlaybackInterrupted.mockClear()

    await act(async () => {
      await monitorCalls[0]?.onUtterance?.(new Blob(['bg-loop'], { type: 'audio/webm' }))
    })

    expect(takeVoicePlaybackInterrupted).toHaveBeenCalledOnce()
    expect(onSubmit).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  })
})

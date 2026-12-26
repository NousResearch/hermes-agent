import { useCallback, useEffect, useRef, useState } from 'react'

import type { OwnerScope } from '@/api/client'
import { type ResolvedOwner, resolveOwnerNow } from '@/hermes'
import { useI18n } from '@/i18n'
import { IncrementalSpeechSentenceBuffer } from '@/lib/speech-text'
import { syncSttLease, VOICE_INPUT_LEASE } from '@/lib/stt-lease'
import { startThinkingSound, stopThinkingSound } from '@/lib/thinking-sound'
import { cachedVoiceAck, warmVoiceAcks } from '@/lib/voice-ack-cache'
import { audibleSpeechBetween } from '@/lib/voice-audible-speech'
import { monitorSpeechDuringPlayback } from '@/lib/voice-barge-in'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import {
  isVoiceReplyAudible,
  markVoicePlaybackInterrupted,
  playSpeechText,
  silenceVoicePlayback,
  type SpeechStreamSession,
  startSpeechStream,
  stopVoicePlayback,
  takeVoicePlaybackInterrupted
} from '@/lib/voice-playback'
import { clearVoiceSpeechFailure, reportVoiceSpeechUnavailable } from '@/lib/voice-speech-failure'
import { isVoiceStopCommand, isVoiceTaskCancel } from '@/lib/voice-stop-word'
import { createVoiceTurnClock, type VoiceTurnClock } from '@/lib/voice-timing'
import { isRepetitiveTranscriptHallucination } from '@/lib/voice-transcript-guard'
import { isTtsEcho, MIN_FRAGMENT_LENGTH_FOR_ECHO } from '@/lib/voice-tts-echo'
import { notify, notifyError } from '@/store/notifications'
import { $voicePlayback } from '@/store/voice-playback'
import { $bargeInEnabled, $bargeInThresholdMultiplier, $voiceSilenceMs } from '@/store/voice-prefs'
import type { VoicePrompts } from '@/store/voice-prompts'

import { useComposerScope } from '../scope'

import { type MicRecording, useMicRecorder } from './use-mic-recorder'
import { useVoiceAcknowledgement } from './use-voice-acknowledgement'
import {
  type ConversationListener,
  createConversationListener,
  type ListenTake,
  transcribeListenTake
} from './voice-conversation-listener'
import { owedNothing, submitSaid, userBeingHeard, waitsForUnheardAnswer } from './voice-conversation-owed'
import {
  boundVoiceResponse,
  feedVoiceConversationSpeech,
  type PendingVoiceResponse,
  useSpokenReply
} from './voice-conversation-speech'

export type ConversationStatus = 'idle' | 'listening' | 'transcribing' | 'thinking' | 'speaking'

interface VoiceConversationOptions {
  /** The tool Hermes is running right now (the spoken acknowledgement's kind). */
  activeToolLabel?: () => null | string
  /** How many spoken-aside rows the chat holds (`ChatMessage.voiceAside`): an aside's follow-up adds one. */
  asideRows?: () => number
  busy: boolean
  enabled: boolean
  onFatalError?: () => void
  /** Interrupt the in-flight agent turn (the same seam as the Stop button).
   *  Fired when the user speaks while the model is still generating. */
  onInterrupt?: () => Promise<void> | void
  onStopWord?: () => void
  /** Hand words said while a turn runs to that turn (a side question, "how's it going?") instead of
   *  interrupting it; false when the turn refused them. */
  onAside?: (text: string) => Promise<boolean> | boolean
  /** Submit what the user said. `followsUnheardAnswer`: they said it as the turn finished and its
   *  answer was never heard, so the turn it starts answers again (voice-conversation-owed.ts). */
  onSubmit: (text: string, followsUnheardAnswer?: boolean) => Promise<void> | void
  /** The voice starts a line that is not the reply (acknowledgement, progress, "Got it, adding
   *  that."): where to show it once its audio starts (bound now, to the chat on screen), or null.
   *  Shown in the chat only (store/voice-spoken-lines.ts), never submitted. */
  beginSpokenLine?: () => null | ((text: string) => void)
  /** A clarify question or approval the turn is blocked on: asked aloud, the next words answer it. */
  voicePrompts?: VoicePrompts
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner) => Promise<string>
  pendingResponse: () => PendingVoiceResponse | null
  consumePendingResponse: () => void
  /** Surface a transcript that cannot be delivered as a turn (live busy never
   *  settled): park it in the composer input and focus it, so a spoken
   *  interruption is never silently dropped (#123357). */
  parkText?: (text: string) => void
  focusInput?: () => void
  /** Awaited right before the mic is opened. Used to let the wake-word listener
   *  fully release the capture device first, so the two never contend. */
  beforeMicOpen?: () => Promise<void> | void
  /** The agent the call was pinned to when it started (null: none pinned, the scope's owner), or
   *  false once the composer no longer resolves to it: that call is ending, so it starts nothing. */
  callOwner?: () => false | null | OwnerScope
}

/**
 * One voice conversation, from start() to end(). Its STT owner is resolved
 * once at start and used for every warm-up, transcription and the final
 * release. `warmup` is the latest listening start's warm-up: transcription
 * awaits it so a cold model load never runs inside the transcription
 * request's decode budget (#105955).
 */
interface Conversation {
  owner: ResolvedOwner
  /** This call talks back; false only once the agent reports it has no usable voice. */
  speaks: boolean
  warmup: Promise<void>
}

/** How long a barge-triggered interrupt may take to settle before we submit
 *  the captured utterance anyway. */
const INTERRUPT_SETTLE_TIMEOUT_MS = 5_000

/** A take whose level meter died is sent to STT (the meter can't say whether
 *  it heard speech) unless it is shorter than this. */
const METER_FAILURE_MIN_CLIP_MS = 750

/** A listening take that opens this soon after a reply finished playing can
 *  still hear it: speaker latency (Bluetooth, the OS mixer) and room reverb
 *  keep the reply's last words audible after playback reports done. Such a
 *  take is checked against that reply with the barge-in echo guard. */
const POST_PLAYBACK_ECHO_WINDOW_MS = 3_000

/** The barge recorder's pre-roll cap (voice-barge-in PRE_ROLL_RESTART_MS): a
 *  capture can hold audio from this long before the trip. */
const BARGE_ECHO_WINDOW_MS = 5_000

/** A take whose transcript is reply audio that was audible just before the
 *  take heard it (its tail over speakers), not something the user said. Only
 *  text whose playback actually started counts (voice-audible-speech), and
 *  the window is measured from when speech was captured, not when the mic
 *  opened: an answer given 8 s into a take is the user's, whatever it says. */
function heardOwnReply(transcript: string, take: MicRecording, takeEndedAt: number) {
  // A short answer is never treated as echo here, even when the reply was the
  // same word ("Yes." → "yes"): that is a genuine reply, not the tail.
  if (transcript.trim().length < MIN_FRAGMENT_LENGTH_FOR_ECHO) {
    return false
  }

  // Unknown onset (dead meter, forced take): only a take that ENDED inside
  // the window is certain to have been captured inside it.
  const heardAt = take.speechStartedAt ?? takeEndedAt
  const audible = audibleSpeechBetween(heardAt - POST_PLAYBACK_ECHO_WINDOW_MS, heardAt)

  return Boolean(audible) && isTtsEcho(transcript, audible)
}

/** `heardSpeech` comes from the level meter alone. When the meter died
 *  (AudioContext device error) it is unknown, not false — let STT judge the
 *  clip instead of silently dropping the turn (#75329). */
function isTranscribable(result: MicRecording | null, forceTranscribe: boolean): result is MicRecording {
  if (!result) {
    return false
  }

  return (
    result.heardSpeech ||
    forceTranscribe ||
    (Boolean(result.meterFailed) && result.durationMs >= METER_FAILURE_MIN_CLIP_MS)
  )
}

/** Back-to-back takes with a dead meter mean the device isn't recovering;
 *  stop and say so rather than re-arm forever. */
const METER_FAILURE_LIMIT = 2

/** How many times to retry a barge-in monitor that fails before detecting
 *  speech before warning that voice interruptions are unavailable. */
const BARGE_MONITOR_MAX_RETRIES = 1

/** Short delay before retrying a failed barge-in monitor so audio teardown
 *  or a transient device route change can settle first. */
const BARGE_MONITOR_RETRY_DELAY_MS = 250

/** Sustained-speech window for hands-free listening so steady background video
 *  or transient clicks do not latch speech on a single frame. */
const HANDS_FREE_SUSTAINED_SPEECH_MS = 240

function isIgnoredVoiceTranscript(transcript: string): boolean {
  return !transcript || isRepetitiveTranscriptHallucination(transcript)
}

/** After a bare stop phrase the loop listens this long for more words before
 *  ending the chat: "Stop. Actually, …" is an interruption plus a new request,
 *  and a pause after "Stop." must not end the call. */
const STOP_FOLLOW_UP_MS = 1_500

/** Idle listening take with no speech before it re-arms. */
const IDLE_LISTEN_MS = 12_000

/** Wait until the turn stops being busy, or the timeout passes. */
async function whileBusy(busy: { current: boolean }, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs

  while (busy.current && Date.now() < deadline) {
    await new Promise(resolve => window.setTimeout(resolve, 100))
  }
}

type VoiceCopy = ReturnType<typeof useI18n>['t']['notifications']['voice']

/** The progress lines said while a long tool runs, by kind: its first line and the one after it. */
const voiceProgressCopy = (voiceCopy: VoiceCopy) =>
  ({
    code: [voiceCopy.progressCode, voiceCopy.progressCodeLater],
    default: [voiceCopy.progressDefault, voiceCopy.progressDefaultLater],
    read: [voiceCopy.progressRead, voiceCopy.progressReadLater],
    search: [voiceCopy.progressSearch, voiceCopy.progressSearchLater]
  }) as const

/** Play a cached acknowledgement line; once its audio starts, mark the turn's timing and show
 *  the line where it was bound when it began (`show`). */
function speakVoiceAck(
  text: string,
  owner: OwnerScope,
  ackLines: readonly string[],
  timing: VoiceTurnClock,
  show: null | ((text: string) => void)
): Promise<boolean> {
  return playSpeechText(text, {
    ...owner,
    onFirstAudio: () => {
      timing.mark('ack_play')
      show?.(text)
    },
    prerendered: () => cachedVoiceAck(text, owner, ackLines),
    source: 'voice-conversation'
  })
}

/** How often a voice conversation looks for a card (clarify, approval) to ask aloud. */
const VOICE_PROMPT_POLL_MS = 300

/** A reply is coming out of the speakers right now, not muted for a talk-over (voice-barge-in). */
const replyAudible = () => isVoiceReplyAudible()

/** A call always talks back ("Read replies aloud" governs typed chats only, Teknium ruling). Only
 *  an agent with no usable voice (text_to_speech unavailable) turns this call text-only, and the
 *  call says so once, with the fix one click away, never a silently text-only call. */
function whenCallCannotSpeak(call: { current: Conversation | null }): void {
  const conversation = call.current

  if (!conversation) {
    return
  }

  void fetchVoiceClientConfigFor(conversation.owner)
    .then(config => {
      if (call.current === conversation && config?.tts.available === false) {
        conversation.speaks = false
        reportVoiceSpeechUnavailable(conversation.owner)
      }
    })
    .catch(() => undefined)
}

export function useVoiceConversation({
  activeToolLabel,
  asideRows,
  busy,
  enabled,
  onFatalError,
  onInterrupt,
  onStopWord,
  onAside,
  onSubmit,
  beginSpokenLine,
  voicePrompts,
  onTranscribeAudio,
  pendingResponse: pendingReply,
  consumePendingResponse,
  parkText,
  focusInput,
  beforeMicOpen,
  callOwner
}: VoiceConversationOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const { handle, levelStore } = useMicRecorder(voiceCopy)
  // What is spoken of the reply, and the answer an aside's follow-up may say again (useSpokenReply).
  const spokenSources = { activeToolLabel, asideRows, busy, pendingReply, voiceCopy }
  const { held, holdForAside, pendingResponse } = useSpokenReply(spokenSources)
  // One shared mic + live-STT plumbing for the hook's lifetime; each
  // conversation opens the mic on its first listen and releases it at End.
  const listenerRef = useRef<ConversationListener | null>(null)
  listenerRef.current ??= createConversationListener(replyAudible)
  const listener = listenerRef.current
  // The live listening take and the barge capture's take, if any.
  const takeRef = useRef<ListenTake | null>(null)
  const bargeTakeRef = useRef<ListenTake | null>(null)
  const stopBargePcmRef = useRef<(() => void) | null>(null)
  // A bare stop phrase was heard: the next take decides between ending the
  // chat (nothing more said) and handling what followed.
  const stopPendingRef = useRef(false)
  // The scope's session owner (a Bot's own connection + profile) picks the TTS
  // voice; a ref keeps the long-lived turn closures below reading the current
  // value.
  const { connectionId: ownerConnectionId, profile: ownerProfile } = useComposerScope()
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  const [status, setStatus] = useState<ConversationStatus>('idle')
  const [muted, setMuted] = useState(false)
  const turnTimeoutRef = useRef<number | null>(null)
  const pendingStartRef = useRef(false)
  const turnClosingRef = useRef(false)
  const meterFailuresRef = useRef(0)
  const awaitingSpokenResponseRef = useRef(false)
  // The live conversation. Every await in a turn is followed by a check that
  // it is still this one: end() and unmount clear it (and a new start()
  // replaces it), so a warm-up or transcript settling afterwards cannot
  // transcribe, submit, or move status.
  const conversationRef = useRef<Conversation | null>(null)
  const responseIdRef = useRef<string | null>(null)
  // The reply text already fed to the live speech session.
  const spokenSourceRef = useRef('')
  const speechSessionRef = useRef<null | SpeechStreamSession>(null)
  const stopBargeMonitorRef = useRef<(() => void) | null>(null)
  const bargeMonitorRetryTimerRef = useRef<number | null>(null)
  const bargeMonitorFailuresRef = useRef(0)
  const bargeMonitorWarnedRef = useRef(false)
  const bargeCapturePendingRef = useRef(false)
  const bargedRef = useRef(false)
  // Reply text that was playing when the barge tripped ('' for a
  // generation-phase trip: nothing audible, so nothing to echo).
  const bargeEchoTextRef = useRef('')
  // When the current reply's playback began (null: none), so a barge can tell
  // whether the playback layer attributed any of this reply's audio to text.
  const replySpeechStartedAtRef = useRef<null | number>(null)
  const speechStartSequenceRef = useRef(0)
  const enabledRef = useRef(enabled)
  const mutedRef = useRef(muted)
  const busyRef = useRef(busy)
  const statusRef = useRef<ConversationStatus>('idle')
  const wasEnabledRef = useRef(enabled)
  const onStopWordRef = useRef(onStopWord)
  const onInterruptRef = useRef(onInterrupt)
  // `submitVoiceTurn` (the composer's real `onSubmit`) re-creates per render
  // and its busy guard captures THAT render's state; the barge monitor arms
  // once per turn, so `submitCapturedUtterance` can outlive the render that
  // created it and would otherwise hold that stale submit forever. Read the
  // latest callback at call time, mirroring `onInterruptRef` (#123357).
  const onSubmitRef = useRef(onSubmit)
  const onAsideRef = useRef(onAside)
  onAsideRef.current = onAside
  const voicePromptsRef = useRef(voicePrompts)
  voicePromptsRef.current = voicePrompts
  // The card asked aloud (its key): the next utterance answers it.
  const askedPromptRef = useRef<null | string>(null)

  /** The utterance answers the card asked aloud: true when it did (nothing else may use it). */
  const answerAskedPrompt = useCallback(async (transcript: string): Promise<boolean> => {
    const prompts = voicePromptsRef.current
    const prompt = prompts?.pending() ?? null

    if (!prompts || !prompt || prompt.key !== askedPromptRef.current) {
      return false
    }

    return prompts.answer(prompt, transcript).catch(() => false)
  }, [])
  // The barge capture tripped while the turn was still running: its words go to that turn.
  const bargedMidTurnRef = useRef(false)
  const owedRef = useRef(owedNothing())
  // Per-turn latency marks (lib/voice-timing.ts): the listen take's timing
  // becomes the current turn when the take closes and stays open through the
  // spoken reply.
  const timingRef = useRef<null | VoiceTurnClock>(null)
  timingRef.current ??= createVoiceTurnClock()
  const timing = timingRef.current

  // Instant spoken acknowledgement before tool work / a slow first sentence
  // (lib/voice-acknowledgement.ts). Played through the normal playback layer,
  // so barge-in and the echo guard see it like reply audio.
  // The lines are pre-synthesized at start() and played from memory (lib/voice-ack-cache.ts).
  const ackCopy = () => ({ code: voiceCopy.ackCode, default: voiceCopy.ackDefault, web: voiceCopy.ackWeb })

  const progressCopy = () => voiceProgressCopy(voiceCopy)

  // Every cached line: the acknowledgements, the long-tool progress lines and the steer confirm.
  const ackLines = () => [...Object.values(ackCopy()), ...Object.values(progressCopy()).flat(), voiceCopy.ackSteer]

  const { gate: ackGate, $phase: $ackPhase } = useVoiceAcknowledgement({
    activeTool: () => activeToolLabel?.() ?? null,
    copy: ackCopy,
    progressCopy,
    steerCopy: () => voiceCopy.ackSteer,
    hasReplyText: () => responseIdRef.current !== null || pendingResponse() !== null,
    speak: text => speakVoiceAck(text, ownerRef.current, ackLines(), timing, beginSpokenLine?.() ?? null)
  })

  const beforeMicOpenRef = useRef(beforeMicOpen)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    onInterruptRef.current = onInterrupt
    onSubmitRef.current = onSubmit
    onStopWordRef.current = onStopWord
    beforeMicOpenRef.current = beforeMicOpen
  }, [beforeMicOpen, onInterrupt, onStopWord, onSubmit])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    enabledRef.current = enabled
  }, [enabled])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    mutedRef.current = muted
  }, [muted])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    busyRef.current = busy
  }, [busy])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    statusRef.current = status
  }, [status])

  // The sentence-by-sentence fallback and the acknowledgement gate poll on timers; neither may
  // outlive the hook (a stray tick hits a torn-down window, and an armed gate unmounted mid-turn
  // would still say "Checking that now." and later progress lines from a closed composer).
  const cancelFallbackPollRef = useRef<(() => void) | null>(null)
  const bargeFallbackRef = useRef<(() => void) | null>(null)

  const clearBargeMonitorRetry = () => {
    if (bargeMonitorRetryTimerRef.current !== null) {
      window.clearTimeout(bargeMonitorRetryTimerRef.current)
      bargeMonitorRetryTimerRef.current = null
    }
  }

  useEffect(
    () => () => {
      clearBargeMonitorRetry()
      cancelFallbackPollRef.current?.()
      bargeFallbackRef.current = null
      stopBargeMonitorRef.current?.()
      stopBargeMonitorRef.current = null
      ackGate.reset()
      const conversation = conversationRef.current
      conversationRef.current = null
      // A reply still starting (live stream lookup, sentence fallback) checks this id after each
      // await: clear it so nothing begins speaking from an unmounted composer.
      responseIdRef.current = null
      takeRef.current?.cancel()
      bargeTakeRef.current?.cancel()
      listener.releaseMic()

      if (conversation) {
        void syncSttLease(VOICE_INPUT_LEASE, false, conversation.owner)
      }
    },
    [ackGate, listener]
  )

  const clearTurnTimeout = () => {
    if (turnTimeoutRef.current) {
      window.clearTimeout(turnTimeoutRef.current)
      turnTimeoutRef.current = null
    }
  }

  const dropBargeTake = () => {
    stopBargePcmRef.current?.()
    stopBargePcmRef.current = null
    bargeTakeRef.current?.cancel()
    bargeTakeRef.current = null
  }

  /** Stop listening AND let go of the device: End, mute, unmount. The barge
   *  monitor taps the same mic, so it stops too (a muted user cannot barge). */
  const releaseCapture = useCallback(() => {
    handle.cancel()
    takeRef.current?.cancel()
    takeRef.current = null
    stopBargeMonitorRef.current?.()
    stopBargeMonitorRef.current = null
    bargeCapturePendingRef.current = false
    stopBargePcmRef.current?.()
    stopBargePcmRef.current = null
    bargeTakeRef.current?.cancel()
    bargeTakeRef.current = null
    listener.releaseMic()
  }, [handle, listener])

  const dropSpeechSession = () => {
    clearBargeMonitorRetry()
    bargeMonitorFailuresRef.current = 0
    bargeMonitorWarnedRef.current = false
    cancelFallbackPollRef.current?.()
    bargeFallbackRef.current = null
    stopBargeMonitorRef.current?.()
    stopBargeMonitorRef.current = null
    dropBargeTake()
    bargeCapturePendingRef.current = false
    bargedRef.current = false
    bargeEchoTextRef.current = ''
    replySpeechStartedAtRef.current = null
    speechSessionRef.current = null
    responseIdRef.current = null
    spokenSourceRef.current = ''
  }

  /** A bare stop phrase with nothing after it: end the conversation. */
  const fireStopWord = () => {
    stopPendingRef.current = false
    dropSpeechSession()
    setStatus('idle')
    onStopWordRef.current?.()
  }

  /**
   * A spoken stop phrase ("stop", "never mind", …) ends the conversation only
   * when nothing follows it. The first bare one stops the reply and listens a
   * moment longer: "Stop. Actually, what time is it in Tokyo?" said with a
   * pause after "Stop." is an interruption plus a new request, not the end.
   * Only whole-utterance stop commands match, so "stop the container" is a
   * real request. True when the transcript was consumed.
   */
  const consumeStopPhrase = useCallback(
    (transcript: string): boolean => {
      if (!isVoiceStopCommand(transcript)) {
        stopPendingRef.current = false

        return false
      }

      if (stopPendingRef.current) {
        fireStopWord()

        return true
      }

      stopPendingRef.current = true
      awaitingSpokenResponseRef.current = false
      dropSpeechSession()
      consumePendingResponse()
      pendingStartRef.current = enabledRef.current && !mutedRef.current
      setStatus('idle')

      return true
    },
    [consumePendingResponse]
  )

  /** The take's transcript: the live-STT final when it streamed, else the
   *  recorded clip through batch STT. null = the conversation ended meanwhile. */
  const transcribeTake = useCallback(
    (audio: Blob, take: ListenTake | null, conversation: Conversation, live: () => boolean) =>
      transcribeListenTake({ audio, conversation, listener, live, onTranscribeAudio, take, timing }),
    [listener, onTranscribeAudio, timing]
  )

  /** A take with nothing to submit: a pending stop phrase had no follow-up
   *  (end the chat); otherwise listen again when `rearm`. */
  const resumeAfterEmptyTake = (rearm: boolean) => {
    if (stopPendingRef.current) {
      fireStopWord()

      return
    }

    if (rearm) {
      pendingStartRef.current = true
    }

    setStatus('idle')
  }

  /** Count back-to-back dead-meter takes; true once the device is given up
   *  on (error shown, loop stopped). A dead meter also drops the shared graph
   *  so the next take opens a fresh one. */
  const meterGaveUp = useCallback(
    (result: MicRecording | null): boolean => {
      const meterFailed = Boolean(result?.meterFailed)

      meterFailuresRef.current = meterFailed ? meterFailuresRef.current + 1 : 0

      if (meterFailed) {
        listener.releaseMic()
      }

      if (meterFailuresRef.current < METER_FAILURE_LIMIT) {
        return false
      }

      meterFailuresRef.current = 0
      notifyError(new Error(voiceCopy.recordingFailed), voiceCopy.microphoneFailed)
      pendingStartRef.current = false
      setStatus('idle')
      onFatalError?.()

      return true
    },
    [listener, onFatalError, voiceCopy.microphoneFailed, voiceCopy.recordingFailed]
  )

  const handleTurn = useCallback(
    async (forceTranscribe = false) => {
      if (turnClosingRef.current) {
        return
      }

      turnClosingRef.current = true
      clearTurnTimeout()
      setStatus('transcribing')
      const conversation = conversationRef.current
      const live = () => conversation !== null && conversationRef.current === conversation
      const take = takeRef.current
      takeRef.current = null
      // The user's take closed: a new voice turn starts here. The take marks
      // speech_end itself (endpoint minus the hold) when it finishes.
      timing.begin(take?.timing)

      if (!take) {
        timing.mark('speech_end')
      }

      let submitted = false

      try {
        const result = await handle.stop()
        const takeEndedAt = Date.now()

        if (!conversation || !live()) {
          take?.cancel()

          return // ended while the recorder stopped
        }

        if (meterGaveUp(result)) {
          take?.cancel()

          return
        }

        if (!isTranscribable(result, forceTranscribe) || !onTranscribeAudio) {
          take?.cancel()
          resumeAfterEmptyTake(
            enabledRef.current && !mutedRef.current && !busyRef.current && statusRef.current !== 'speaking'
          )

          return
        }

        try {
          const transcript = await transcribeTake(result.audio, take, conversation, live)

          if (transcript === null) {
            return
          }

          // Silence, or the reply's own tail heard by a take that opened right
          // after it finished playing over speakers (same echo guard as a barge
          // capture): re-listen instead of submitting.
          if (isIgnoredVoiceTranscript(transcript) || heardOwnReply(transcript, result, takeEndedAt)) {
            resumeAfterEmptyTake(enabledRef.current)

            return
          }

          if (consumeStopPhrase(transcript)) {
            return
          }

          // An approval can outlive its turn: the words after it was asked answer it.
          if (await answerAskedPrompt(transcript)) {
            resumeAfterEmptyTake(enabledRef.current)

            return
          }

          owedRef.current.aside = false
          awaitingSpokenResponseRef.current = true
          dropSpeechSession()
          // The reply we just finished playing is stale the moment a new turn
          // is submitted. Mark it spoken BEFORE submit (barge path parity):
          // otherwise the turn-drive effect sees `awaiting` + an "unspoken"
          // previous reply and re-speaks it via the whole-text fallback while
          // the model is still thinking — the old answer plays until the new
          // one arrives and barges in.
          consumePendingResponse()
          timing.mark('submit')
          await onSubmit(transcript)
          submitted = true

          if (live()) {
            setStatus('thinking')
            // A call that cannot speak never speaks, not even the ack.
            ackGate.arm(conversationRef.current?.speaks === false)
          }
        } catch (error) {
          if (!live()) {
            return
          }

          notifyError(error, voiceCopy.transcriptionFailed)

          if (enabledRef.current && !mutedRef.current && !busyRef.current) {
            pendingStartRef.current = true
          }

          setStatus('idle')
        }
      } finally {
        turnClosingRef.current = false
        // Filed or dropped: the take's live words leave (a newer take's stay).
        take?.release()

        // A submitted turn stays open for its reply's marks.
        if (!submitted) {
          timing.finish()
        }
      }
    },
    [
      ackGate,
      answerAskedPrompt,
      consumePendingResponse,
      consumeStopPhrase,
      handle,
      meterGaveUp,
      onSubmit,
      onTranscribeAudio,
      timing,
      transcribeTake,
      voiceCopy.transcriptionFailed
    ]
  )

  /** Let the wake-word listener fully release the capture device before we
   *  open ours — opening the mic while wake still holds it makes getUserMedia
   *  fail (the "clicked voice but it never starts listening" bug). The shared
   *  mic stays open between turns, so only its first open needs the barrier. */
  const pauseWakeBeforeFirstOpen = useCallback(async () => {
    if (listener.currentMic()) {
      return
    }

    try {
      await beforeMicOpenRef.current?.()
    } catch {
      // A pause failure shouldn't block the user's explicit start.
    }
  }, [listener])

  const startListening = useCallback(async () => {
    pendingStartRef.current = false
    const conversation = conversationRef.current

    if (!conversation || !enabledRef.current || mutedRef.current || busyRef.current) {
      return
    }

    if (bargeCapturePendingRef.current) {
      return // the barge monitor is mid-capture and owns the mic
    }

    if (statusRef.current !== 'idle') {
      return
    }

    const current = () => conversationRef.current === conversation && enabledRef.current && !mutedRef.current
    // enabled/muted/busy or an interleaved turn may change across each await.
    const stillIdle = () => current() && !busyRef.current && statusRef.current === 'idle'

    await pauseWakeBeforeFirstOpen()

    if (!stillIdle()) {
      return
    }

    let take: ListenTake | null = null

    try {
      const mic = await listener.ensureMic(voiceCopy, current)

      if (!stillIdle()) {
        return
      }

      take = listener.beginTake(conversation.owner)
      takeRef.current = take
      // VAD tuning mirrors `speech.voice.mode` defaults so the browser loop matches the CLI.
      // The hold is the take's: adaptive on the live transcript while STT streams, else
      // `voice.silence_duration` (seeded by useHermesConfig) when the user set it, else the
      // desktop's tuned 1.25 s.
      await handle.start({
        adaptiveFloor: true,
        mic,
        silenceLevel: 0.075,
        silenceMs: take.holdMs,
        sustainedSpeechMs: HANDS_FREE_SUSTAINED_SPEECH_MS,
        idleSilenceMs: stopPendingRef.current ? STOP_FOLLOW_UP_MS : IDLE_LISTEN_MS,
        onSpeechStart: take.speechStarted,
        onPcm: take.pushPcm,
        onError: error => {
          notifyError(error, voiceCopy.microphoneFailed)
          pendingStartRef.current = false
          onFatalError?.()
        },
        onMeterFailure: () => void handleTurn(),
        // The OS ended the capture: close the turn with what was heard; the next listen opens a fresh stream.
        onCaptureEnded: () => void handleTurn(),
        onSilence: () => void handleTurn()
      })

      if (!current()) {
        return
      }

      if (busyRef.current) {
        handle.cancel()
        take.cancel()
        takeRef.current = null
        pendingStartRef.current = true

        return
      }

      setStatus('listening')
      // Same warm-up as push-to-talk dictation: a cold local model loads while
      // the user speaks instead of inside the transcription timeout (#105955).
      // Sent on every listening start: the idle watcher may have evicted the
      // model during a long reply or a mute, and the backend re-warm is a
      // cache hit otherwise. The promise is the readiness barrier the
      // transcription paths await before submitting audio.
      conversation.warmup = syncSttLease(VOICE_INPUT_LEASE, true, conversation.owner)
      // Clear any prior turn-timeout before arming a fresh one. Each listen
      // cycle reassigns turnTimeoutRef; without clearing first, a stale 60s
      // timer from an earlier cycle survives and later fires handleTurn() in
      // the middle of a new listen, cutting it short (or, after enough idle
      // re-listens, wedging the loop into a state it doesn't re-arm from).
      clearTurnTimeout()
      turnTimeoutRef.current = window.setTimeout(() => void handleTurn(), 60_000)
    } catch (error) {
      if (takeRef.current === take) {
        take?.cancel()
        takeRef.current = null
      }

      if (!current() || (error instanceof DOMException && error.name === 'AbortError')) {
        return
      }

      listener.releaseMic()
      notifyError(error, voiceCopy.couldNotStartSession)
      pendingStartRef.current = false
      setStatus('idle')
      onFatalError?.()
    }
  }, [handle, handleTurn, listener, onFatalError, pauseWakeBeforeFirstOpen, voiceCopy])

  const settleAfterSpeech = useCallback(
    (barged: boolean, stoppedDuringSetup = false) => {
      timing.mark('playback_end')
      timing.finish()
      ackGate.reset()

      const stoppedExternally =
        stoppedDuringSetup ||
        (speechStartSequenceRef.current > 0 && $voicePlayback.get().sequence > speechStartSequenceRef.current)

      if (barged || stoppedExternally || !awaitingSpokenResponseRef.current) {
        awaitingSpokenResponseRef.current = false
        consumePendingResponse()
      }

      if (bargeCapturePendingRef.current) {
        // The barge monitor is still capturing the user's interruption — it
        // owns the next turn. Keep it alive and don't re-open the mic; the
        // utterance callback transcribes and submits when they go quiet.
        speechSessionRef.current = null
        responseIdRef.current = null
        spokenSourceRef.current = ''
        setStatus('listening')

        return
      }

      dropSpeechSession()

      // An external stopVoicePlayback() (Stop/Esc) silences the current reply;
      // it does not end hands-free conversation mode. end() owns that path and
      // clears pendingStartRef before disabling the loop. While still enabled,
      // always re-arm so the user can speak immediately after cutting TTS.
      speechStartSequenceRef.current = 0

      if (enabledRef.current) {
        pendingStartRef.current = true
      }

      setStatus('idle')
    },
    [ackGate, consumePendingResponse, timing]
  )

  /**
   * Submit the utterance the barge monitor captured — the user's interruption
   * from its first syllable, no re-listen round trip. Empty/failed captures
   * fall back to normal listening.
   */
  const submitCapturedUtterance = useCallback(
    async (audio: Blob | null, take: ListenTake | null) => {
      const echoSource = bargeEchoTextRef.current
      const conversation = conversationRef.current

      /** Words that belong to the running turn: the answer to the card just asked aloud, or (mid-turn)
       *  an aside the turn takes ("what's twelve squared?"). Only a cancel or a refused aside falls
       *  through to interrupt. True when the turn took them. */
      const intoRunningTurn = async (transcript: string, midTurn: boolean, live: () => boolean) => {
        if (await answerAskedPrompt(transcript)) {
          return live()
        }

        if (!midTurn || isVoiceTaskCancel(transcript)) {
          return false
        }

        const accepted = await Promise.resolve(onAsideRef.current?.(transcript) ?? false).catch(() => false)

        return accepted && live()
      }
      const live = () => conversation !== null && conversationRef.current === conversation

      /** The turn ended while the user talked over it and its answer was never heard: their words
       *  go out as that answer's follow-up, which says it again as changed by them (a correction
       *  gets the corrected answer, "how far along are you?" the finished one). */
      const followsUnheardAnswer = (trippedMidTurn: boolean) => {
        const answer = pendingResponse()
        const awaiting = awaitingSpokenResponseRef.current

        const readsAloud = conversationRef.current?.speaks !== false

        if (!waitsForUnheardAnswer({ answer, awaiting, busy: busyRef.current, readsAloud, trippedMidTurn })) {
          return false
        }

        // The trip was over the work, not over an answer being said: nothing was interrupted.
        bargedRef.current = false
        takeVoicePlaybackInterrupted()

        return true
      }

      bargeEchoTextRef.current = ''

      const resumeListening = () => {
        bargedRef.current = false

        if (enabledRef.current && !mutedRef.current) {
          pendingStartRef.current = true
        }

        setStatus('idle')
      }

      if (!conversation || !live()) {
        take?.cancel()

        return // ended while the barge monitor was capturing
      }

      if (!audio || !onTranscribeAudio) {
        take?.cancel()
        resumeListening()

        return
      }

      setStatus('transcribing')
      timing.begin(take?.timing)

      if (!take) {
        timing.mark('speech_end')
      }

      let submitted = false

      try {
        // Same readiness barrier as handleTurn (inside transcribeTake): the
        // barge capture transcribes with the warm-up issued when this
        // conversation last started listening.
        const transcript = await transcribeTake(audio, take, conversation, live)

        if (transcript === null) {
          return
        }

        if (isIgnoredVoiceTranscript(transcript)) {
          if (transcript) {
            takeVoicePlaybackInterrupted()
          }

          resumeListening()

          return
        }

        const trippedMidTurn = bargedMidTurnRef.current
        const midTurn = trippedMidTurn && busyRef.current
        bargedMidTurnRef.current = false
        let interrupted = false

        const interruptTurn = () => {
          if (midTurn && !interrupted) {
            interrupted = true
            void onInterruptRef.current?.()
          }
        }

        // A stop command said mid-task stops the task even when it also ends the chat.
        if (isVoiceStopCommand(transcript)) {
          interruptTurn()
        }

        // A spoken stop command while barging: playback was already cut at trip
        // time. It ends the conversation only if nothing follows.
        if (consumeStopPhrase(transcript)) {
          return
        }

        // Fail-closed echo guard (speech/voice_mode_transcript.is_tts_echo):
        // over speakers the reply bleeds into the mic and trips the playback-
        // phase trigger. A transcript matching what was being spoken is
        // Hermes hearing itself — treat it as silence: no submit, and clear
        // the interruption latch so a later real turn isn't annotated.
        if (isTtsEcho(transcript, echoSource)) {
          takeVoicePlaybackInterrupted()
          resumeListening()

          return
        }

        if (await intoRunningTurn(transcript, midTurn, live)) {
          // The words joined the running turn, so its reply is still to be said.
          bargedRef.current = false
          owedRef.current.aside = true
          holdForAside()
          takeVoicePlaybackInterrupted()
          setStatus('thinking')
          // Heard at once ("Got it."), and the long-task progress lines carry on.
          ackGate.steered()

          return
        }

        if (!live()) {
          return
        }

        const followUp = followsUnheardAnswer(trippedMidTurn)

        interruptTurn()

        // A generation-phase barge interrupted the in-flight turn; the submit
        // path refuses while `busy`, so wait for the interrupt to settle.
        await whileBusy(busyRef, INTERRUPT_SETTLE_TIMEOUT_MS)

        if (!live()) {
          return
        }

        // Live busy never settled: submitting would be refused by the
        // composer's live-busy guard and the spoken interruption would be
        // lost. Park the transcript in the composer input instead — visible,
        // editable, one Enter away from sending — and resume listening.
        // Never drop a transcribed turn without a trace (#123357).
        if (busyRef.current) {
          parkText?.(transcript)
          focusInput?.()
          resumeListening()

          return
        }

        owedRef.current.aside = false
        awaitingSpokenResponseRef.current = true
        dropSpeechSession()
        timing.mark('submit')
        await submitSaid(onSubmitRef.current, transcript, followUp, consumePendingResponse)
        submitted = true

        if (live()) {
          setStatus('thinking')
          // A call that cannot speak never speaks, not even the ack.
          ackGate.arm(conversationRef.current?.speaks === false)
        }
      } catch (error) {
        if (live()) {
          notifyError(error, voiceCopy.transcriptionFailed)
          resumeListening()
        }
      } finally {
        take?.release()

        if (!submitted) {
          timing.finish()
        }
      }
    },
    [
      ackGate,
      answerAskedPrompt,
      consumePendingResponse,
      consumeStopPhrase,
      focusInput,
      holdForAside,
      onTranscribeAudio,
      parkText,
      pendingResponse,
      timing,
      transcribeTake,
      voiceCopy.transcriptionFailed
    ]
  )

  /**
   * Full-duplex barge-in monitor for the WHOLE agent turn: armed at submit,
   * live through generation (thinking) AND playback (speaking).
   *
   * - generation phase (`busy`): speech interrupts the in-flight turn via
   *   `onInterrupt` — the same seam as the Stop button — and cuts any TTS that
   *   managed to start, so the stale reply never speaks.
   * - playback phase: speech cuts playback and the captured interruption is
   *   transcribed and submitted as the next turn.
   *
   * Idempotent — one monitor owns the mic per turn; re-arming while one is
   * live is a no-op (the live/fallback speech paths and the turn-drive effect
   * all call this).
   */
  const ensureBargeMonitor = useCallback(() => {
    // `voice.barge_in: false` disarms the listener entirely, mirroring the
    // gateway's `_arm_barge_listener_if_enabled` gate.
    if (!$bargeInEnabled.get()) {
      return
    }

    if (stopBargeMonitorRef.current || bargeMonitorRetryTimerRef.current !== null) {
      return
    }

    if (bargeMonitorFailuresRef.current > BARGE_MONITOR_MAX_RETRIES) {
      return
    }

    const conversation = conversationRef.current

    const arm = () => {
      if (
        !$bargeInEnabled.get() ||
        !enabledRef.current ||
        mutedRef.current ||
        conversationRef.current !== conversation ||
        stopBargeMonitorRef.current ||
        bargeCapturePendingRef.current
      ) {
        return
      }

      let active = true
      let stopHandle: (() => void) | null = null

      stopHandle = monitorSpeechDuringPlayback({
        isPlaying: () => $voicePlayback.get().status === 'speaking',
        thresholdMultiplier: $bargeInThresholdMultiplier.get(),
        // Tap the conversation's mic instead of opening a second capture stream.
        mic: listener.currentMic(),
        silenceMs: () => bargeTakeRef.current?.holdMs() ?? $voiceSilenceMs.get(),
        // The mic heard the user over the reply: mute it now, ahead of the barge-in confirming.
        silencePlayback: silenced => silenceVoicePlayback(silenced),
        onFailure: () => {
          if (!active || (stopHandle !== null && stopBargeMonitorRef.current !== stopHandle)) {
            return
          }

          active = false

          if (stopBargeMonitorRef.current === stopHandle) {
            stopBargeMonitorRef.current = null
          }

          if (
            !$bargeInEnabled.get() ||
            !enabledRef.current ||
            mutedRef.current ||
            conversationRef.current !== conversation ||
            bargeCapturePendingRef.current
          ) {
            return
          }

          bargeMonitorFailuresRef.current += 1

          if (bargeMonitorFailuresRef.current <= BARGE_MONITOR_MAX_RETRIES) {
            clearBargeMonitorRetry()
            bargeMonitorRetryTimerRef.current = window.setTimeout(() => {
              bargeMonitorRetryTimerRef.current = null

              if (
                awaitingSpokenResponseRef.current ||
                statusRef.current === 'thinking' ||
                statusRef.current === 'speaking'
              ) {
                arm()
              }
            }, BARGE_MONITOR_RETRY_DELAY_MS)

            return
          }

          if (!bargeMonitorWarnedRef.current) {
            bargeMonitorWarnedRef.current = true
            notify({
              id: 'voice-barge-in-unavailable',
              kind: 'warning',
              title: voiceCopy.microphoneFailed,
              message: voiceCopy.bargeInUnavailable || voiceCopy.microphoneFailed
            })
          }
        },
        onSpeech: duringPlayback => {
          // Snapshot what the capture can hold before playback is cut: the text
          // audible within the recorder's pre-roll, which spans a gap between
          // sentences. Queued or failed text never played, so it is not echo.
          // The WS relay streams PCM with no per-sentence text: when nothing of
          // this reply was attributed, a trip while audio flows compares the
          // reply as a whole.
          const now = Date.now()
          const replyStartedAt = replySpeechStartedAtRef.current
          const attributed = replyStartedAt !== null && audibleSpeechBetween(replyStartedAt, now) !== ''
          const audible = audibleSpeechBetween(now - BARGE_ECHO_WINDOW_MS, now)
          const wholeReply = duringPlayback && !attributed ? (pendingResponse()?.text ?? '') : ''
          bargeEchoTextRef.current = audible || wholeReply
          clearBargeMonitorRetry()
          bargeMonitorFailuresRef.current = 0
          bargeMonitorWarnedRef.current = false
          bargeCapturePendingRef.current = true
          bargedRef.current = true
          ackGate.stopWatching()
          markVoicePlaybackInterrupted()
          stopVoicePlayback()
          bargeFallbackRef.current?.()

          // Stream the interruption from its onset (the shared mic's pre-roll
          // holds the words that tripped the monitor).
          const mic = listener.currentMic()

          if (conversation && mic && !bargeTakeRef.current) {
            const take = listener.beginTake(conversation.owner)
            bargeTakeRef.current = take
            take.speechStarted()
            stopBargePcmRef.current = mic.onPcm(take.pushPcm)
          }

          // Mid-generation: the transcript decides (submitCapturedUtterance): an aside joins the
          // running turn, a cancel interrupts it.
          bargedMidTurnRef.current = busyRef.current
        },
        onUtterance: audio => {
          active = false
          const take = bargeTakeRef.current
          bargeTakeRef.current = null
          stopBargePcmRef.current?.()
          stopBargePcmRef.current = null
          bargeCapturePendingRef.current = false
          stopBargeMonitorRef.current = null
          void submitCapturedUtterance(audio, take)
        }
      })

      if (active) {
        stopBargeMonitorRef.current = stopHandle
      }
    }

    arm()
  }, [
    ackGate,
    listener,
    pendingResponse,
    submitCapturedUtterance,
    voiceCopy.bargeInUnavailable,
    voiceCopy.microphoneFailed
  ])

  // `voice.barge_in` flipping off MID-TURN disarms the live monitor too: the
  // gate above only covers creation, so a config refresh that says barge-in is
  // off must also stop a monitor that already armed, or the rest of the turn
  // keeps interrupting on speech while the pref says off. A capture that was
  // mid-flight is dropped (the pref changed under it) and the loop resumes
  // normal listening the way a failed capture does.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- atom-edge CLEANUP of the live monitor handle, not a mirror: nothing copies atom state into a ref
  useEffect(() => {
    const unsubscribe = $bargeInEnabled.subscribe(enabled => {
      if (enabled) {
        return
      }

      clearBargeMonitorRetry()
      bargeMonitorFailuresRef.current = 0
      bargeMonitorWarnedRef.current = false
      stopBargeMonitorRef.current?.()
      stopBargeMonitorRef.current = null
      dropBargeTake()

      if (bargeCapturePendingRef.current) {
        bargeCapturePendingRef.current = false
        bargedRef.current = false
        bargeEchoTextRef.current = ''

        if (enabledRef.current && !mutedRef.current) {
          pendingStartRef.current = true
        }

        setStatus('idle')
      }
    })

    return unsubscribe
  }, [])

  const feedSpeechSession = useCallback(
    (responseId: string) =>
      feedVoiceConversationSpeech(
        speechSessionRef,
        responseIdRef,
        responseId,
        pendingResponse,
        spokenSourceRef,
        busyRef
      ),
    [pendingResponse]
  )

  /** Non-streaming providers still speak completed sentences during generation. */
  const awaitFallbackSpeech = useCallback(
    (responseId: string) => {
      if (bargedRef.current || bargeCapturePendingRef.current) {
        awaitingSpokenResponseRef.current = false
        settleAfterSpeech(true)

        return
      }

      const sentenceBuffer = new IncrementalSpeechSentenceBuffer()
      const speechQueue: string[] = []
      let source = ''
      let responseFinished = false
      let playing = false
      let settled = false
      let pollTimer: number | null = null
      let ownedSequence = $voicePlayback.get().sequence

      const cancelPoll = () => {
        settled = true
        speechQueue.length = 0

        if (pollTimer !== null) {
          window.clearTimeout(pollTimer)
          pollTimer = null
        }

        if (cancelFallbackPollRef.current === cancelPoll) {
          cancelFallbackPollRef.current = null
        }

        if (bargeFallbackRef.current === bargeFallback) {
          bargeFallbackRef.current = null
        }
      }

      const finishFallback = (barged: boolean, stopped = false) => {
        if (settled) {
          return
        }

        cancelPoll()
        awaitingSpokenResponseRef.current = false
        settleAfterSpeech(barged, stopped)
      }

      const bargeFallback = () => finishFallback(true)

      cancelFallbackPollRef.current = cancelPoll
      bargeFallbackRef.current = bargeFallback

      const playNext = () => {
        if (settled || playing || responseIdRef.current !== responseId) {
          return
        }

        if (bargedRef.current || bargeCapturePendingRef.current) {
          finishFallback(true)

          return
        }

        if ($voicePlayback.get().sequence > ownedSequence) {
          finishFallback(false, true)

          return
        }

        const sentence = speechQueue.shift()

        if (!sentence) {
          if (responseFinished) {
            finishFallback(bargedRef.current)
          }

          return
        }

        ensureBargeMonitor()
        playing = true

        // The stream path (client-direct, else WS relay) already answered
        // `fallback` or was unavailable for this reply — POST each sentence
        // straight to /api/audio/speak (same server TTS) instead of re-probing.
        const playback = playSpeechText(sentence, {
          ...ownerRef.current,
          onFirstAudio: () => timing.mark('first_audio_play'),
          source: 'voice-conversation',
          syncOnly: true
        })

        ownedSequence = $voicePlayback.get().sequence
        speechStartSequenceRef.current = ownedSequence
        let playbackFailed = false

        void playback
          .catch(error => {
            playbackFailed = true
            notifyError(error, voiceCopy.playbackFailed)
          })
          .finally(() => {
            if (settled || responseIdRef.current !== responseId) {
              return
            }

            playing = false

            if (playbackFailed) {
              finishFallback(bargedRef.current)

              return
            }

            const stopped = $voicePlayback.get().sequence > ownedSequence

            if (bargedRef.current || stopped) {
              finishFallback(bargedRef.current, stopped && !bargedRef.current)

              return
            }

            playNext()
          })
      }

      const poll = () => {
        if (settled || responseIdRef.current !== responseId) {
          return
        }

        if (bargedRef.current || bargeCapturePendingRef.current) {
          finishFallback(true)

          return
        }

        const response = boundVoiceResponse(pendingResponse, responseId, source)

        if (!response) {
          finishFallback(false)

          return
        }

        if (response.text.length > source.length) {
          speechQueue.push(...sentenceBuffer.append(response.text.slice(source.length)))
          source = response.text
        }

        if (!response.pending && !responseFinished) {
          // A sealed interim bubble while a tool runs: speak its trimmed last
          // sentence now (mirrors feedSpeechSession's session.flush) instead
          // of holding it for the whole tool run. Finished only once idle.
          speechQueue.push(...sentenceBuffer.flush())
          responseFinished = !busyRef.current
        }

        playNext()

        if (!responseFinished) {
          pollTimer = window.setTimeout(poll, 150)
        }
      }

      poll()
    },
    [ensureBargeMonitor, pendingResponse, settleAfterSpeech, timing, voiceCopy.playbackFailed]
  )

  /**
   * Live-speak the streaming reply: one speech session per response, fed
   * incremental text as the assistant generates it. Audio overlaps generation
   * — no wait for the full reply, no per-sentence gaps.
   */
  const openLiveSpeech = useCallback(
    (responseId: string) => {
      if (responseIdRef.current === responseId || bargedRef.current || bargeCapturePendingRef.current) {
        return
      }

      responseIdRef.current = responseId
      replySpeechStartedAtRef.current = Date.now()
      spokenSourceRef.current = ''
      setStatus('speaking')
      timing.mark('first_text_delta')
      ackGate.stopWatching()

      // VAD barge-in: the user talking over the reply cuts playback, drops
      // the not-yet-spoken remainder, AND keeps capturing — the interruption
      // is transcribed from its first syllable instead of losing the opening
      // words to a mic re-open. Usually already live (armed at submit).
      ensureBargeMonitor()

      void (async () => {
        // A playing acknowledgement finishes first: the reply's start would cut it mid-word.
        await ackGate.settled()

        if (responseIdRef.current !== responseId) {
          return
        }

        const sequenceBeforeStart = $voicePlayback.get().sequence

        const session = await startSpeechStream({
          ...ownerRef.current,
          onFirstAudio: () => timing.mark('first_audio_play'),
          source: 'voice-conversation'
        })

        // The session may resolve after the loop moved on (barge, disable).
        if (responseIdRef.current !== responseId) {
          if (session) {
            stopVoicePlayback()
          }

          return
        }

        if (!session) {
          if (bargedRef.current || bargeCapturePendingRef.current) {
            awaitingSpokenResponseRef.current = false
            settleAfterSpeech(true)

            return
          }

          // Stream discovery can also fail after an explicit Stop landed
          // during its async URL lookup. In that case, do not turn the stopped
          // live attempt into fresh fallback playback.
          if ($voicePlayback.get().sequence > sequenceBeforeStart) {
            awaitingSpokenResponseRef.current = false
            settleAfterSpeech(false, true)

            return
          }

          // No streaming backend/provider: speak the whole reply once it lands.
          speechSessionRef.current = null
          awaitFallbackSpeech(responseId)

          return
        }

        // startSpeechStream calls stopVoicePlayback once after its async URL
        // lookup. A second sequence bump means the user pressed Stop while
        // setup was still pending. Do not absorb that explicit stop into the
        // post-start baseline or allow the new session to play.
        const sequenceAfterStart = $voicePlayback.get().sequence
        const stoppedDuringStart = sequenceAfterStart > sequenceBeforeStart + 1

        speechStartSequenceRef.current = sequenceAfterStart
        speechSessionRef.current = session

        if (bargedRef.current || bargeCapturePendingRef.current) {
          stopVoicePlayback()
          awaitingSpokenResponseRef.current = false
          settleAfterSpeech(true)

          return
        }

        if (stoppedDuringStart) {
          stopVoicePlayback()
          awaitingSpokenResponseRef.current = false
          settleAfterSpeech(false, true)

          return
        }

        // Timer-driven feed: reply text flows into the session at delta rate
        // regardless of React render cadence.
        const feedTimer = window.setInterval(() => feedSpeechSession(responseId), 150)
        feedSpeechSession(responseId)

        const outcome = await session.done
        window.clearInterval(feedTimer)

        if (responseIdRef.current !== responseId) {
          return
        }

        if (outcome === 'fallback') {
          if (bargedRef.current || bargeCapturePendingRef.current) {
            awaitingSpokenResponseRef.current = false
            settleAfterSpeech(true)

            return
          }

          awaitFallbackSpeech(responseId)

          return
        }

        awaitingSpokenResponseRef.current = false
        settleAfterSpeech(bargedRef.current)
      })()
    },
    [ackGate, awaitFallbackSpeech, ensureBargeMonitor, feedSpeechSession, settleAfterSpeech, timing]
  )

  const start = useCallback(async (pinned: false | null | OwnerScope = null) => {
    if (!onTranscribeAudio) {
      notify({
        kind: 'warning',
        title: voiceCopy.unavailable,
        message: voiceCopy.configureSpeechToText
      })
      onFatalError?.()

      return
    }

    // `pinned` is the call's owner (`callOwner`). False: the composer already left that agent (in
    // the same tick), the call is ending, and nothing of it, not even the warm-up, may reach the
    // agent shown now.
    if (pinned === false) {
      return
    }

    setMuted(false)
    awaitingSpokenResponseRef.current = false
    owedRef.current = owedNothing()
    dropSpeechSession()
    consumePendingResponse()
    ackGate.reset()
    clearVoiceSpeechFailure()
    // A fresh conversation: its owner is resolved now and kept to the end.
    // Replacing the ref also fences any continuation of a previous one.
    const owner = resolveOwnerNow(pinned ?? ownerRef.current)
    conversationRef.current = { owner, speaks: true, warmup: Promise.resolve() }
    stopPendingRef.current = false
    listener.probeStreaming(owner)
    whenCallCannotSpeak(conversationRef)
    void warmVoiceAcks([voiceCopy.ackCode, voiceCopy.ackDefault, voiceCopy.ackWeb], owner, { fresh: true })

    pendingStartRef.current = true
    await startListening()
  }, [
    ackGate,
    consumePendingResponse,
    listener,
    onFatalError,
    onTranscribeAudio,
    startListening,
    voiceCopy.ackCode,
    voiceCopy.ackDefault,
    voiceCopy.ackWeb,
    voiceCopy.configureSpeechToText,
    voiceCopy.unavailable
  ])

  const end = useCallback(async () => {
    pendingStartRef.current = false
    stopPendingRef.current = false
    clearTurnTimeout()
    stopVoicePlayback()
    releaseCapture()
    turnClosingRef.current = false
    awaitingSpokenResponseRef.current = false
    owedRef.current = owedNothing()
    dropSpeechSession()
    consumePendingResponse()
    ackGate.reset()
    clearVoiceSpeechFailure()
    timing.finish()
    // Conversation over: drop the STT lease to the owner that acquired it,
    // and fence every continuation still awaiting a warm-up or transcript.
    // One lease is shared per renderer, so a concurrent dictation session
    // re-acquires on its next start; the backend keeps the model resident
    // regardless of the count.
    const conversation = conversationRef.current
    conversationRef.current = null

    if (conversation) {
      void syncSttLease(VOICE_INPUT_LEASE, false, conversation.owner)
    }

    setMuted(false)
    setStatus('idle')
  }, [ackGate, consumePendingResponse, releaseCapture, timing])

  const stopTurn = useCallback(() => {
    if (statusRef.current === 'listening') {
      void handleTurn(true)
    }
  }, [handleTurn])

  const resumeRunningTurn = useCallback(async () => {
    // Unmuted mid-task: mute closed the mic and the interruption listener. Reopen the mic and go
    // back to the turn's phase with the listener armed, so speech can steer or cancel it again.
    const conversation = conversationRef.current
    const current = () => conversationRef.current === conversation && enabledRef.current && !mutedRef.current

    // A mic that will not open is reported by the next listening start; the reply is still spoken.
    await listener.ensureMic(voiceCopy, current).catch(() => null)

    if (!current() || !awaitingSpokenResponseRef.current || statusRef.current !== 'idle') {
      return
    }

    if (responseIdRef.current) {
      // The reply is already being spoken: openLiveSpeech will not run again to re-arm the listener.
      setStatus('speaking')
      ensureBargeMonitor()
    } else {
      // The drive effect arms the listener from 'thinking'.
      setStatus('thinking')
    }
  }, [ensureBargeMonitor, listener, voiceCopy])

  const toggleMute = useCallback(() => {
    const next = !mutedRef.current

    mutedRef.current = next
    setMuted(next)

    if (next) {
      // Muted means no audio leaves the device: the shared mic closes too and reopens on unmute.
      clearTurnTimeout()
      releaseCapture()
      setStatus('idle')
    } else if (enabledRef.current && statusRef.current === 'idle' && awaitingSpokenResponseRef.current) {
      void resumeRunningTurn()
    } else if (enabledRef.current && statusRef.current === 'idle') {
      // Listening starts now, or once a running typed turn ends.
      pendingStartRef.current = true
    }
  }, [releaseCapture, resumeRunningTurn])

  useEffect(() => {
    if (!enabled) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code !== 'Space' || event.repeat || event.metaKey || event.ctrlKey || event.altKey) {
        return
      }

      if (statusRef.current !== 'listening') {
        return
      }

      event.preventDefault()
      stopTurn()
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => window.removeEventListener('keydown', onKeyDown, { capture: true })
  }, [enabled, stopTurn])

  // Ambient "thinking" sound: while the agent works (status 'thinking') no
  // audio flows, which reads as dead air mid-conversation. Calm bubble blips
  // fill the gap; they stop the INSTANT speech starts, the mic re-arms, or the
  // conversation ends. Gated by voice.thinking_sound + the shared sound mute.
  // They wait for the acknowledgement's decision and never follow a spoken one:
  // "Checking that now." then blips would be two fillers for one wait.
  useEffect(() => {
    if (!enabled || muted || (status !== 'thinking' && status !== 'speaking')) {
      stopThinkingSound()

      return undefined
    }

    // 'speaking' starts with the reply's first text; the blips hold until its audio does.
    const follow = () =>
      $ackPhase.get() === 'skipped' && (status === 'thinking' || $voicePlayback.get().status !== 'speaking')
        ? startThinkingSound()
        : stopThinkingSound()

    follow()
    const unsubscribePlayback = $voicePlayback.listen(follow)
    const unsubscribePhase = $ackPhase.listen(follow)

    return () => {
      unsubscribePlayback()
      unsubscribePhase()
      stopThinkingSound()
    }
  }, [$ackPhase, enabled, muted, status])

  // A card the turn is blocked on is asked out loud once, between other speech.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records which card was asked (a key), not an atom mirror
  useEffect(() => {
    if (!enabled || muted) {
      return undefined
    }

    const timer = window.setInterval(() => {
      const prompts = voicePromptsRef.current
      const prompt = prompts?.pending() ?? null

      if (!prompts || !prompt || prompt.key === askedPromptRef.current || $voicePlayback.get().status === 'speaking') {
        return
      }

      askedPromptRef.current = prompt.key
      ackGate.stopWatching()
      void playSpeechText(prompts.speech(prompt), { ...ownerRef.current, source: 'voice-conversation' })
    }, VOICE_PROMPT_POLL_MS)

    return () => window.clearInterval(timer)
  }, [ackGate, enabled, muted])

  // An aside's follow-up turn (OwedVoiceSpeech.aside) started after the loop settled: await it.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const settled = status === 'idle' || status === 'listening'

    if (!enabled || muted || !busy || !settled || !owedRef.current.aside || awaitingSpokenResponseRef.current) {
      return
    }

    owedRef.current.aside = false
    // A take opened meanwhile is dropped: the composer refuses a submit while that turn runs.
    clearTurnTimeout()
    handle.cancel()
    takeRef.current?.cancel()
    takeRef.current = null
    awaitingSpokenResponseRef.current = true
    setStatus('thinking')
  }, [busy, enabled, handle, muted, status])

  // Drive the loop: when a voice-submitted reply appears, open a live speech
  // session (which feeds itself from then on). Otherwise start listening when
  // idle between turns.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!enabled || muted) {
      return
    }

    if (awaitingSpokenResponseRef.current && status !== 'speaking') {
      // Generation phase: the turn is in flight but no reply audio exists
      // yet. Keep the mic live so speech can interrupt the model mid-
      // generation (full-duplex) instead of going deaf until playback.
      if (status === 'thinking' && (busy || bargeCapturePendingRef.current)) {
        ensureBargeMonitor()
      }

      const response = pendingResponse()

      // The user is being heard over the running turn: their words decide what is said next (an
      // aside's follow-up may answer again), so a reply that lands meanwhile waits for them. It
      // must not start under an open capture either: echo cancellation would mute the rest of
      // the sentence and the capture would end on a fragment ("Actually, swap").
      if (response && userBeingHeard(bargeCapturePendingRef.current, status)) {
        return
      }

      // A call that cannot speak: the reply stays text, the mic re-arms without starting TTS.
      if (response && conversationRef.current?.speaks === false) {
        timing.finish()
        awaitingSpokenResponseRef.current = false
        dropSpeechSession()
        consumePendingResponse()
        pendingStartRef.current = true
        setStatus('idle')

        return
      }

      if (response && !bargedRef.current && !bargeCapturePendingRef.current) {
        openLiveSpeech(response.id)

        return
      }

      if (!busy && status === 'thinking' && !bargeCapturePendingRef.current && !held()) {
        // Turn finished without any speakable reply (tool-only, error). A
        // live barge capture owns the loop instead — it submits or resumes.
        timing.finish()
        awaitingSpokenResponseRef.current = false
        dropSpeechSession()
        pendingStartRef.current = true
        setStatus('idle')

        return
      }
    }

    if (busy || status !== 'idle') {
      return
    }

    if (pendingStartRef.current) {
      void startListening()
    }
  }, [busy, enabled, held, muted, ensureBargeMonitor, openLiveSpeech, pendingResponse, startListening, status, timing])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (enabled && !wasEnabledRef.current) {
      void start(callOwner?.() ?? null)
    }

    if (!enabled && wasEnabledRef.current) {
      void end()
    }

    wasEnabledRef.current = enabled
  }, [callOwner, enabled, end, start])

  return { end, levelStore, liveTranscript: listener.liveTranscript, muted, start, status, stopTurn, toggleMute }
}

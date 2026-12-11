import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import type { OwnerScope } from '@/api/client'
import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { type Translations, useI18n } from '@/i18n'
import { chatMessageText, collectUnspokenTurnSpeech, lastTextPartText } from '@/lib/chat-messages'
import { triggerHaptic } from '@/lib/haptics'
import { isTouchAudioDevice, liveAudioSupport, type LiveAudioUnsupportedReason } from '@/lib/live-audio/secure-context'
import { type PrimedLiveAudio, primeLiveAudio } from '@/lib/live-audio/unlock'
import {
  adoptSpokenReplySession,
  assistantTurnKey,
  markAssistantIdSpoken,
  resolveSpokenReply
} from '@/lib/spoken-reply'
import { CONVERSATION_LEASE, READ_ALOUD_LEASE, syncTtsLease } from '@/lib/tts-lease'
import { liveEngineStatus, type LiveHistoryMessage, type LiveVoiceEngine, toLiveHistory } from '@/lib/voice-live'
import { clearWakeIndicator, syncWakeIndicatorWithVoice } from '@/lib/wake-indicator'
import { $voiceConversationStartRequest, isFreshDraftScope, takeVoiceConversationStart } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { $gateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { selectedVoiceChatMode } from '@/store/voice-live'
import { $autoSpeakReplies, $voiceStopPhrase, setAutoSpeakReplies } from '@/store/voice-prefs'
import { retainVoiceStreamPaint } from '@/store/voice-stream-paint'
import { $wakeWord, reserveVoiceHandoff, resumeWakeAfterVoice } from '@/store/wake-word'

import { pinFloatingComposerCapture } from '../floating-target'
import type { ComposerTarget } from '../focus'
import { onComposerDictationRequest, onComposerVoiceToggleRequest } from '../focus'
import { useComposerScope, useComposerSurfaceId } from '../scope'
import type { ChatBarProps } from '../types'
import { useOwnerVoiceStatus } from '../voice-owner'

import { useAutoSpeakReplies } from './use-auto-speak-replies'
import { useVoiceConversation } from './use-voice-conversation'
import { useVoiceLiveConversation } from './use-voice-live-conversation'
import { useVoiceRecorder } from './use-voice-recorder'

/** Fallback toast per engine when it is selected but cannot start; the text names the engine the user picked. */
const LIVE_UNAVAILABLE_NOTICE: Record<LiveVoiceEngine, (t: Translations, reason: null | string) => string> = {
  'gemini-live': (t, reason) =>
    reason ? `${t.voiceLive.engineGeminiShort}: ${reason}` : t.voiceLive.engineGeminiNeedsKey,
  'gpt-live': (t, reason) => t.notifications.voice.liveUnavailable(reason ?? 'not configured')
}

const UNSUPPORTED_COPY_KEY = {
  'insecure-context': 'insecureContext',
  'no-audio-context': 'noAudioContext',
  'no-media-devices': 'noMediaDevices'
} as const satisfies Record<LiveAudioUnsupportedReason, keyof Translations['voiceLive']>

const unsupportedCopy = (t: Translations, reason: LiveAudioUnsupportedReason) =>
  t.voiceLive[UNSUPPORTED_COPY_KEY[reason]]

/** Rejects unless the backend confirmed the wake detector released the microphone. */
const requireWakePaused = (paused: Promise<boolean>) =>
  paused.then(ok => {
    if (!ok) {
      throw new Error('wake.pause did not release the microphone')
    }
  })

/** What one Start committed to: the single owner it decided readiness for, and that owner's chat as of the click. */
interface LiveStart {
  history: LiveHistoryMessage[]
  owner: OwnerScope
}

const sameOwner = (a: OwnerScope, b: OwnerScope) => a.connectionId === b.connectionId && a.profile === b.profile

interface UseComposerVoiceArgs {
  busy: boolean
  clearDraft: () => void
  disabled: boolean
  focusInput: () => void
  insertText: (text: string) => void
  maxRecordingSeconds: number
  /** Interrupt the in-flight agent turn (Stop-button seam) — fired when the
   *  user speaks over the model while it is still generating. */
  onInterrupt?: () => Promise<void> | void
  onSubmit: ChatBarProps['onSubmit']
  onTranscribeAudio: ChatBarProps['onTranscribeAudio']
  /** Dictation that goes straight out as a turn (`↑` in the strip). */
  onTranscriptAndSend?: (text: string) => void
  sessionId: string | null | undefined
  /** The composer's durable scope (activeQueueSessionKey): a change is a chat switch. */
  sessionKey: string | null
  /** A fresh-draft → created-session handoff is being adopted for this render. That scope
   *  change is the same chat, so voice keeps running across it. */
  sessionHandoff?: boolean
  /** This composer's focus-bus key — voice toggles targeting another
   *  composer (or the active one, when not us) are ignored. */
  target: ComposerTarget
}

/**
 * The composer's voice engine: push-to-talk dictation (transcript → draft), the
 * full voice-conversation loop, and auto-speak of replies. Self-contained — it
 * consumes the draft/submit primitives passed in but nothing depends back on it,
 * so it lifts cleanly out of ChatBar.
 */
export function useComposerVoice({
  busy,
  clearDraft,
  disabled,
  focusInput,
  insertText,
  maxRecordingSeconds,
  onInterrupt,
  onSubmit,
  onTranscribeAudio,
  onTranscriptAndSend,
  sessionId,
  sessionKey,
  sessionHandoff = false,
  target
}: UseComposerVoiceArgs) {
  const { t } = useI18n()
  // A tile's composer speaks ITS transcript, not the primary chat's.
  const { $messages } = useComposerScope()
  // The owner-keyed status the engine rows read, so Start decides by the same agent the radio shows.
  const { owner, status: voiceLiveStatus } = useOwnerVoiceStatus()

  // Wake the voice loop once when a pending reply first becomes speakable,
  // without re-rendering the composer for every streamed token. The live
  // speech feeder still reads $messages.get() every 150 ms for later deltas.
  const $pendingVoiceReplyId = useMemo(
    () =>
      computed($messages, messages => {
        const last = messages.findLast(message => message.role === 'assistant' && !message.hidden)

        // Runs on every streamed flush: test the parts in place instead of
        // joining the whole reply into a string just to check it is non-blank.
        return last?.pending && last.parts.some(part => part.type === 'text' && /\S/.test(part.text)) ? last.id : null
      }),
    [$messages]
  )

  useStore($pendingVoiceReplyId)
  const [voiceConversationActive, setVoiceConversationActive] = useState(false)
  useEffect(() => (voiceConversationActive ? retainVoiceStreamPaint() : undefined), [voiceConversationActive])
  // Engine selection is latched at conversation START (a Settings change
  // applies to the next conversation, never mid-call). null = chained.
  const [liveEngine, setLiveEngine] = useState<LiveVoiceEngine | null>(null)
  // The owner and history a live Start captured. The call is built from these, never from whatever
  // owner or transcript the composer shows by the time the microphone prompt resolves.
  const [liveStart, setLiveStart] = useState<LiveStart | null>(null)
  // The microphone + AudioContext unlock a live engine needs from the click
  // itself (iOS WebKit ignores both after an await). Held here from the click
  // until the live hook claims it at start; whoever still holds it when the
  // conversation ends abandons it.
  const primedAudioRef = useRef<PrimedLiveAudio | null>(null)
  // A wake-word start has no tap to unlock audio with; on gesture-gated
  // browsers the conversation waits here until the user taps Start.
  const [awaitingTap, setAwaitingTap] = useState(false)
  // Bumped by every start/end so a late wake-pause verdict for an abandoned
  // attempt cannot tear down a newer one.
  const startAttemptRef = useRef(0)
  // Barge-in can retain a submit callback from a render where the interrupted
  // turn was still busy. Read the current gate when its transcript arrives so
  // that stale closure does not silently drop the next voice turn.
  const busyRef = useRef(busy)
  busyRef.current = busy
  const ownsWakeIndicatorRef = useRef(false)
  const previousSessionIdRef = useRef(sessionId)
  const voiceStartRequest = useStore($voiceConversationStartRequest)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- session-id adopt token, not an atom mirror
  useEffect(() => {
    adoptSpokenReplySession(previousSessionIdRef.current, sessionId)
    previousSessionIdRef.current = sessionId
  }, [sessionId])

  const { cancel: cancelDictation, dictate, stopAndSend, voiceActivityState, voiceStatus } = useVoiceRecorder({
    focusInput,
    maxRecordingSeconds,
    onTranscript: insertText,
    onTranscriptAndSend,
    onTranscribeAudio
  })

  const surfaceId = useComposerSurfaceId()
  const capturing = voiceConversationActive || voiceStatus !== 'idle'

  useLayoutEffect(() => {
    if (surfaceId && capturing) {
      return pinFloatingComposerCapture(surfaceId)
    }
  }, [capturing, surfaceId])

  /** Auto-speak selector: the latest unspoken reply only — a backlog collapses to the newest. */
  const pendingResponse = () => {
    const messages = $messages.get()
    const last = messages.findLast(m => m.role === 'assistant' && !m.hidden)
    const spoken = resolveSpokenReply(sessionId, messages)

    if (!last || last.id === spoken?.id) {
      return null
    }

    const text = chatMessageText(last).trim()

    if (!text) {
      return null
    }

    return {
      id: last.id,
      pending: Boolean(last.pending),
      segmentText: lastTextPartText(last),
      text,
      turnKey: assistantTurnKey(sessionId, messages, last.id)
    }
  }

  /**
   * Voice-conversation selector: every unspoken assistant bubble of the turn,
   * in order — narration interims AND the final answer, not just whichever
   * bubble happens to be last. See `collectUnspokenTurnSpeech`.
   */
  const pendingTurnResponse = () => {
    const messages = $messages.get()

    return collectUnspokenTurnSpeech(messages, resolveSpokenReply(sessionId, messages)?.id ?? null)
  }

  const consumePendingResponse = () => {
    const messages = $messages.get()
    const last = messages.findLast(m => m.role === 'assistant' && !m.hidden)

    if (last) {
      markAssistantIdSpoken(sessionId, messages, last.id)
    }
  }

  const submitVoiceTurn = async (text: string) => {
    if (busyRef.current) {
      return
    }

    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraft()
    await onSubmit(text, { voiceTurn: true })
  }

  /** A live-engine delegation → Hermes turn. The bubble and the persisted row are
   *  what the user said; the transcript window rides the model input only. */
  const submitLiveDelegation = async (
    text: string,
    voiceContext: string,
    onAccepted?: SubmitTextOptions['onAccepted']
  ) => {
    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraft()

    // The verdict rides back to the live model: a refused submit must read as a failed call, not a running one.
    return onSubmit(text, { onAccepted, surface: 'voice-live', voiceContext })
  }

  /** Recent text turns of this chat, as live-engine startup history. */
  const seedLiveHistory = useCallback(
    () =>
      toLiveHistory(
        $messages
          .get()
          .filter(m => !m.hidden && (m.role === 'user' || m.role === 'assistant'))
          .map(m => ({ role: m.role as 'assistant' | 'user', text: chatMessageText(m) }))
      ),
    [$messages]
  )

  /** The tool Hermes is running right now, for quiet progress in the voice. */
  const activeToolLabel = () => {
    const last = $messages.get().findLast(m => m.role === 'assistant' && !m.hidden)
    const running = last?.parts.findLast(part => part.type === 'tool-call' && part.result === undefined)

    return running && running.type === 'tool-call' ? running.toolName : null
  }

  const wakePausedRef = useRef(false)
  // Resolves once the in-flight wake.pause round-trip completes (mic released by
  // the wake listener). The conversation awaits this before opening its own mic
  // so the two never contend for the device — on Windows especially, opening the
  // capture device while the wake listener still holds it makes getUserMedia
  // fail and the conversation never starts listening.
  const wakePauseRef = useRef<Promise<boolean> | null>(null)

  const resumeWakeIfPaused = useCallback(() => {
    if (!wakePausedRef.current) {
      return
    }

    wakePausedRef.current = false
    wakePauseRef.current = null
    // Reconcile, don't just resume: the wake word is a persistent setting, so
    // ending a voice chat must re-arm the listener whenever config says
    // enabled — including when the raw resume loses the mic-release race.
    void resumeWakeAfterVoice()
  }, [])

  // The ref is a request token (did WE issue wake.pause?), not an atom mirror —
  // it guards resumeWakeIfPaused from resuming a detector another surface owns.
  // Idempotent: the click path pauses synchronously so a live engine can wait
  // on the verdict, and the effect below asks again once the state commits.
  // Resolves true only when the backend confirmed the detector released the mic.
  const pauseWakeForVoice = useCallback(() => {
    if (wakePausedRef.current && wakePauseRef.current) {
      return wakePauseRef.current
    }

    wakePausedRef.current = true

    const paused = (async () => {
      try {
        const response = await $gateway.get()?.request<{ paused?: boolean }>('wake.pause', {})

        return response?.paused === true
      } catch {
        return false
      }
    })()

    wakePauseRef.current = paused

    return paused
  }, [])

  // The chained and GPT-Live engines tolerate a backend with no wake listener,
  // so for them the verdict is only a "done" signal.
  const waitForWakePause = () => wakePauseRef.current?.then(() => undefined)

  const chainedConversation = useVoiceConversation({
    busy,
    consumePendingResponse,
    enabled: voiceConversationActive && liveEngine === null,
    onFatalError: () => setVoiceConversationActive(false),
    // Speaking over the model mid-generation interrupts the in-flight turn —
    // the same seam as the Stop button — so the interjection becomes the next
    // turn instead of waiting behind a reply the user already rejected.
    onInterrupt,
    // A spoken stop command ("stop", "never mind", "goodbye", …) ends the
    // hands-free conversation. Flipping the flag is the authoritative off
    // switch — the enabled=false prop + effect below drive conversation.end()
    // teardown (mic close, wake re-arm).
    onStopWord: () => setVoiceConversationActive(false),
    onSubmit: submitVoiceTurn,
    onTranscribeAudio,
    pendingResponse: pendingTurnResponse,
    // Before the conversation opens the mic, wait for any in-flight wake.pause
    // to finish releasing the capture device (see wakePauseRef).
    beforeMicOpen: waitForWakePause
  })

  const takePrimedAudio = useCallback(() => {
    const primed = primedAudioRef.current
    primedAudioRef.current = null

    return primed
  }, [])

  const liveConversation = useVoiceLiveConversation({
    activeToolLabel,
    beforeMicOpen: waitForWakePause,
    busy,
    consumePendingResponse,
    enabled: voiceConversationActive && liveEngine !== null && !awaitingTap,
    // Never read while disabled; the type just needs an engine.
    engine: liveEngine ?? 'gpt-live',
    onFatalError: () => setVoiceConversationActive(false),
    onInterrupt,
    onStopWord: () => setVoiceConversationActive(false),
    onSubmit: submitLiveDelegation,
    pendingResponse: pendingTurnResponse,
    owner: liveStart?.owner ?? owner,
    seedHistory: () => liveStart?.history ?? [],
    sessionId,
    takePrimedAudio
  })

  const cancelPrimedAudio = useCallback(() => {
    primedAudioRef.current?.cancel()
    primedAudioRef.current = null
  }, [])

  /** Unlock audio and the microphone for Gemini Live. Runs inside a tap (the
   *  click, or Start after a wake) because iOS WebKit only honours both from
   *  the gesture itself. The wake listener holds the capture device: drop its
   *  browser feed now, ask the backend to let go, and open ours only once the
   *  backend CONFIRMED the release; a refusal ends the attempt retryably. */
  const primeGeminiAudio = useCallback(() => {
    cancelPrimedAudio()

    const attempt = ++startAttemptRef.current
    const wake = $wakeWord.get()
    // An arm still in flight has not flipped `listening` yet; its reply must not open a capture
    // either. Reserving the handoff BEFORE the pause RPC fences every request issued earlier.
    const wakeActive = wake.listening || wake.pending

    reserveVoiceHandoff()

    const micReleased = wakeActive ? requireWakePaused(pauseWakeForVoice()) : null
    let primed: null | PrimedLiveAudio = null

    // Attached before priming so a refusal is handled even when priming throws first.
    micReleased?.catch(() => {
      if (startAttemptRef.current !== attempt) {
        return
      }

      primed?.cancel()
      notify({ id: 'voice-live-wake-pause', kind: 'error', message: t.voiceLive.wakePauseFailed })
      setAwaitingTap(false)
      setVoiceConversationActive(false)
      resumeWakeIfPaused()
    })

    try {
      primed = primeLiveAudio({ micReleased })
    } catch (error) {
      // Abandon the attempt so the pause verdict cannot surface a second error for it.
      startAttemptRef.current += 1
      resumeWakeIfPaused()
      notifyError(error, t.voiceLive.engineGeminiShort)

      return false
    }

    primedAudioRef.current = primed

    return true
  }, [cancelPrimedAudio, pauseWakeForVoice, resumeWakeIfPaused, t])

  /** Turn the conversation on with the engine `voice.voice_chat_mode` selects,
   *  decided in the same state batch so the other engine never sees a frame of
   *  `enabled`. A live engine selected but not startable (no key on the
   *  gateway) falls back to chained with a notice rather than a dead button.
   *
   *  `viaGesture` is false for the wake-word start, which runs from an effect:
   *  a gesture-gated (touch) browser cannot unlock audio there, so the
   *  conversation waits for the user's Start tap instead of failing silently. */
  const activateConversation = useCallback(
    (viaGesture = true) => {
      const mode = selectedVoiceChatMode(voiceLiveStatus)
      let engine: LiveVoiceEngine | null = null

      if (mode !== 'chained') {
        const engineStatus = liveEngineStatus(voiceLiveStatus, mode)

        if (engineStatus?.available) {
          engine = mode
        } else {
          notify({
            id: 'voice-live-unavailable',
            kind: 'warning',
            message: LIVE_UNAVAILABLE_NOTICE[mode](t, engineStatus?.reason ?? null)
          })
        }
      }

      let tapToStart = false

      if (engine === 'gemini-live') {
        const support = liveAudioSupport()

        if (!support.ok) {
          cancelPrimedAudio()
          notify({ id: 'voice-live-unsupported', kind: 'error', message: unsupportedCopy(t, support.reason) })

          return
        }

        tapToStart = !viaGesture && isTouchAudioDevice()

        if (tapToStart) {
          cancelPrimedAudio()
        } else if (!primeGeminiAudio()) {
          return
        }
      }

      setAwaitingTap(tapToStart)
      setLiveStart(engine ? { history: seedLiveHistory(), owner } : null)
      setLiveEngine(engine)
      setVoiceConversationActive(true)
      recordFeatureUse('voice_conversation')
    },
    [cancelPrimedAudio, owner, primeGeminiAudio, seedLiveHistory, t, voiceLiveStatus]
  )

  const startFromTap = useCallback(() => {
    setAwaitingTap(false)

    if (!primeGeminiAudio()) {
      setVoiceConversationActive(false)

      return
    }

    // The call opens now, so it speaks the chat as of this tap, still for the owner Start chose.
    setLiveStart(start => start && { ...start, history: seedLiveHistory() })
  }, [primeGeminiAudio, seedLiveHistory])

  // One shape for the controls: only a live engine can need a tap to resume or
  // be interrupted mid-reply.
  const conversation =
    liveEngine === null
      ? { ...chainedConversation, interrupt: undefined, needsResume: false, resume: undefined }
      : awaitingTap
        ? { ...liveConversation, needsResume: true, resume: startFromTap }
        : liveConversation

  // Stable callbacks, not the per-render `conversation` object, so the toggle
  // and end handlers keep their identity across renders.
  const endActiveConversation = liveEngine === null ? chainedConversation.end : liveConversation.end

  useEffect(() => {
    if (!voiceConversationActive) {
      cancelPrimedAudio()
      setAwaitingTap(false)
      setLiveStart(null)
    }
  }, [cancelPrimedAudio, voiceConversationActive])

  // A call belongs to the owner Start captured. If the composer moves to another agent while the
  // microphone prompt or startup is pending, end the attempt rather than finish it for either owner.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- monotonic attempt-cancellation counter on owner change, not an atom mirror
  useEffect(() => {
    if (voiceConversationActive && liveStart && !sameOwner(liveStart.owner, owner)) {
      startAttemptRef.current += 1
      cancelPrimedAudio()
      setAwaitingTap(false)
      setVoiceConversationActive(false)
      void endActiveConversation()
    }
  }, [cancelPrimedAudio, endActiveConversation, liveStart, owner, voiceConversationActive])

  useEffect(() => cancelPrimedAudio, [cancelPrimedAudio])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- ownership token used only by unmount cleanup
  useEffect(() => {
    if (target !== 'main') {
      return
    }

    if (syncWakeIndicatorWithVoice(voiceConversationActive, conversation.status)) {
      ownsWakeIndicatorRef.current = voiceConversationActive
    }
  }, [conversation.status, target, voiceConversationActive])

  useEffect(
    () => () => {
      if (ownsWakeIndicatorRef.current) {
        clearWakeIndicator()
      }
    },
    []
  )

  const endConversation = useCallback(() => {
    // An end in the same tick as the start never commits `active`, so the
    // effect that abandons the unlock would not run.
    startAttemptRef.current += 1
    cancelPrimedAudio()
    setAwaitingTap(false)
    setVoiceConversationActive(false)
    void endActiveConversation()
  }, [cancelPrimedAudio, endActiveConversation])

  // The `composer.voice` hotkey toggles the conversation. Starting
  // with STT unconfigured lets the conversation surface its own "configure
  // speech-to-text" notice rather than silently no-opping.
  const toggleVoiceConversation = useCallback(() => {
    if (voiceConversationActive) {
      endConversation()

      return
    }

    if (disabled) {
      return
    }

    activateConversation()
  }, [activateConversation, disabled, endConversation, voiceConversationActive])

  useEffect(
    () => onComposerVoiceToggleRequest(toggled => toggled === target && toggleVoiceConversation()),
    [target, toggleVoiceConversation]
  )

  // The bindable `composer.dictate` action shares the mic button's callback,
  // including its recording/transcribing state machine. Ignore disabled
  // composers so an unavailable draft cannot acquire the microphone.
  useEffect(
    () => onComposerDictationRequest(requested => requested === target && !disabled && dictate()),
    [dictate, disabled, target]
  )

  useEffect(() => {
    if (target === 'main' && !disabled && takeVoiceConversationStart(voiceStartRequest) && !voiceConversationActive) {
      activateConversation(false)
    }
  }, [activateConversation, disabled, target, voiceConversationActive, voiceStartRequest])

  useEffect(() => {
    if (voiceConversationActive) {
      pauseWakeForVoice()
    } else {
      resumeWakeIfPaused()
    }
  }, [pauseWakeForVoice, resumeWakeIfPaused, voiceConversationActive])

  // 'Say "stop" to end the voice chat.' notice when the conversation starts.
  // Phrase comes from voice.stop_phrases (first entry) so a custom phrase
  // renders correctly; a null phrase (stop_phrases: []) shows no notice.
  useEffect(() => {
    if (!voiceConversationActive) {
      return
    }

    const phrase = $voiceStopPhrase.get()

    if (phrase) {
      notify({
        id: 'voice-stop-hint',
        kind: 'info',
        icon: 'mic',
        message: t.notifications.voice.sayStopToEnd(phrase)
      })
    }
  }, [t, voiceConversationActive])

  useEffect(() => resumeWakeIfPaused, [resumeWakeIfPaused])

  // Speech-output toggles are TTS warm-up / release signals. Entering a voice
  // conversation acquires this window's lease (pre-loads the engine so the
  // first spoken reply doesn't start with dead air); ending it releases the
  // lease, and the backend unloads resident local models once no surface holds
  // one. Fire-and-forget — the toggle never waits on or fails from this.
  useEffect(() => {
    void syncTtsLease(CONVERSATION_LEASE, voiceConversationActive && liveEngine === null)
  }, [liveEngine, voiceConversationActive])

  useEffect(() => () => void syncTtsLease(CONVERSATION_LEASE, false), [])

  // "Read replies aloud" is the same signal, held for as long as the toggle is
  // on (it mirrors voice.auto_tts, so this also warms at startup when the
  // preference is already set).
  const autoSpeakReplies = useStore($autoSpeakReplies)

  useEffect(() => {
    void syncTtsLease(READ_ALOUD_LEASE, autoSpeakReplies)
  }, [autoSpeakReplies])

  // Explicit start/end for the on-screen conversation controls (the hotkey uses
  // the gated toggle above).
  const startConversation = useCallback(() => activateConversation(), [activateConversation])

  // ChatBar stays mounted across chat switches (HADESK-620), so the microphone
  // and hands-free conversation no longer unmount with the chat they started
  // in: Chat A's speech would insert or submit into Chat B. Tear both down when
  // the composer's durable scope changes. The announced fresh-draft → created-
  // session handoff is the same chat, so it does not count as a switch.
  const previousSessionKeyRef = useRef(sessionKey)
  const cancelDictationRef = useRef(cancelDictation)
  cancelDictationRef.current = cancelDictation
  const conversationEndRef = useRef(endConversation)
  conversationEndRef.current = endConversation
  const voiceActiveRef = useRef(voiceConversationActive)
  voiceActiveRef.current = voiceConversationActive

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- previous-scope token for one-shot switch teardown, not an atom mirror
  useEffect(() => {
    const previous = previousSessionKeyRef.current
    previousSessionKeyRef.current = sessionKey

    if (!previous || previous === sessionKey) {
      return
    }

    if (isFreshDraftScope(previous) && sessionHandoff) {
      return
    }

    cancelDictationRef.current()

    if (voiceActiveRef.current) {
      conversationEndRef.current()
    }
  }, [sessionHandoff, sessionKey])

  const handleToggleAutoSpeak = useCallback(() => {
    void setAutoSpeakReplies(!$autoSpeakReplies.get()).catch(error =>
      notifyError(error, t.settings.config.autosaveFailed)
    )
  }, [t])

  useAutoSpeakReplies({
    conversationActive: voiceConversationActive,
    failureLabel: t.assistant.thread.readAloudFailed,
    markSpoken: consumePendingResponse,
    pendingReply: pendingResponse,
    sessionId
  })

  return {
    cancelDictation,
    conversation,
    dictate,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    stopDictation: dictate,
    stopAndSend,
    voiceActivityState,
    voiceConversationActive,
    voiceStatus
  }
}

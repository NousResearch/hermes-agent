import { type RealtimeTokenGrant, realtimeVoiceContextKeyterms } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useI18n } from '@/i18n'
import { chatMessageText, collectUnspokenTurnSpeech, lastTextPartText } from '@/lib/chat-messages'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { triggerHaptic } from '@/lib/haptics'
import {
  adoptSpokenReplySession,
  assistantTurnKey,
  markAssistantIdSpoken,
  resolveSpokenReply
} from '@/lib/spoken-reply'
import { CONVERSATION_LEASE, READ_ALOUD_LEASE, syncTtsLease } from '@/lib/tts-lease'
import { toLiveHistory } from '@/lib/voice-live'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'
import { clearWakeIndicator, syncWakeIndicatorWithVoice } from '@/lib/wake-indicator'
import { ensureAudioInputChoice } from '@/store/audio-input'
import { $voiceConversationStartRequest, takeVoiceConversationStart } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { $gateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { $voiceLiveStatus, refreshVoiceLiveStatus, selectedVoiceChatMode } from '@/store/voice-live'
import { $autoSpeakReplies, $realtimeVoiceEnabled, $voiceStopPhrase, setAutoSpeakReplies } from '@/store/voice-prefs'
import { retainVoiceStreamPaint } from '@/store/voice-stream-paint'
import { resumeWakeAfterVoice } from '@/store/wake-word'

import { pinFloatingComposerCapture } from '../floating-target'
import type { ComposerTarget } from '../focus'
import { onComposerDictationRequest, onComposerVoiceToggleRequest } from '../focus'
import { useComposerScope, useComposerSurfaceId } from '../scope'
import type { ChatBarProps } from '../types'

import { useAutoSpeakReplies } from './use-auto-speak-replies'
import { useRealtimeVoiceConversation } from './use-realtime-voice-conversation'
import { useVoiceConversation } from './use-voice-conversation'
import { useVoiceLiveConversation } from './use-voice-live-conversation'
import { useVoiceRecorder } from './use-voice-recorder'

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
  sessionId: string | null | undefined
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
  sessionId,
  target
}: UseComposerVoiceArgs) {
  const { t } = useI18n()
  // A tile's composer speaks ITS transcript, not the primary chat's.
  const { $messages } = useComposerScope()
  // This composer's working directory (the tile's, or the primary session's)
  // — the same source ChatBar reads, so realtime keyterms stay scoped.
  const cwd = useStore(useSessionView().$cwd)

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
  // applies to the next conversation, never mid-call).
  const [liveEngineActive, setLiveEngineActive] = useState(false)
  // Barge-in can retain a submit callback from a render where the interrupted
  // turn was still busy. Read the current gate when its transcript arrives so
  // that stale closure does not silently drop the next voice turn.
  const busyRef = useRef(busy)
  busyRef.current = busy
  const ownsWakeIndicatorRef = useRef(false)
  const previousSessionIdRef = useRef(sessionId)
  const voiceStartRequest = useStore($voiceConversationStartRequest)
  // Missing/failed realtime support falls back to the classic STT/TTS loop.
  const [realtimeUnavailable, setRealtimeUnavailable] = useState(false)
  // Latched at conversation START, like liveEngineActive: a mid-call config
  // refresh (e.g. after a Settings visit) flipping `voice.realtime.enabled`
  // must not swap the engine and tear the live session down. Availability stays
  // live, so a dead realtime transport can still fall back to classic.
  const [realtimeLatched, setRealtimeLatched] = useState(false)
  const realtimeMode = realtimeLatched && !realtimeUnavailable

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- session-id adopt token, not an atom mirror
  useEffect(() => {
    adoptSpokenReplySession(previousSessionIdRef.current, sessionId)
    previousSessionIdRef.current = sessionId
  }, [sessionId])

  const { dictate, voiceActivityState, voiceStatus } = useVoiceRecorder({
    focusInput,
    maxRecordingSeconds,
    onTranscript: insertText,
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

  /** A GPT-Live delegation → Hermes turn. The bubble and the persisted row are
   *  what the user said; the transcript window rides the model input only. */
  const submitLiveDelegation = async (text: string, voiceContext: string) => {
    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraft()
    await onSubmit(text, { surface: 'voice-live', voiceContext })
  }

  /** Recent text turns of this chat, as GPT-Live startup history. */
  const seedLiveHistory = () =>
    toLiveHistory(
      $messages
        .get()
        .filter(m => !m.hidden && (m.role === 'user' || m.role === 'assistant'))
        .map(m => ({ role: m.role as 'assistant' | 'user', text: chatMessageText(m) }))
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
  const wakePauseBarrierRef = useRef<Promise<void> | null>(null)

  const chainedConversation = useVoiceConversation({
    busy,
    consumePendingResponse,
    enabled: voiceConversationActive && !liveEngineActive && !realtimeMode,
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
    // to finish releasing the capture device (see wakePauseBarrierRef).
    beforeMicOpen: () => wakePauseBarrierRef.current ?? undefined
  })

  const liveConversation = useVoiceLiveConversation({
    activeToolLabel,
    beforeMicOpen: () => wakePauseBarrierRef.current ?? undefined,
    busy,
    consumePendingResponse,
    enabled: voiceConversationActive && liveEngineActive && !realtimeMode,
    onFatalError: () => setVoiceConversationActive(false),
    onInterrupt,
    onStopWord: () => setVoiceConversationActive(false),
    onSubmit: submitLiveDelegation,
    pendingResponse: pendingTurnResponse,
    seedHistory: seedLiveHistory
  })

  // Ephemeral grants are minted fresh per dial and never reused. Resolving
  // null (older backend without the RPC) makes the hook stand down quietly;
  // flipping realtimeUnavailable re-renders with the classic loop enabled,
  // so the conversation continues instead of dying.
  const requestRealtimeToken = useCallback(async (): Promise<RealtimeTokenGrant | null> => {
    const gateway = $gateway.get()

    if (!gateway) {
      throw new Error('gateway not connected')
    }

    try {
      return await gateway.request<RealtimeTokenGrant>('voice.realtime_token', {
        keyterms: realtimeVoiceContextKeyterms(cwd)
      })
    } catch (error) {
      if (isMissingRpcMethod(error)) {
        setRealtimeUnavailable(true)

        return null
      }

      throw error
    }
  }, [cwd])

  // Consult/steer submissions bypass the voice-turn busy gate — the submit
  // pipeline owns interrupt semantics for turns started while one runs.
  const submitConsultTask = useCallback(
    async (text: string): Promise<boolean> => {
      triggerHaptic('submit')
      resetBrowseState(sessionId)
      clearDraft()

      // The submit pipeline returns false when the turn was dropped (busy
      // guard, deferred credential, read-only transcript, middleware
      // cancel). Report that, or the voice model tells the user "on it"
      // for a task that never started.
      return (await onSubmit(text)) !== false
    },
    [clearDraft, onSubmit, sessionId]
  )

  const realtimeConversation = useRealtimeVoiceConversation({
    busy,
    enabled: voiceConversationActive && realtimeMode,
    sessionId,
    requestToken: requestRealtimeToken,
    submitTask: submitConsultTask,
    onInterrupt,
    // Match CLI/Discord: a dead realtime transport degrades to classic voice
    // without ending the user's hands-free session. The classic hook reports
    // its own actionable setup error if STT/TTS is unavailable too.
    onFatalError: () => setRealtimeUnavailable(true),
    onStopWord: () => setVoiceConversationActive(false),
    isStopWord: isVoiceStopCommand,
    pendingResponse: pendingTurnResponse,
    consumePendingResponse,
    beforeMicOpen: () => wakePauseBarrierRef.current ?? undefined,
    failureLabel: t.assistant.thread.readAloudFailed
  })

  const conversation = realtimeMode
    ? realtimeConversation
    : liveEngineActive
      ? liveConversation
      : chainedConversation

  /** Turn the conversation on with the engine `voice.voice_chat_mode` selects,
   *  decided in the same state batch so the other engine never sees a frame of
   *  `enabled`. gpt-live selected but not startable (no OpenAI key on the
   *  gateway) falls back to chained with a notice rather than a dead button.
   *  Realtime (xAI S2S) wins when enabled; its own fallback lands on chained. */
  const activateConversation = useCallback(() => {
    void ensureAudioInputChoice().then(ok => {
      if (!ok) {
        return
      }

      // Latch the engine from the CURRENT setting so the conversation stays
      // pinned to it until it ends; a later config change takes the next one.
      const realtime = $realtimeVoiceEnabled.get()
      const status = $voiceLiveStatus.get()
      let live = false

      if (!realtime && selectedVoiceChatMode(status) === 'gpt-live') {
        if (status?.available) {
          live = true
        } else {
          notify({
            id: 'voice-live-unavailable',
            kind: 'warning',
            message: t.notifications.voice.liveUnavailable(status?.reason ?? 'not configured')
          })
        }
      }

      setRealtimeLatched(realtime)
      setLiveEngineActive(live)
      setVoiceConversationActive(true)
      recordFeatureUse('voice_conversation')
    })
  }, [t])

  useEffect(() => {
    if (!voiceConversationActive) {
      // Prefetch so the first press picks the right engine without a round trip.
      void refreshVoiceLiveStatus().catch(() => undefined)
    }
  }, [voiceConversationActive])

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

  // The `composer.voice` hotkey toggles the conversation. Starting
  // with STT unconfigured lets the conversation surface its own "configure
  // speech-to-text" notice rather than silently no-opping.
  const toggleVoiceConversation = useCallback(() => {
    if (disabled) {
      return
    }

    if (voiceConversationActive) {
      setVoiceConversationActive(false)
      void conversation.end()
    } else {
      activateConversation()
    }
  }, [activateConversation, conversation, disabled, voiceConversationActive])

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
      activateConversation()
    }
  }, [activateConversation, disabled, target, voiceConversationActive, voiceStartRequest])

  const resumeWakeIfPaused = useCallback(() => {
    if (!wakePausedRef.current) {
      return
    }

    wakePausedRef.current = false
    wakePauseBarrierRef.current = null
    // Reconcile, don't just resume: the wake word is a persistent setting, so
    // ending a voice chat must re-arm the listener whenever config says
    // enabled — including when the raw resume loses the mic-release race.
    void resumeWakeAfterVoice()
  }, [])

  // The ref is a request token (did WE issue wake.pause?), not an atom mirror —
  // it guards resumeWakeIfPaused from resuming a detector another surface owns.
  const pauseWakeForVoice = useCallback(() => {
    wakePausedRef.current = true

    const barrier = (async () => {
      try {
        await $gateway.get()?.request('wake.pause', {})
      } catch {
        // No wake listener / older backend — nothing held the mic.
      }
    })()

    wakePauseBarrierRef.current = barrier

    return barrier
  }, [])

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
    void syncTtsLease(CONVERSATION_LEASE, voiceConversationActive && !liveEngineActive)
  }, [liveEngineActive, voiceConversationActive])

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
  const startConversation = activateConversation

  const endConversation = useCallback(() => {
    setVoiceConversationActive(false)
    void conversation.end()
  }, [conversation])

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
    conversation,
    dictate,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    voiceActivityState,
    voiceConversationActive,
    voiceStatus
  }
}

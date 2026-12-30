import { backendScopeKey } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type RefObject, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { $apiRequestScope, type OwnerScope, resolveOwnerNow } from '@/api/client'
import { useSessionView } from '@/app/chat/session-view'
import type { GatewayRequester } from '@/app/contrib/types'
import { engineKeySettings } from '@/app/settings/provider-settings-route'
import { useI18n } from '@/i18n'
import { chatMessageText } from '@/lib/chat-messages'
import { triggerHaptic } from '@/lib/haptics'
import { adoptSpokenReplySession } from '@/lib/spoken-reply'
import { CONVERSATION_LEASE, READ_ALOUD_LEASE, syncTtsLease } from '@/lib/tts-lease'
import { spokenAside, type VoiceAside } from '@/lib/voice-aside'
import {
  isLiveEngineMode,
  LIVE_ENGINE_SIGN_IN,
  LIVE_ENGINE_VENDOR,
  type LiveAuthFallback,
  type LiveEngineMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { authFallbackNotice, engineShortName } from '@/lib/voice-live-copy'
import { type VoiceToolActivity, type VoiceTurnProgress } from '@/lib/voice-progress'
import { clearWakeIndicator, syncWakeIndicatorWithVoice } from '@/lib/wake-indicator'
import type { BusyInputMode } from '@/store/busy-input-mode'
import { $voiceConversationStartRequest, isFreshDraftScope, takeVoiceConversationStart } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import { serverOwnsComposerQueue } from '@/store/composer-queue'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { notify, notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { $todosBySession } from '@/store/todos'
import {
  autoFallbackMode,
  configuredVoiceChatMode,
  engineStatusFor,
  liveEngineToStart,
  refreshVoiceLiveStatus,
  selectedVoiceChatMode,
  setLiveEngineAuth,
  signInForLiveEngine,
  voiceLiveStatusFor
} from '@/store/voice-live'
import {
  retainVoiceAction,
  snapshotVoiceOwner,
  voiceLiveOwnerKey,
  voiceLiveOwnerKeysEditable,
  voiceOwnerPinHeld,
  type VoiceOwnerSnapshot,
  whileVoiceOwnerPinned
} from '@/store/voice-live-owners'
import { $voiceOwner, claimVoice, conversationElsewhere, mintVoiceToken, releaseVoice } from '@/store/voice-owner'
import { $autoSpeakReplies, $voiceStopPhrase, setAutoSpeakReplies } from '@/store/voice-prefs'
import { answerVoicePrompt, pendingVoicePrompt, readCardAnswer, type VoicePrompts, voicePromptSpeech } from '@/store/voice-prompts'
import { retainVoiceStreamPaint } from '@/store/voice-stream-paint'
import {
  cancelWakeUtteranceOffer,
  pauseWakeWord,
  peekWakeUtteranceOffer,
  resumeWakeAfterVoice,
  takeWakeUtteranceOffer
} from '@/store/wake-word'

import type { QueueEditState } from '../composer-utils'
import { pinFloatingComposerCapture } from '../floating-target'
import type { ComposerTarget } from '../focus'
import { markActiveComposer, onComposerDictationRequest, onComposerVoiceToggleRequest } from '../focus'
import { landDictation, useShownLanding, useTakeChat } from '../land-dictation'
import { useComposerScope, useComposerSurfaceId } from '../scope'
import type { ChatBarProps } from '../types'

import { type LiveAdmission, useLiveVoiceAdmissions, voiceReplyReaders } from './live-voice-admissions'
import { useAutoSpeakReplies } from './use-auto-speak-replies'
import { useVoiceConversation } from './use-voice-conversation'
import { useVoiceLiveConversation } from './use-voice-live-conversation'
import { chatLiveHistory } from './use-voice-live-prewarm'
import { useVoiceActionHost } from './use-voice-live-status'
import { useVoiceRecorder } from './use-voice-recorder'
import { useVoiceSpokenLineBinding } from './use-voice-spoken-line-binding'
import { WAKE_CALL_QUIET_MS } from './wake-call-quiet'

interface UseComposerVoiceArgs {
  busy: boolean
  /** Gateway reads for this chat (a queued live request's `prompt.receipt`). */
  requestGateway?: GatewayRequester
  /** The chat's `display.busy_input_mode` (null until loaded). */
  busyInputMode?: BusyInputMode | null
  clearDraft: () => void
  disabled: boolean
  focusInput: () => void
  insertText: (text: string) => void
  /** Interrupt the in-flight agent turn (Stop-button seam) — fired when the
   *  user speaks over the model while it is still generating. */
  onInterrupt?: () => Promise<void> | void
  /** Redirect the running turn (`session.redirect`): a live voice's steer_hermes. */
  onSteer?: ChatBarProps['onSteer']
  /** A note to the running turn with no user bubble (`session.steer`): chained Voice Chat's mid-task words. */
  onSteerHidden?: ChatBarProps['onSteerHidden']
  /** Create the chat for a live call the voice answers itself, from a fresh draft. */
  onStartVoiceChat?: ChatBarProps['onStartVoiceChat']
  onSubmit: ChatBarProps['onSubmit']
  onTranscribeAudio: ChatBarProps['onTranscribeAudio']
  /** Dictation that goes straight out as a turn (`↑` in the strip). */
  onTranscriptAndSend?: (text: string) => void
  /** The queued message being edited in this composer, if any. */
  queueEditRef?: RefObject<null | QueueEditState>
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
const DROPPED_ASIDE: Promise<boolean> = Promise.resolve(false) // an aside its call's agent never got
const DROPPED_SUBMIT: Promise<LiveAdmission> = Promise.resolve(false) // a request its call's agent never got: refused

// health: allow FUNC_LINES -- #170929: voice ownership is part of this lifecycle; splitting the existing wake/TTS/session-switch wiring is separate work
export function useComposerVoice({
  busy,
  requestGateway,
  busyInputMode = null,
  clearDraft,
  disabled,
  focusInput,
  insertText,
  onInterrupt,
  onSteer,
  onSteerHidden,
  onStartVoiceChat,
  onSubmit,
  onTranscribeAudio,
  onTranscriptAndSend,
  queueEditRef,
  sessionId,
  sessionKey,
  sessionHandoff = false,
  target
}: UseComposerVoiceArgs) {
  const { t } = useI18n()
  // A tile's composer speaks ITS transcript, not the primary chat's.
  const { $messages } = useComposerScope()
  // This chat's agent (its status picks the engine, its config takes writes) and deferred actions' host.
  const { host: voiceActionHost, owner: voiceOwner } = useVoiceActionHost()
  // Where the voice's spoken lines are shown (store/voice-spoken-lines.ts): display only, they never
  // become a message, a submit or model input.
  const { beginSpokenLine, endSpokenLines, sendSpokenAside, submitFromVoice } = useVoiceSpokenLineBinding(
    useSessionView().$transcriptStoredId,
    onStartVoiceChat
  )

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
  // The wake phrase started the call (or is starting it), not the user's hand: a false detection
  // has nobody there to end it. Every start by hand clears it.
  const [wakeCall, setWakeCall] = useState(false)
  useEffect(() => (voiceConversationActive ? retainVoiceStreamPaint() : undefined), [voiceConversationActive])
  // Engine selection is latched at conversation START (a Settings change
  // applies to the next conversation, never mid-call).
  const [activeLiveMode, setActiveLiveMode] = useState<null | LiveEngineMode>(null)
  const liveEngineActive = activeLiveMode !== null
  // Engines Auto tried this conversation that would not start (reset at each start).
  const autoRefusedRef = useRef<LiveEngineMode[]>([])
  // Barge-in can retain a submit callback from a render where the interrupted
  // turn was still busy. Read the current gate when its transcript arrives so
  // that stale closure does not silently drop the next voice turn.
  const busyRef = useRef(busy)
  busyRef.current = busy
  // A live call's end notice keeps the "Call again" callback from the render that call ended in:
  // read the current gate when it is clicked, so an old notice cannot restart (and re-pick the
  // engine of) a call already running, nor start one on a composer that is disabled now.
  const callAgainBlockedRef = useRef(false)
  callAgainBlockedRef.current = disabled || voiceConversationActive
  // The one pending start (a dictation hand-off, or a first press waiting on this agent's voice
  // status). Every teardown — chat switch, another composer taking the mic, end, unmount —
  // clears it, so a start that resolves afterwards is dropped.
  const handoffRef = useRef<symbol | null>(null)
  // The owner the current (or last) call started on: the call, its callbacks and its notices are
  // that agent's from start to end (`onCall` drops a callback once the composer resolves elsewhere).
  const callOwnerRef = useRef<null | VoiceOwnerSnapshot>(null)
  const onCall = <A extends unknown[], R>(fn: (...args: A) => R, dropped: R) =>
    whileVoiceOwnerPinned(voiceActionHost, () => callOwnerRef.current, fn, dropped)
  const ownsWakeIndicatorRef = useRef(false)
  const previousSessionIdRef = useRef(sessionId)
  const voiceStartRequest = useStore($voiceConversationStartRequest)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- session-id adopt token, not an atom mirror
  useEffect(() => {
    adoptSpokenReplySession(previousSessionIdRef.current, sessionId)
    previousSessionIdRef.current = sessionId
  }, [sessionId])

  const chat = useTakeChat(sessionKey, sessionHandoff)
  const landing = useShownLanding({ chat, insertText, onTranscriptAndSend, queueEditRef })
  const [voiceToken] = useState(mintVoiceToken)
  const {
    cancel: discardTake,
    dictate,
    finishDictation,
    haltDictation,
    hasDictation,
    leave: leaveDictation,
    stopAndSend,
    takeBackSend,
    voiceActivityState,
    voiceStatus
  } = useVoiceRecorder({
    focusInput,
    // Claim on the click, not when permission resolves. A later click cancels
    // this pending mic generation through the same listener as a call.
    onDictationChange: active => {
      if (active) {
        landing.onTakeStart()
        claimVoice(voiceToken, false)
      } else {
        releaseVoice(voiceToken)
      }
    },
    onLateTranscript: (text, take, preview) => landDictation(chat.key, text, take, preview),
    onTranscript: landing.onTranscript,
    onTranscriptAndSend: landing.onTranscriptAndSend,
    onTranscribeAudio
  })

  const surfaceId = useComposerSurfaceId()
  const capturing = voiceConversationActive || voiceStatus !== 'idle'

  // Voice input belongs to one composer at a time; while another chat's conversation is live, the
  // wake word (and, in this window, warm voice) are that conversation's to release.
  useLayoutEffect(() => {
    if (voiceConversationActive) {
      claimVoice(voiceToken, true)
    } else if (!hasDictation()) {
      releaseVoice(voiceToken)
    }
  }, [hasDictation, voiceConversationActive, voiceToken])

  useLayoutEffect(() => () => releaseVoice(voiceToken), [voiceToken])

  useLayoutEffect(() => {
    if (surfaceId && capturing) {
      return pinFloatingComposerCapture(surfaceId)
    }
  }, [capturing, surfaceId])

  // The chat's reply readers: auto-speak's newest reply, a voice turn's unspoken speech, and
  // a live voice's answer (the turn's text after its last tool call).
  const { consumePendingResponse, pendingLiveAnswer, pendingResponse, pendingTurnResponse } = voiceReplyReaders(
    () => $messages.get(),
    sessionId,
    () => busyRef.current
  )

  // A call started from dictation keeps the words dictated into the draft: its spoken turns never
  // clear them (the user may still send or edit them after the call).
  const keepDraftRef = useRef(false)

  const clearDraftForVoice = () => {
    if (!keepDraftRef.current) {
      clearDraft()
    }
  }

  const submitVoiceTurn = async (text: string, voiceAside?: VoiceAside) => {
    if (busyRef.current) {
      return
    }

    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraftForVoice()
    await submitFromVoice(() => onSubmit(text, { voiceTurn: true, ...(voiceAside && { voiceAside }) }))
  }

  // Each live request's owner admission: its send, the call's turn starts, receipt reads and
  // cancels (on the route the send went out on).
  const {
    admissionStatus,
    cancelAdmission,
    send: sendAdmitted,
    turnStarts
  } = useLiveVoiceAdmissions(sessionId, requestGateway, voiceConversationActive)

  /** A GPT-Live delegation → Hermes turn. The bubble and the persisted row are
   *  what the user said; the transcript window rides the model input only. */
  const submitLiveDelegation = async (text: string, voiceContext: string): Promise<LiveAdmission> => {
    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraftForVoice()

    return sendAdmitted(submissionId =>
      submitFromVoice(() => onSubmit(text, { submission_id: submissionId, surface: 'voice-live', voiceContext }))
    )
  }

  /** Recent text turns of this chat, as the live voice model's startup history. */
  const seedLiveHistory = () => chatLiveHistory($messages.get())

  /** The tool Hermes is running right now, for quiet progress in the voice. */
  const activeTool = (): null | VoiceToolActivity => {
    const last = $messages.get().findLast(m => m.role === 'assistant' && !m.hidden)
    const running = last?.parts.findLast(part => part.type === 'tool-call' && part.result === undefined)

    return running && running.type === 'tool-call'
      ? {
          args: running.args as Record<string, unknown> | undefined,
          name: running.toolName
        }
      : null
  }

  const activeToolLabel = () => activeTool()?.name ?? null

  /** Clarify questions and approvals this chat's turn blocks on, asked and answered by voice. */
  const voicePrompts: VoicePrompts = {
    answer: answerVoicePrompt,
    readAnswer: readCardAnswer,
    pending: () => pendingVoicePrompt(sessionId),
    speech: (prompt, again) =>
      voicePromptSpeech(
        prompt,
        {
          approval: t.notifications.voice.promptApproval,
          choices: t.notifications.voice.promptChoices,
          notChosen: t.notifications.voice.promptNotChosen
        },
        again
      )
  }

  /** How far the running turn has got, for the live voice's status notes. */
  const turnProgress = (): VoiceTurnProgress => {
    const messages = $messages.get()
    const turn = messages.slice(messages.findLastIndex(m => m.role === 'user') + 1)
    const assistant = turn.filter(m => m.role === 'assistant' && !m.hidden)
    const stepsDone = assistant
      .flatMap(m => m.parts)
      .filter(p => p.type === 'tool-call' && p.result !== undefined).length
    const lastText = assistant.length ? chatMessageText(assistant[assistant.length - 1]).trim() : ''
    const todos =
      (sessionId ? $todosBySession.get()[sessionId] : undefined)?.filter(t => t.status !== 'cancelled') ?? []

    return {
      commentary: lastText.split(/(?<=[.!?])\s+/).at(-1) || undefined,
      stepsDone,
      todo: todos.length
        ? {
            current: todos.find(t => t.status === 'in_progress')?.content,
            done: todos.filter(t => t.status === 'completed').length,
            total: todos.length
          }
        : undefined,
      tool: activeTool()
    }
  }

  const wakePausedRef = useRef(false)
  // Resolves once the in-flight wake.pause round-trip completes (mic released by
  // the wake listener). The conversation awaits this before opening its own mic
  // so the two never contend for the device — on Windows especially, opening the
  // capture device while the wake listener still holds it makes getUserMedia
  // fail and the conversation never starts listening.
  const wakePauseBarrierRef = useRef<Promise<void> | null>(null)
  const resolvedOwner = resolveOwnerNow(voiceOwner)
  const chatOwnerKey = backendScopeKey(resolvedOwner.connectionId, resolvedOwner.profile)

  /** Turn the conversation on with the engine `voice.voice_chat_mode` selects,
   *  decided in the same state batch so the other engine never sees a frame of
   *  `enabled`. A live mode selected without its API key configured on the
   *  gateway falls back to chained with a notice rather than a dead button.
   *  Every start reads the CURRENT setting: "Call again" after a live call
   *  ends goes through here too, so an engine picked in between is the one
   *  that connects (and bills), never the call that just ended. */
  const beginConversation = useCallback(
    (status: null | VoiceLiveStatus) => {
      const mode = selectedVoiceChatMode(status)
      const liveMode = liveEngineToStart(status)

      if (isLiveEngineMode(mode)) {
        const provider = engineStatusFor(status, mode)
        const signIn = LIVE_ENGINE_SIGN_IN[mode]

        if (!liveMode) {
          notify({
            id: 'voice-live-unavailable',
            kind: 'warning',
            message: t.notifications.voice.liveUnavailable(provider?.reason ?? status?.reason ?? 'not configured'),
            ...(signIn && {
              action: {
                label: t.composer.voiceEngineSignIn(signIn.account),
                onClick: retainVoiceAction(voiceActionHost, held => signInForLiveEngine(signIn.provider, held ?? undefined))
              }
            })
          })
        }
      }

      autoRefusedRef.current = []
      const owner = snapshotVoiceOwner(voiceActionHost)
      callOwnerRef.current = owner
      // A live engine cannot consume the retained PCM: release a pending
      // offer for this owner so its capture chain is not stranded.
      const offer = peekWakeUtteranceOffer()
      if (liveMode && offer?.ownerKey === owner.key) {
        cancelWakeUtteranceOffer()
      }
      setActiveLiveMode(liveMode)
      setVoiceConversationActive(true)
      recordFeatureUse('voice_conversation')
    },
    [t, voiceActionHost]
  )

  // A press (click, shortcut, reconnect) before this chat's own agent has answered reads that
  // agent's status first: another agent's engine, or chained by default, must never start. The
  // read is a pending start: a teardown meanwhile, a disabled composer or another owner drops it.
  const activateConversation = useCallback(() => {
    const owner = voiceActionHost.owner()
    const status = voiceLiveStatusFor(owner)

    if (status !== null || !voiceLiveOwnerKey(owner)) {
      beginConversation(status)

      return
    }

    if (handoffRef.current) {
      return
    }

    const token = Symbol()
    handoffRef.current = token
    const start = retainVoiceAction(
      voiceActionHost,
      (_held, read: null | VoiceLiveStatus) => beginConversation(read),
      () => handoffRef.current === token && !callAgainBlockedRef.current
    )
    void refreshVoiceLiveStatus(owner)
      .catch(() => null)
      .then(read => {
        start(read)

        if (handoffRef.current === token) {
          handoffRef.current = null
        }
      })
  }, [beginConversation, voiceActionHost])

  // "Call again" on a retained end notice: made each render, so the notice holds the agent its
  // call ended on.
  const callAgain = retainVoiceAction(
    voiceActionHost,
    () => {
      setWakeCall(false)
      activateConversation()
    },
    () => !callAgainBlockedRef.current,
    callOwnerRef.current ?? undefined
  )

  const chainedConversation = useVoiceConversation({
    activeToolLabel,
    asideRows: () => $messages.get().filter(message => message.voiceAside === true).length,
    busy,
    consumePendingResponse,
    enabled: voiceConversationActive && !liveEngineActive,
    onFatalError: () => setVoiceConversationActive(false),
    // Speaking over the model mid-generation interrupts the in-flight turn —
    // the same seam as the Stop button — so the interjection becomes the next
    // turn instead of waiting behind a reply the user already rejected.
    onInterrupt: onInterrupt && onCall(onInterrupt, undefined),
    // Words said while the turn runs join it as the user's own words, marked spoken: the backend frames
    // them for the model (it answers them briefly and keeps working).
    onAside: onSteerHidden
      ? onCall((text: string) => sendSpokenAside(() => onSteerHidden(text, spokenAside('chained'))), DROPPED_ASIDE)
      : undefined,
    voicePrompts,
    // A spoken stop command ("stop", "never mind", "goodbye", …) ends the
    // hands-free conversation. Flipping the flag is the authoritative off
    // switch — the enabled=false prop + effect below drive conversation.end()
    // teardown (mic close, wake re-arm).
    onStopWord: () => setVoiceConversationActive(false),
    // A call the wake phrase started ends itself when nobody speaks (wake-call-quiet.ts).
    quietLimitMs: wakeCall ? WAKE_CALL_QUIET_MS : null,
    onQuietEnd: () => setVoiceConversationActive(false),
    beginSpokenLine,
    // Said as the turn finished, its answer unheard: sent as an aside's follow-up (the user's words,
    // marked spoken; the backend's chained note tells that turn to give the unheard answer again).
    onSubmit: onCall(
      (text: string, followsUnheardAnswer?: boolean) =>
        submitVoiceTurn(text, followsUnheardAnswer ? spokenAside('chained') : undefined),
      undefined
    ),
    onTranscribeAudio,
    pendingResponse: pendingTurnResponse,
    // Before the conversation opens the mic, wait for any in-flight wake.pause
    // to finish releasing the capture device (see wakePauseBarrierRef).
    beforeMicOpen: () => wakePauseBarrierRef.current ?? undefined,
    // First turn after a wake: hand over the retained pre-wake PCM instead of
    // opening a stream. Claimed only for the owner the wake was addressed to;
    // single-consumption — the next turn records normally.
    captureLease: () => {
      const offer = peekWakeUtteranceOffer()
      const owner = callOwnerRef.current

      if (!offer || !owner || offer.ownerKey !== owner.key) {
        return null
      }

      return takeWakeUtteranceOffer()?.lease ?? null
    },
    callOwner: onCall((): false | null | OwnerScope => callOwnerRef.current?.resolved ?? null, false)
  })

  /** Auto promised the best voice that works, not the first one with a credential: when that
   *  engine's session is refused (rejected key, vendor 4xx/5xx), move this call to the next engine
   *  with a credential, else chained, and say once which one and why. A chosen engine keeps
   *  failing loudly instead (the hook's own error toast). */
  const fallBackFromRefusedEngine = (error: unknown, refused: LiveEngineMode): boolean => {
    // The call's own agent, pinned when it started: the composer may show another one by now.
    const pin = callOwnerRef.current ?? snapshotVoiceOwner(voiceActionHost)
    const owner = pin.owner
    const status = voiceLiveStatusFor(owner)

    if (configuredVoiceChatMode(status) !== 'auto') {
      return reportRefusedSubscription(error, refused)
    }

    // A restart is due: it runs only on the call's own agent. When the composer resolves to
    // another one by now, the call ends instead of continuing on that agent's settings.
    if (!voiceOwnerPinHeld(voiceActionHost, pin)) {
      setVoiceConversationActive(false)

      return true
    }

    autoRefusedRef.current = [...autoRefusedRef.current, refused]
    const next = autoFallbackMode(status, autoRefusedRef.current)
    notify({
      // The Keys page edits the active route's agent: no shortcut for another agent's key.
      ...(voiceLiveOwnerKeysEditable(owner) && {
        action: {
          label: t.notifications.actions.openKeys,
          onClick: retainVoiceAction(
            voiceActionHost,
            () => requestRoute(engineKeySettings(refused, owner)),
            voiceLiveOwnerKeysEditable,
            pin
          )
        }
      }),
      detail: error instanceof Error ? error.message : undefined,
      id: 'voice-auto-fallback',
      kind: 'warning',
      message: t.notifications.voice.autoFallback(
        engineShortName(t.composer, refused),
        LIVE_ENGINE_VENDOR[refused],
        engineShortName(t.composer, next)
      )
    })
    setActiveLiveMode(isLiveEngineMode(next) ? next : null)

    return true
  }

  /** A chosen engine whose call went to the subscription and was refused (allowance used up, or
   *  voice not in the plan): say so in the user's words and offer the API key, switching this
   *  engine to it in one click when a key exists. Anything else keeps the hook's own toast. */
  const reportRefusedSubscription = (error: unknown, refused: LiveEngineMode): boolean => {
    // The call's own agent, pinned when it started; its notice acts only while the composer still
    // shows that agent.
    const pin = callOwnerRef.current ?? snapshotVoiceOwner(voiceActionHost)
    const owner = pin.owner
    const engine = engineStatusFor(voiceLiveStatusFor(owner), refused)
    const signIn = LIVE_ENGINE_SIGN_IN[refused]

    // auto with a key or Nous credits: those were tried after the plan, so the failure is theirs (the
    // hook's own toast carries the reason); only a call that ended on the plan is the plan's.
    const endedOnPlan =
      engine?.credentials?.subscription &&
      (engine.auth === 'subscription' ||
        (engine.auth === 'auto' && !engine.credentials.apiKey && !engine.credentials.nous))

    if (!signIn || !endedOnPlan) {
      return false
    }

    const hasKey = engine?.credentials?.apiKey === true
    const action = hasKey
      ? {
          label: t.notifications.voice.useApiKey(LIVE_ENGINE_VENDOR[refused]),
          onClick: retainVoiceAction(
            voiceActionHost,
            held => {
              void setLiveEngineAuth(refused, 'api_key', held).catch(err =>
                notifyError(err, t.composer.voiceEngineChangeFailed)
              )
            },
            undefined,
            pin
          )
        }
      : voiceLiveOwnerKeysEditable(owner)
        ? {
            label: t.notifications.actions.openKeys,
            onClick: retainVoiceAction(
              voiceActionHost,
              () => requestRoute(engineKeySettings(refused, owner)),
              voiceLiveOwnerKeysEditable,
              pin
            )
          }
        : undefined
    notify({
      ...(action && { action }),
      detail: error instanceof Error ? error.message : undefined,
      id: 'voice-subscription-refused',
      kind: 'warning',
      message: t.notifications.voice.subscriptionRefused(
        engineShortName(t.composer, refused),
        signIn.plan,
        LIVE_ENGINE_VENDOR[refused],
        hasKey
      )
    })
    setVoiceConversationActive(false)

    return true
  }

  /** The call is up, but not on the credential Auto tried first: the plan or the API key could
   *  not take it, so it runs on the API key or the Nous credits. Say so once. */
  const noteAuthFallback = (fallback: LiveAuthFallback, mode: LiveEngineMode) => {
    const message = authFallbackNotice(t, fallback, mode)

    if (message) {
      notify({ detail: fallback.detail || undefined, id: 'voice-auth-fallback', kind: 'warning', message })
    }
  }

  const liveConversation = useVoiceLiveConversation({
    turnProgress,
    voicePrompts,
    beforeMicOpen: () => wakePauseBarrierRef.current ?? undefined,
    busy,
    // A legacy gateway keeps its queue in the renderer and refuses a busy send: keep the interrupt there.
    busyInputMode: serverOwnsComposerQueue(sessionId ?? sessionKey) ? busyInputMode : null,
    consumePendingResponse,
    enabled: voiceConversationActive && activeLiveMode !== null,
    mode: activeLiveMode ?? 'gpt-live',
    // The user's own words, marked said to a live voice: the backend frames them for the model
    // (voice_turn_route.VOICE_LIVE_ASIDE_NOTE: the voice already replied).
    onAside: onSteerHidden
      ? onCall(
          (text: string) =>
            sendSpokenAside(() => onSteerHidden(text.replace(/\s+/g, ' ').trim(), spokenAside('live'))),
          DROPPED_ASIDE
        )
      : undefined,
    onAuthFallback: noteAuthFallback,
    onFatalError: () => setVoiceConversationActive(false),
    onReconnect: callAgain,
    callOwner: () => callOwnerRef.current?.resolved ?? null,
    onInterrupt: onInterrupt && onCall(onInterrupt, undefined),
    onStartFailed: fallBackFromRefusedEngine,
    onStopWord: () => setVoiceConversationActive(false),
    // A call the wake phrase started ends itself when nobody speaks (wake-call-quiet.ts).
    quietLimitMs: wakeCall ? WAKE_CALL_QUIET_MS : null,
    onQuietEnd: () => setVoiceConversationActive(false),
    // A live voice's steer_hermes, marked spoken: its correction row continues the voice turn (and is
    // where the redirected answer starts: live-voice-corrections.ts).
    onSteer: onSteer
      ? onCall((text: string, steerMode: 'interrupt' | 'steer' = 'interrupt') => onSteer(text, steerMode, spokenAside('live')), false)
      : undefined,
    beginSpokenLine,
    // Dispatched only while the composer still resolves to the call's agent: a dropped submit was
    // never sent, so it is a refusal (the hook releases the call), never an unbound legacy ack.
    onSubmit: onCall(submitLiveDelegation, DROPPED_SUBMIT),
    admissionStatus,
    cancelAdmission,
    pendingResponse: pendingLiveAnswer,
    seedHistory: seedLiveHistory,
    // Admission tracking only where the owner admits prompts (a legacy gateway's ack names none).
    turnStarts: serverOwnsComposerQueue(sessionId ?? sessionKey) ? turnStarts : undefined
  })

  // Chained Voice Chat's waveform is the shared mic's level; its live words are the turn's live STT.
  const chainedView = {
    ...chainedConversation,
    micLevelStore: chainedConversation.levelStore,
    wordsStore: chainedConversation.liveTranscript
  }
  const conversation = liveEngineActive ? liveConversation : chainedView

  useEffect(() => {
    if (!voiceConversationActive) {
      // After the conversation hooks filed what the call was saying (their effects run first).
      endSpokenLines()
      // An unclaimed wake offer for this call is released when the call ends;
      // its wake pause/resume lifecycle owns re-arming the ear.
      const owner = callOwnerRef.current
      const offer = peekWakeUtteranceOffer()
      if (owner && offer?.ownerKey === owner.key) {
        cancelWakeUtteranceOffer()
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runs on the call's on/off edge only
  }, [voiceConversationActive])

  useEffect(() => {
    if (!voiceConversationActive) {
      // Prefetch so the first press picks the right engine without a round trip, from the
      // settings of the agent this chat belongs to (a Bot chat keeps the launch profile active).
      void refreshVoiceLiveStatus(voiceOwner).catch(() => undefined)
    }
  }, [voiceConversationActive, voiceOwner])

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
      const owner = callOwnerRef.current
      const offer = peekWakeUtteranceOffer()
      if (owner && offer?.ownerKey === owner.key) {
        cancelWakeUtteranceOffer()
      }
    },
    []
  )

  // The `composer.voice` hotkey toggles the conversation. Starting
  // with STT unconfigured lets the conversation surface its own "configure
  // speech-to-text" notice rather than silently no-opping.
  // Talk while dictating: dictation turns off first (the mic is released and its words land in the
  // draft), then the call starts on a free mic. One hand-off at a time; a call the user ended or a
  // composer disabled meanwhile is not started.
  const cancelDictation = () => {
    handoffRef.current = null
    discardTake()
  }

  useLayoutEffect(
    () => () => {
      handoffRef.current = null
    },
    []
  )

  const finishDictationRef = useRef(finishDictation)
  finishDictationRef.current = finishDictation

  const startCall = useCallback(() => {
    if (!hasDictation()) {
      keepDraftRef.current = false
      activateConversation()

      return
    }

    if (handoffRef.current) {
      return
    }

    const token = Symbol()
    handoffRef.current = token
    // Retained before the wait: dictation may finish after a chat switch, an owner change or an
    // unmount, and the call then belongs to nobody.
    const proceed = retainVoiceAction(
      voiceActionHost,
      () => {
        handoffRef.current = null
        keepDraftRef.current = true
        activateConversation()
      },
      () => handoffRef.current === token && !callAgainBlockedRef.current
    )
    void finishDictationRef.current().then(() => {
      proceed()

      if (handoffRef.current === token) {
        handoffRef.current = null
      }
    })
  }, [activateConversation, hasDictation, voiceActionHost])

  const toggleVoiceConversation = useCallback(() => {
    if (voiceConversationActive) {
      setVoiceConversationActive(false)
      void conversation.end()

      return
    }

    if (disabled) {
      return
    }

    // Explicit start: the user took the mic by hand, so a pending wake handoff is
    // abandoned (its retained PCM belongs to a wake turn) and the conversation
    // records normally. A hand start is not a wake call.
    setWakeCall(false)
    cancelWakeUtteranceOffer()
    startCall()
  }, [conversation, disabled, startCall, voiceConversationActive])

  useEffect(
    () => onComposerVoiceToggleRequest(toggled => toggled === target && toggleVoiceConversation()),
    [target, toggleVoiceConversation]
  )

  // A press puts the user in this chat: Escape is this chat's, and the words may take the keyboard.
  const dictateHere = () => {
    markActiveComposer(target)
    dictate()
  }

  const dictateHereRef = useRef(dictateHere)
  dictateHereRef.current = dictateHere

  // The bindable `composer.dictate` action shares the mic button's callback,
  // including its recording/transcribing state machine. A disabled composer
  // can stop an active recording, but cannot start one. An explicit mic start
  // takes the device away from a pending wake handoff — abandon the offer so
  // its capture chain releases instead of contending.
  useEffect(
    () =>
      onComposerDictationRequest(requested => {
        if (requested === target && (!disabled || voiceStatus === 'recording')) {
          cancelWakeUtteranceOffer()
          dictateHereRef.current()
        }
      }),
    [disabled, target, voiceStatus]
  )

  useEffect(() => {
    if (target !== 'main' || disabled || voiceConversationActive) {
      return
    }

    // A wake start aimed at another chat owner belongs to that composer's
    // start: leave the one-shot request and the offer for it.
    const offer = peekWakeUtteranceOffer()
    if (offer && offer.ownerKey !== chatOwnerKey) {
      return
    }

    if (!takeVoiceConversationStart(voiceStartRequest)) {
      return
    }

    // A start already waiting (a press during dictation or a status read) keeps its origin.
    if (!handoffRef.current) {
      setWakeCall(true)
    }

    // A wake-origin start claims the pending first-utterance handoff (owner
    // gate: the main composer only — a tile composer must never consume the
    // clip). Peeked above, so an offer aimed at another profile was already left
    // untouched for its rightful owner.
    if (offer) {
      const claimed = takeWakeUtteranceOffer()

      wakeLeaseRef.current = claimed?.lease ?? null
    }

    startCall()
  }, [chatOwnerKey, disabled, startCall, target, voiceConversationActive, voiceStartRequest])

  const resumeWakeIfPaused = useCallback(() => {
    if (!wakePausedRef.current) {
      return
    }

    wakePausedRef.current = false
    wakePauseBarrierRef.current = null
    // Reconcile, don't just resume: the wake word is a persistent setting, so
    // ending a voice chat must re-arm the listener whenever config says
    // enabled — including when the raw resume loses the mic-release race.
    if (!conversationElsewhere(voiceToken)) {
      void resumeWakeAfterVoice()
    }
  }, [voiceToken])

  // The ref is a request token (did WE issue wake.pause?), not an atom mirror —
  // it guards resumeWakeIfPaused from resuming a detector another surface owns.
  const pauseWakeForVoice = useCallback(() => {
    wakePausedRef.current = true

    const barrier = (async () => {
      try {
        await pauseWakeWord()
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

  // Speech-output toggles are TTS warm-up / release signals. A voice conversation holds this
  // window's lease on its call's agent (pre-loads the engine so the first spoken reply doesn't
  // start with dead air), only while the composer still shows that agent; ending it releases the
  // lease. Fire-and-forget — the toggle never waits on or fails from this.
  useEffect(() => {
    const pin = callOwnerRef.current
    const wanted = voiceConversationActive && !liveEngineActive && (!pin || voiceOwnerPinHeld(voiceActionHost, pin))

    if (wanted || !conversationElsewhere(voiceToken, true)) {
      void syncTtsLease(CONVERSATION_LEASE, wanted, pin?.resolved)
    }
  }, [liveEngineActive, voiceActionHost, voiceConversationActive, voiceToken])

  useEffect(
    () => () => {
      if (!conversationElsewhere(voiceToken, true)) {
        void syncTtsLease(CONVERSATION_LEASE, false)
      }
    },
    [voiceToken]
  )

  // "Read replies aloud" is the same signal, held for as long as the toggle is
  // on (it mirrors voice.auto_tts, so this also warms at startup when the
  // preference is already set).
  const autoSpeakReplies = useStore($autoSpeakReplies)

  useEffect(() => {
    void syncTtsLease(READ_ALOUD_LEASE, autoSpeakReplies)
  }, [autoSpeakReplies])

  // Explicit start/end for the on-screen conversation controls (the hotkey uses
  // the gated toggle above).
  const startConversation = useCallback(() => {
    setWakeCall(false)
    startCall()
  }, [startCall])

  const endConversation = useCallback(() => {
    handoffRef.current = null
    setVoiceConversationActive(false)
    void conversation.end()
  }, [conversation])

  // A running call is its pinned agent's: once the composer resolves to another one (its chat's
  // owner, or the ambient route), the call ends before another callback can dispatch for it.
  const requestScope = useStore($apiRequestScope)
  useEffect(() => {
    const pin = callOwnerRef.current

    if (voiceConversationActive && pin && !voiceOwnerPinHeld(voiceActionHost, pin)) {
      endConversation()
    }
  }, [endConversation, requestScope, voiceActionHost, voiceConversationActive, voiceOwner])

  // ChatBar stays mounted across chat switches (HADESK-620), so the microphone
  // and hands-free conversation no longer unmount with the chat they started
  // in: Chat A's speech would insert or submit into Chat B. Let go of both when
  // the composer's durable scope changes; dictated words go to Chat A's draft.
  // The announced fresh-draft → created-session handoff is the same chat, so it
  // does not count as a switch.
  const previousSessionKeyRef = useRef(sessionKey)
  const leaveDictationRef = useRef(leaveDictation)
  leaveDictationRef.current = leaveDictation
  const conversationEndRef = useRef(conversation.end)
  conversationEndRef.current = conversation.end
  const voiceActiveRef = useRef(voiceConversationActive)
  voiceActiveRef.current = voiceConversationActive

  useLayoutEffect(() => {
    const previous = previousSessionKeyRef.current
    previousSessionKeyRef.current = sessionKey

    if (!previous || previous === sessionKey) {
      return
    }

    if (isFreshDraftScope(previous) && sessionHandoff) {
      return
    }

    handoffRef.current = null
    leaveDictationRef.current((text, take, preview) => landDictation(previous, text, take, preview))

    if (voiceActiveRef.current) {
      setVoiceConversationActive(false)
      void conversationEndRef.current()
    }
  }, [sessionHandoff, sessionKey])

  // Another chat started voice input: this one lets go of the mic. Dictated words stay in its draft.
  useEffect(
    () =>
      $voiceOwner.listen(owner => {
        if (!owner || owner.token === voiceToken) {
          return
        }

        handoffRef.current = null
        void finishDictationRef.current(true)

        if (voiceActiveRef.current) {
          setVoiceConversationActive(false)
          void conversationEndRef.current()
        }
      }),
    [voiceToken]
  )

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
    // The chat's Stop/Esc: what a live call still has in flight is cancelled with the run, and a
    // dictation ends too (its words stay in the draft, unsent): Stop never leaves a microphone open.
    cancelVoicePending: () => {
      liveConversation.cancelPending()
      void haltDictation()
    },
    conversation,
    dictate: dictateHere,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    stopDictation: dictateHere,
    stopAndSend: () => {
      // As for `dictateHere`.
      markActiveComposer(target)
      stopAndSend()
    },
    takeBackSend,
    voiceActivityState,
    voiceConversationActive,
    voiceStatus
  }
}

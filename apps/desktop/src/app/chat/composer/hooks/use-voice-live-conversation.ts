import { atom, type WritableAtom } from 'nanostores'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { sanitizeTextForSpeech } from '@/lib/speech-text'
import {
  type LiveAuthFallback,
  type LiveEngineMode,
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  type VoiceLiveDelegationOptions,
  type VoiceLiveHandlers,
  type VoiceLiveTransport,
  wrapUpLine
} from '@/lib/voice-live'
import { LIVE_ENGINES } from '@/lib/voice-live-engines'
import { ProgressCadence, VoiceFloor } from '@/lib/voice-live-floor'
import { replySentences, SpokenLedger, unheardAnswerContext } from '@/lib/voice-live-reply'
import { voiceFinishedNote, voiceProgressNote, type VoiceTurnProgress } from '@/lib/voice-progress'
import { capSpokenReply, cutReplyClosing } from '@/lib/voice-reply-length'
import { isVoiceStatusQuestion, isVoiceStopCommand, withoutStatusQuestions } from '@/lib/voice-stop-word'
import { notify, notifyError } from '@/store/notifications'
import type { VoicePrompts } from '@/store/voice-prompts'
import type { VoiceSpokenLineSink } from '@/store/voice-spoken-lines'

import { useComposerScope } from '../scope'

import { createLiveMicFeed, type LiveMicFeed } from './live-mic-feed'
import { LiveAskedCard } from './live-voice-asked-card'
import { LiveVoiceCaptions } from './live-voice-captions'
import { LiveVoiceCorrections, type PendingVoiceResponse } from './live-voice-corrections'
import { LiveFinishedNote } from './live-voice-finished-note'
import { answeredByVoice, delegationPrompt, delegationTurn, requestKey } from './live-voice-prompt'
import { micError } from './use-mic-recorder'
import type { ConversationStatus } from './use-voice-conversation'

/** How long an accepted delegation may sit before the gateway shows the turn running. */
const SUBMIT_SETTLE_GRACE_MS = 15_000
const IDLE_SETTLE_MS = 1_500
/** Idle hold after an accepted steer: the redirect seals the partial answer and restarts the turn. */
const STEER_SETTLE_MS = 4_000
/** Quiet after the last user transcript fragment before the utterance is judged
 *  as a whole ("stop" ends the chat; "stop the container" is a request). */
const UTTERANCE_SETTLE_MS = 1_500
// A bare stop phrase ends the chat only once this much more time passes with
// no further user words: "Stop. Actually, …" transcribes "Stop." first, and
// the request after the pause must interrupt, not hang up.
const STOP_FOLLOW_UP_MS = 1_500
// GPT-Live cancels its own automatic spoken acknowledgement on ANY thinking append, so the
// first status note waits until that acknowledgement has had time to start.
const PROGRESS_NOTE_HOLD_MS = 2_500

interface VoiceLiveConversationOptions {
  busy: boolean
  chatId?: null | string
  enabled: boolean
  /** Which live engine to mount (latched at conversation start). */
  mode?: LiveEngineMode
  /** Redirect the Hermes turn already running (`session.redirect`); false when refused. */
  onSteer?: (text: string) => Promise<boolean> | boolean
  /** Hand the running turn what the user said that the voice did not hand off (`session.steer`, a
   *  hidden note: Hermes applies it if it changes the task); false when the turn could not take it. */
  onAside?: (text: string) => Promise<boolean> | boolean
  onFatalError?: () => void
  /** The session for `mode` would not start (not a microphone error). Return true when the caller
   *  moved the conversation to another engine (or reported the failure itself): the hook then
   *  reports nothing. */
  onStartFailed?: (error: unknown, mode: LiveEngineMode) => boolean
  /** The call started on the API key because the subscription refused it or ran out. */
  onAuthFallback?: (fallback: LiveAuthFallback, mode: LiveEngineMode) => void
  /** Start a new call after the service ended this one (the end notice's "Call again"). */
  onReconnect?: () => void
  /** Only an explicit cancellation of the call’s active delegation may stop work. */
  onInterrupt?: () => Promise<void> | void
  onStopWord?: () => void
  /** Submit a Hermes turn: `text` is the user's last words (the bubble and the
   *  persisted row), `voiceContext` the recent spoken exchange for the model. */
  onSubmit: (text: string, voiceContext: string) => Promise<void> | void
  /** The voice starts a line in its own words: where to show it once it is over (bound now, to
   *  the chat on screen), or null. Shown in the chat only (store/voice-spoken-lines.ts), never
   *  submitted or given to any model. */
  beginSpokenLine?: () => null | VoiceSpokenLineSink
  pendingResponse: () => PendingVoiceResponse | null
  consumePendingResponse: () => void
  /** Text turns to seed the live model with when the session opens. */
  seedHistory: () => LiveHistoryMessage[]
  /** How far the running turn has got (quiet progress for the voice). */
  turnProgress?: () => null | VoiceTurnProgress
  /** A clarify question or approval the turn is blocked on: asked aloud, answered by voice. */
  voicePrompts?: VoicePrompts
  beforeMicOpen?: () => Promise<void> | void
}

/** Our own machine reasons a live call can end with, each with i18n copy. */
const LIVE_ENDED_COPY: Record<string, 'liveEndedClosed' | 'liveEndedConnectionLost' | 'liveEndedSessionLimit'> = {
  '': 'liveEndedClosed',
  closed: 'liveEndedClosed',
  connection_lost: 'liveEndedConnectionLost',
  session_limit: 'liveEndedSessionLimit'
}

/** Ends the service caused, after which "Call again" starts a fresh call. */
export const RECONNECTABLE_LIVE_ENDS = new Set(['closed', 'connection_lost', 'session_limit'])

/**
 * Body of the session-end toast. `connection_lost`, `closed` and `session_limit`
 * are our own machine reasons (`lib/voice-live.ts`, `lib/realtime-socket-live.ts`)
 * and get i18n copy; so does a blank reason, which has no wording of its own. Any
 * other reason is server-sent and unbounded, so it passes through verbatim
 * (issue #111987 — no redaction claim for vendor strings).
 */
export function liveEndedMessage(
  reason: string,
  usageSeconds: null | number,
  copy: { liveEndedClosed: string; liveEndedConnectionLost: string; liveEndedSessionLimit: string }
): string {
  const raw = reason?.trim() ?? ''
  const key = LIVE_ENDED_COPY[raw]
  const text = key ? copy[key] : raw

  return usageSeconds != null ? `${text} (${Math.round(usageSeconds)}s)` : text
}

/**
 * Live voice conversation engine (GPT-Live, Grok Voice or Gemini Live, from
 * `LIVE_ENGINES`) — same public shape as `useVoiceConversation` so the
 * composer can mount either from `voice.voice_chat_mode`. Hanging up closes
 * the vendor session only: a delegated Hermes turn still running finishes in
 * the chat.
 *
 * Status mapping: `listening` = session up, voice idle; `speaking` = the
 * remote track is producing audio; `thinking` = a delegation is in flight in
 * Hermes. There is no `transcribing` phase: the voice model owns speech.
 */
export function useVoiceLiveConversation({
  busy,
  chatId,
  enabled,
  mode = 'gpt-live',
  onAuthFallback,
  onFatalError,
  onAside,
  onReconnect,
  onInterrupt,
  onStartFailed,
  onSteer,
  onStopWord,
  onSubmit,
  beginSpokenLine,
  pendingResponse,
  consumePendingResponse,
  seedHistory,
  turnProgress,
  voicePrompts,
  beforeMicOpen
}: VoiceLiveConversationOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const [status, setStatus] = useState<ConversationStatus>('idle')
  const [muted, setMuted] = useState(false)
  // Level is a coarse speaking/quiet signal here, but it shares the composer's
  // level-store contract so the meter never lands in ChatBar's render path.
  // Lazily initialized inside the ref: useRef(atom(0)) would allocate and
  // discard an atom on every render of the composer.
  const levelStoreRef = useRef<WritableAtom<number> | null>(null)
  levelStoreRef.current ??= atom(0)

  const levelStore = levelStoreRef.current
  // The call's live mic words + loudness, display only (the call strip's live line and waveform).
  const micFeedRef = useRef<LiveMicFeed | null>(null)
  micFeedRef.current ??= createLiveMicFeed()
  const micFeed = micFeedRef.current
  // Mirrors delegationRef for the reply-drive effect: a new delegation must
  // restart the feed loop, and a ref write alone does not re-render.
  const [activeDelegation, setActiveDelegation] = useState<null | string>(null)
  const sessionRef = useRef<null | VoiceLiveTransport>(null)
  const modeRef = useRef<LiveEngineMode>(mode)
  modeRef.current = mode
  // The scope's session owner (a Bot's own connection + profile) picks the
  // GPT-Live backend and voice; a ref keeps the long-lived start closures
  // reading the current value.
  const { connectionId: ownerConnectionId, profile: ownerProfile } = useComposerScope()
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  // Bumped by every start/end so an in-flight start() that lost the race
  // (StrictMode double-effect, quick toggle) closes its session instead of
  // leaving a second billed one running.
  const startEpochRef = useRef(0)
  const startingRef = useRef(false)
  // Set at delegation submit; a turn is only "settled" once it has been seen
  // running (busy) or produced a reply — the gateway ack lags the submit.
  const turnObservedRef = useRef(false)
  const idleSinceRef = useRef<null | number>(null)
  const submittedAtRef = useRef(0)
  const enabledRef = useRef(enabled)
  const busyRef = useRef(busy)
  const speakingRef = useRef(false)
  const userUtteranceRef = useRef('')
  const utteranceTimerRef = useRef<null | number>(null)
  // The utterance the user is on (the transport's number, else counted here); `askedCard` keeps
  // what each recent one went to.
  const utteranceIdRef = useRef(0)
  const stopTimerRef = useRef<null | number>(null)
  const delegationRef = useRef<null | string>(null)
  const lastAnswer = useRef<null | PendingVoiceResponse>(null)
  const activeRun = useRef(0)
  const waiting = useRef<{ id: string; order: number; request: null | string; run: () => void }[]>([])
  const drain = useCallback(() => {
    if (sessionRef.current && !busyRef.current && !delegationRef.current) {
      waiting.current.shift()?.run()
    }
  }, [])
  // The engine's request the running delegation was submitted for (`requestKey`).
  const runningRequestRef = useRef<null | string>(null)
  // The sentences of this delegation's reply already handed to the voice (lib/voice-live-reply.ts).
  const ledgerRef = useRef<null | SpokenLedger>(null)
  ledgerRef.current ??= new SpokenLedger()
  const ledger = ledgerRef.current
  // Steer cuts and the asides the voice kept to itself (live-voice-corrections.ts).
  const [corrections] = useState(() => new LiveVoiceCorrections())
  // How long idle must hold before the turn counts as over (longer right after a steer).
  const idleHoldMsRef = useRef(IDLE_SETTLE_MS)
  // The newest status note for this delegation, and the one the voice was last given.
  const progressNoteRef = useRef<null | string>(null)
  const sentNoteRef = useRef<null | string>(null)
  // The delegation whose turn the voice was told is finished, as soon as its answer was complete.
  const doneNotedRef = useRef<null | string>(null)
  // Who is speaking (lib/voice-live-floor.ts), and when the voice last gave unprompted progress.
  // A fresh floor per call: a call that ended mid-utterance must not leave the next one "talking"
  // (GPT-Live has no VAD event to clear it), or no result would ever be spoken.
  const [initialFloor] = useState(() => new VoiceFloor())
  const floorRef = useRef(initialFloor)
  // Arrival order, also used by the aside classifier to detect newer speech.
  const delegationGenRef = useRef(0)
  // This call has handed Hermes a task: a status question is about it.
  const taskInCallRef = useRef(false)
  // The last user words a delegation took (`delegationPrompt`'s `delegatedThrough`): a later request
  // must not repeat them. A new call's fragments are new objects, so it starts clean.
  const delegatedThroughRef = useRef<LiveTranscriptFragment | null>(null)
  // Where the boundary stood before the captions last took words as the voice's answer: a hand-off
  // that then arrives with no newer words is for those words (its restating ack read as an answer).
  const captionTakenFromRef = useRef<null | { from: LiveTranscriptFragment | null }>(null)
  const progressCadenceRef = useRef(new ProgressCadence())
  // Hermes' reply is playing: later sentences follow it without waiting for silence, until the
  // user speaks over it (then the voice answers them first, and the rest waits for quiet).
  const resultFlowingRef = useRef(false)
  // The card asked aloud and the user's spoken answer to it.
  const [askedCard] = useState(() => new LiveAskedCard(() => latest.current.voicePrompts))
  const wasEnabledRef = useRef(enabled)
  // The settled delegation's "finished" note, waiting for a quiet moment.
  const [finishedNote] = useState(
    () =>
      new LiveFinishedNote({
        delegating: () => delegationRef.current !== null,
        floorFree: now => floorRef.current.free(now),
        session: () => sessionRef.current
      })
  )

  // The voice's own words as chat captions; what it reads for Hermes the transport marks `relayed`.
  const [spokenLines] = useState(
    () =>
      new LiveVoiceCaptions({
        begin: () => latest.current.beginSpokenLine?.() ?? null,
        // Words shown as "You said" with the voice's answer were the voice's: like a hand-off, they
        // are taken. Words it asked back about stay for the request they open.
        filedHeard: endMs => {
          const window = sessionRef.current?.contextWindow() ?? []
          const from = delegatedThroughRef.current ? window.indexOf(delegatedThroughRef.current) : -1
          const filed = window.findLast(
            (fragment, index) => index > from && fragment.speaker === 'user' && fragment.endMs <= endMs
          )

          if (filed && answeredByVoice(window, filed)) {
            captionTakenFromRef.current = { from: delegatedThroughRef.current }
            delegatedThroughRef.current = filed
          }
        },
        isSpeaking: () => speakingRef.current,
        onInterim: text => micFeed.words.set(text)
      })
  )

  const latest = useRef({
    turnProgress,
    voicePrompts,
    beforeMicOpen,
    onAside,
    onFatalError,
    onAuthFallback,
    onReconnect,
    onInterrupt,
    onStartFailed,
    onSteer,
    onStopWord,
    onSubmit,
    beginSpokenLine,
    pendingResponse,
    consumePendingResponse,
    seedHistory
  })

  latest.current = {
    turnProgress,
    voicePrompts,
    beforeMicOpen,
    onAside,
    onFatalError,
    onAuthFallback,
    onReconnect,
    onInterrupt,
    onStartFailed,
    onSteer,
    onStopWord,
    onSubmit,
    beginSpokenLine,
    pendingResponse,
    consumePendingResponse,
    seedHistory
  }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    enabledRef.current = enabled
  }, [enabled])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    busyRef.current = busy
  }, [busy])

  const setDelegation = useCallback(
    (id: null | string) => {
      delegationRef.current = id
      corrections.requestChanged()
      setActiveDelegation(id)
    },
    [corrections]
  )

  /** The sentences of a FINISHED answer the voice never got to say (it waited for quiet). A running
   *  turn's partial answer is not a result and does not count. */
  const unheardFinishedAnswer = useCallback((): string[] => {
    const response = corrections.speakable(latest.current.pendingResponse())

    if (!response || response.pending || busyRef.current) {
      return []
    }

    return ledger.unsaid(replySentences(response.text, { final: true, sealed: true }))
  }, [corrections, ledger])

  /** The request was replaced (a redirect, a cancel, a newer request): nothing of its reply is
   *  said from here, including what the transport still holds for the voice to read. */
  const forgetUnsaid = useCallback(() => {
    ledger.clear()
    sessionRef.current?.dropQueuedSpeech?.()
  }, [ledger])

  const refreshStatus = useCallback(() => {
    if (!sessionRef.current) {
      setStatus('idle')

      return
    }

    if (speakingRef.current) {
      setStatus('speaking')
    } else if (delegationRef.current) {
      setStatus('thinking')
    } else {
      setStatus('listening')
    }
  }, [])

  const end = useCallback(async () => {
    startEpochRef.current += 1
    startingRef.current = false

    if (utteranceTimerRef.current) {
      window.clearTimeout(utteranceTimerRef.current)
      utteranceTimerRef.current = null
    }

    userUtteranceRef.current = ''
    spokenLines.flush()
    finishedNote.cancel()
    const session = sessionRef.current
    sessionRef.current = null
    waiting.current = []
    setDelegation(null)
    ledger.clear()
    speakingRef.current = false
    session?.close()
    micFeed.reset()
    setMuted(false)
    levelStore.set(0)
    setStatus('idle')
  }, [finishedNote, ledger, levelStore, micFeed, setDelegation, spokenLines])

  // A draft may acquire its first real chat id. Never transfer its queue to another chat.
  const callChat = useRef(chatId)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- call ownership, not an atom mirror
  useEffect(() => {
    if (sessionRef.current && callChat.current && callChat.current !== chatId) {
      void end()
    }
    callChat.current = chatId
  }, [chatId, end])

  const start = useCallback(async () => {
    if (sessionRef.current || startingRef.current) {
      return
    }

    startingRef.current = true
    const epoch = ++startEpochRef.current

    try {
      await latest.current.beforeMicOpen?.()
    } catch {
      // A wake-pause failure must not block an explicit start.
    }

    if (!enabledRef.current || startEpochRef.current !== epoch) {
      startingRef.current = false

      return
    }

    const floor = new VoiceFloor()
    floorRef.current = floor
    waiting.current = []
    lastAnswer.current = null
    const received = new Set<string>()
    delegatedThroughRef.current = null
    captionTakenFromRef.current = null
    doneNotedRef.current = null
    taskInCallRef.current = false

    const cancelled = new Set<string>()

    const asideView = {
      contextWindow: () => session.contextWindow(),
      generation: () => delegationGenRef.current,
      live: () => sessionRef.current === session,
      quietFor: (now: number) => floor.quietFor(now),
      speaking: () => speakingRef.current,
      taskOpen: () => delegationRef.current !== null
    }

    /** Words the voice did not hand off (GPT-Live keeps a correction to the task in its own
     *  transcript): never ones that answered the card, and they concern the task only while it is
     *  open, or when they broke into its result. */
    const asideForTask = async (utterance: number, request: string) => {
      const answeredCard = askedCard.claim(utterance, request)

      return !(answeredCard && (await answeredCard)) && corrections.concernsTask(request, asideView)
    }

    /** A status question about this call's task ("how far along are you?") is the voice's to answer
     *  from the task's state, never a Hermes turn: one would interrupt the task, or answer it a second
     *  time once it is done. An answer that finished while the user asked is still said, once, when
     *  they stop (the reply drive). */
    const asksStatus = (prompt: string, action: VoiceLiveDelegationOptions['action']) =>
      action !== 'cancel' && taskInCallRef.current && isVoiceStatusQuestion(prompt)

    /** Not a Hermes turn: a status question (above), or a hand-off with nothing the user said and
     *  no request the engine named. That one is the voice's own words: GPT-Live at call start voiced
     *  an invented "user" question and delegated it, and the transcript filed as the request had
     *  Hermes answer it. A hand-off carries only words the user's input transcription produced. */
    const notForHermes = (prompt: string, action: VoiceLiveDelegationOptions['action']) =>
      (action !== 'cancel' && !prompt) || asksStatus(prompt, action)

    /** A status question said in the same breath as a change ("…swap Paris for Rome. How's it
     *  going?": one utterance, the pause between them is under the settle) is still the voice's to
     *  answer: only the change reaches Hermes. A bare status question stays whole for asksStatus. */
    const withoutTaskStatus = (prompt: string, action: VoiceLiveDelegationOptions['action']) =>
      (action !== 'cancel' && taskInCallRef.current && withoutStatusQuestions(prompt)) || prompt

    /** The user words a delegation takes: those after the boundary or, when none are newer, the
     *  ones the captions last took as the voice's (a hand-off still came for them). */
    const heardForDelegation = (context: LiveTranscriptFragment[]) => {
      const taken = captionTakenFromRef.current
      captionTakenFromRef.current = null
      const owned = delegatedThroughRef.current
      const heard = delegationPrompt(context, owned)

      return !heard.said && taken
        ? { heard: delegationPrompt(context, taken.from), owned: taken.from }
        : { heard, owned }
    }

    /** A callback from this call, dropped once the call is no longer the current one (hung up, or
     *  replaced by a newer call) before it touches shared state or schedules work. */
    const whileCurrent =
      <A extends unknown[]>(callback: (...args: A) => void) =>
      (...args: A) => {
        if (sessionRef.current === session) {
          callback(...args)
        }
      }

    const handlers: VoiceLiveHandlers = {
      onAuthFallback: whileCurrent(fallback => latest.current.onAuthFallback?.(fallback, modeRef.current)),
      // The voice model answers a bare "stop" itself (it just goes quiet) and
      // never delegates it, so the spoken stop phrase is judged on the user
      // transcript once the utterance settles.
      onTranscript: whileCurrent(fragment => {
        if (fragment.speaker !== 'user') {
          spokenLines.voiceSaid(fragment)

          return
        }

        spokenLines.userSaid(fragment)
        floor.userHeard(Date.now())
        resultFlowingRef.current = false
        finishedNote.send()

        // A new utterance (the transport numbers them; a delegation closes one) starts its own settle.
        const utterance =
          fragment.utterance ?? (userUtteranceRef.current ? utteranceIdRef.current : utteranceIdRef.current + 1)

        if (utterance !== utteranceIdRef.current) {
          userUtteranceRef.current = ''
        }

        utteranceIdRef.current = utterance
        corrections.userHeard(Boolean(userUtteranceRef.current), Date.now())
        userUtteranceRef.current += fragment.text

        // More words after a bare stop phrase: it was an interruption.
        if (stopTimerRef.current) {
          window.clearTimeout(stopTimerRef.current)
          stopTimerRef.current = null
        }

        if (utteranceTimerRef.current) {
          window.clearTimeout(utteranceTimerRef.current)
        }

        utteranceTimerRef.current = window.setTimeout(() => {
          utteranceTimerRef.current = null
          const utterance = userUtteranceRef.current
          userUtteranceRef.current = ''
          void askedCard.claim(utteranceIdRef.current, utterance)

          if (sessionRef.current === session && isVoiceStopCommand(utterance)) {
            stopTimerRef.current = window.setTimeout(() => {
              stopTimerRef.current = null

              if (sessionRef.current === session) {
                void end()
                latest.current.onStopWord?.()
              }
            }, STOP_FOLLOW_UP_MS)
          }
        }, UTTERANCE_SETTLE_MS)
      }),
      onTranscriptCut: whileCurrent((item, heard) => spokenLines.voiceCut(item, heard)),
      onUserHearing: text => {
        if (sessionRef.current === session) {
          spokenLines.userHearing(text)
        }
      },
      onMicStream: stream => {
        if (sessionRef.current === session) {
          micFeed.attach(stream)
        }
      },
      onClosed: (reason, usageSeconds) => {
        if (sessionRef.current !== session) {
          return
        }

        sessionRef.current = null
        waiting.current = []
        spokenLines.flush()
        micFeed.reset()
        setDelegation(null)
        setStatus('idle')

        if (reason !== 'close_requested') {
          const reconnect = latest.current.onReconnect

          notify({
            ...(reconnect && RECONNECTABLE_LIVE_ENDS.has(reason)
              ? { action: { label: voiceCopy.liveCallAgain, onClick: reconnect } }
              : {}),
            kind: 'warning',
            message: liveEndedMessage(reason, usageSeconds, voiceCopy),
            title: voiceCopy.liveEnded
          })
          latest.current.onFatalError?.()
        }
      },
      onDelegation: async (delegationId, context, options) => {
        if (sessionRef.current !== session) {
          return
        }

        if (!options?.action || options.action === 'ask') {
          if (received.has(delegationId)) {
            return
          }
          received.add(delegationId)
        }

        const utterance = options?.utterance ?? utteranceIdRef.current
        const { heard, owned } = heardForDelegation(context)

        // The chat shows what the user said, never the voice's rewrite of it (that reaches the model).
        const { prompt: said, restatement } = delegationTurn(
          heard,
          options?.request,
          session.userWordsSettled?.() === true
        )
        const heardPrompt = withoutTaskStatus(said, options?.action)

        const ignored =
          options?.action === 'aside'
            ? // Judged whole: "Use Rome. How's it going?" is a change even though "Use Rome." alone is
              // too short to read as one; Hermes still gets only the change (heardPrompt).
              !(await asideForTask(utterance, options.request ?? ''))
            : notForHermes(heardPrompt, options?.action)

        if (sessionRef.current !== session) {
          return
        }
        if (ignored) {
          // The voice answers a status question itself: those words are handled, never the next
          // request's. An aside that is not about the task may be half of a new request, so it stays.
          if (options?.action !== 'aside') {
            delegatedThroughRef.current = heard.through
          }

          return
        }

        if (options?.action === 'cancel') {
          delegatedThroughRef.current = delegationPrompt(context, delegatedThroughRef.current).through
          cancelled.add(delegationId)
          waiting.current = waiting.current.filter(item => item.id !== delegationId)
          if (delegationRef.current !== delegationId) {
            return
          }
        }
        const generation = ++delegationGenRef.current

        if (options?.action === 'cancel') {
          void latest.current.onInterrupt?.()
          setDelegation(null)
          forgetUnsaid()
          progressNoteRef.current = null
          sentNoteRef.current = null
          resultFlowingRef.current = false
          refreshStatus()

          return
        }

        // What the user just said became a Hermes request: its prompt row shows it.
        spokenLines.delegated()

        // "The second one." / "Yes, go ahead." answers the card the turn is blocked on, not a new task.
        const answering = askedCard.claim(utterance, heard.prompt || heardPrompt)

        const answered = answering && (await answering)
        if (sessionRef.current !== session) {
          return
        }
        if (answered) {
          delegatedThroughRef.current = heard.through

          return
        }

        // No engine should delegate a bare "stop", so a delegation whose request
        // is one is "Stop. Actually, …" whose rest has not transcribed yet:
        // settle, then read the transcript again. Only a still-bare stop phrase
        // ends the conversation.
        const stopOnly = Boolean(heardPrompt) && isVoiceStopCommand(heardPrompt)

        let reread: null | ReturnType<typeof delegationPrompt> = null

        if (stopOnly) {
          await new Promise(resolve => window.setTimeout(resolve, UTTERANCE_SETTLE_MS))

          if (sessionRef.current !== session) {
            return
          }

          reread = delegationPrompt(session.contextWindow(), owned)
        }

        const voiceContext = `${reread?.context ?? heard.context}${restatement}`
        const prompt = reread ? reread.prompt : heardPrompt
        delegatedThroughRef.current = (reread ?? heard).through

        if (stopOnly && (!prompt || isVoiceStopCommand(prompt))) {
          void end()
          latest.current.onStopWord?.()

          return
        }

        const request = requestKey(options?.request)

        const run = () => {
          if (sessionRef.current !== session) {
            return
          }

          const unheard = unheardFinishedAnswer()
          const turnContext = unheard.length ? `${voiceContext}\n${unheardAnswerContext(unheard)}` : voiceContext
          const superseded = latest.current.pendingResponse()

          activeRun.current = generation
          doneNotedRef.current = null
          setDelegation(delegationId)
          corrections.requestSuperseded(lastAnswer.current ?? superseded)
          lastAnswer.current = null
          runningRequestRef.current = request
          taskInCallRef.current = true
          ledger.clear()
          progressNoteRef.current = null
          sentNoteRef.current = null
          turnObservedRef.current = false
          idleHoldMsRef.current = IDLE_SETTLE_MS
          idleSinceRef.current = null
          submittedAtRef.current = Date.now()
          floor.touch(submittedAtRef.current)
          progressCadenceRef.current.reset()
          resultFlowingRef.current = false
          latest.current.consumePendingResponse()
          refreshStatus()
          const failed = (error: unknown) => {
            if (sessionRef.current !== session || delegationRef.current !== delegationId || activeRun.current !== generation) {
              return
            }
            notifyError(error, voiceCopy.liveDelegationFailed)
            session.speak(delegationId, 'Sorry, I could not reach Hermes for that request.')
            setDelegation(null)
            refreshStatus()
            drain()
          }
          try {
            void Promise.resolve(latest.current.onSubmit(prompt, turnContext)).catch(failed)
          } catch (error) {
            failed(error)
          }
        }

        // A native delegation id identifies a request, not a parent turn. Only an
        // explicit control for the running id may join it. Never infer from busy.
        const action = options?.action
        if (action === 'ask' && request !== null) {
          const duplicate = delegationRef.current && request === runningRequestRef.current
          if (duplicate || waiting.current.some(item => item.request === request)) {
            return
          }
        }

        const join = action === 'steer' ? latest.current.onSteer : action === 'aside' ? latest.current.onAside : undefined
        if (join && busyRef.current && delegationRef.current === delegationId) {
          idleHoldMsRef.current = STEER_SETTLE_MS
          const target = activeRun.current
          if (action === 'steer') {
            forgetUnsaid()
          }
          let accepted = false
          try {
            accepted = await join(prompt)
          } catch {
            // A refused redirect becomes a follow-up, never a Stop + resubmit.
          }
          if (accepted) {
            if (action === 'aside' && sessionRef.current === session && activeRun.current === target && delegationRef.current === delegationId) {
              corrections.asideJoined(latest.current.turnProgress?.()?.stepsDone)
            }
            return
          }
        }

        if (sessionRef.current !== session || cancelled.has(delegationId)) {
          return
        }
        // An async refusal can arrive behind a newer request. Keep arrival order.
        waiting.current.push({ id: delegationId, order: generation, request, run })
        waiting.current.sort((left, right) => left.order - right.order)
        drain()
      },
      onError: whileCurrent((message, fatal) => {
        notify({ kind: fatal ? 'error' : 'warning', message, title: voiceCopy.liveError })
      }),
      onUserSpeaking: whileCurrent(speaking => {
        floor.userSpeakingChange(speaking, Date.now())

        if (speaking) {
          resultFlowingRef.current = false
          finishedNote.send()
        }
      }),
      onSpeakingChange: whileCurrent(speaking => {
        floor.mouthSpeakingChange(speaking, Date.now())
        speakingRef.current = speaking

        corrections.voiceSpeaking(speaking, Date.now())
        levelStore.set(speaking ? 0.6 : 0)
        refreshStatus()
      })
    }

    const sessionMode = modeRef.current
    const session = LIVE_ENGINES[sessionMode].create(handlers, ownerRef.current)

    sessionRef.current = session
    startingRef.current = false
    setMuted(false)
    setStatus('thinking')

    try {
      await session.start(latest.current.seedHistory())

      if (sessionRef.current !== session || startEpochRef.current !== epoch) {
        session.close()

        return
      }

      refreshStatus()
    } catch (error) {
      if (sessionRef.current === session) {
        sessionRef.current = null
        micFeed.reset()
      }

      session.close()

      if (startEpochRef.current !== epoch) {
        return
      }

      if (!(error instanceof DOMException) && latest.current.onStartFailed?.(error, sessionMode)) {
        setStatus('idle')

        return
      }

      // Only a mic DOMException gets the recorder's copy: this catch also
      // takes non-mic start failures ('GPT-Live session already started',
      // 'Missing local SDP offer', API errors) — those keep their own message.
      notifyError(error instanceof DOMException ? micError(error, voiceCopy) : error, voiceCopy.couldNotStartSession)
      setStatus('idle')
      latest.current.onFatalError?.()
    }
  }, [
    askedCard,
    corrections,
    drain,
    end,
    finishedNote,
    forgetUnsaid,
    ledger,
    levelStore,
    micFeed,
    refreshStatus,
    setDelegation,
    spokenLines,
    unheardFinishedAnswer,
    voiceCopy
  ])

  // Drive the reply back into the voice: stream commentary as Hermes writes
  // it (sentence-chunked), quiet tool progress as thinking appends, and clear
  // the delegation when the turn settles.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- turn-coordination refs (delegation id / spoken cursor), not atom mirrors
  useEffect(() => {
    const session = sessionRef.current
    const delegationId = delegationRef.current

    if (!session || !delegationId) {
      return undefined
    }

    const trackBusy = () => {
      if (busyRef.current) {
        turnObservedRef.current = true

        idleSinceRef.current = null
      } else {
        idleSinceRef.current ??= Date.now()
      }
    }

    const sendProgressNote = () => {
      const progress = latest.current.turnProgress?.() ?? null
      const latestNote = progress && voiceProgressNote(progress)

      if (latestNote) {
        progressNoteRef.current = latestNote
      }

      const note = progressNoteRef.current

      // Changes only: the voice reads the newest note when asked, one per tool step is plenty.
      if (note && note !== sentNoteRef.current && Date.now() - submittedAtRef.current >= PROGRESS_NOTE_HOLD_MS) {
        sentNoteRef.current = note
        session.think(delegationId, note)
      }
    }

    /** Before any reply: ask a blocking card aloud once, or say a progress line on a long silence. */
    const speakWhileWaiting = (now: number, hasReply: boolean) => {
      const prompts = latest.current.voicePrompts
      const prompt = prompts?.pending() ?? null

      if (prompt && askedCard.isNew(prompt) && floorRef.current.free(now)) {
        askedCard.markAsked(prompt)
        session.speak(delegationId, prompts?.speech(prompt) ?? prompt.question)
      }

      const note = progressNoteRef.current

      if (!hasReply && !prompt && ledger.empty && progressCadenceRef.current.due(now, floorRef.current.quietFor(now), note)) {
        progressCadenceRef.current.said(now, note)
        session.progress(delegationId, note)
      }
    }

    /** Hand the reply's unsaid sentences over when the floor allows; true once the turn is settled. */
    const driveReply = (response: PendingVoiceResponse, now: number, idleSettled: boolean): boolean => {
      turnObservedRef.current = true

      const final = !response.pending && !busyRef.current

      // The voice may be asked how it is going before it says the answer: from now on it is done.
      if (final && doneNotedRef.current !== delegationId) {
        doneNotedRef.current = delegationId
        session.think(delegationId, voiceFinishedNote(response.text, false))
      }

      // A long answer: its start is spoken, the rest stays in the chat (closed by wrapUp below).
      const capped = capSpokenReply(response.text, { streaming: !final })
      const unsaid = ledger.unsaid(
        replySentences(capped.text, { final: final || capped.cut, sealed: idleSettled || capped.cut })
      )
      // A queued request waits until the previous reply has been handed off.
      const mayRelease = resultFlowingRef.current ? !floorRef.current.userTalking(now) : floorRef.current.free(now)

      if (unsaid.length > 0 && mayRelease) {
        session.speak(delegationId, unsaid.join(' '))
        ledger.mark(unsaid)
        resultFlowingRef.current = true
        corrections.resultHandedOff()
      }

      // Settled only once the turn has stayed over AND every sentence has been handed over.
      if (!final || !idleSettled || (unsaid.length > 0 && !mayRelease) || (capped.cut && !mayRelease)) {
        return false
      }

      if (capped.ask) {
        // The reply asks the user something: said word for word and last, never left to a summary.
        const pointer = wrapUpLine(capped.options.length > 0 ? 0 : capped.remainingItems)
        session.speak(delegationId, cutReplyClosing(capped, pointer))
      } else if (capped.cut) {
        session.wrapUp(delegationId, sanitizeTextForSpeech(response.text), capped.remainingItems)
      }

      lastAnswer.current = response
      latest.current.consumePendingResponse()

      return true
    }

    const tick = () => {
      if (sessionRef.current !== session || delegationRef.current !== delegationId) {
        return
      }

      trackBusy()

      const now = Date.now()

      // Idle must hold for a moment before the turn counts as over: the first submit in a new chat
      // re-homes the draft onto its real session, and a steer seals the partial answer and restarts
      // the turn, and busy reads false for a beat in both while Hermes is still working.
      const idleSettled = idleSinceRef.current !== null && now - idleSinceRef.current >= idleHoldMsRef.current

      const response = corrections.speakable(latest.current.pendingResponse(), {
        settled: idleSettled,
        steps: latest.current.turnProgress?.()?.stepsDone
      })

      // A complete answer has its finished note (driveReply): a running note sent now would replace it.
      if (!response || response.pending || busyRef.current) {
        sendProgressNote()
      }

      speakWhileWaiting(now, Boolean(response))

      if (response) {
        if (driveReply(response, now, idleSettled)) {
          setDelegation(null)
          finishedNote.schedule(session, delegationId, response.text)
          refreshStatus()
        }

        return
      }

      // The submit ack lags: give the turn time to be seen running before
      // reading "idle and no reply" as a finished turn.
      if (idleSettled && (turnObservedRef.current || now - submittedAtRef.current > SUBMIT_SETTLE_GRACE_MS)) {
        // Turn settled without a speakable reply (tool-only, error, interrupted).
        setDelegation(null)

        if (ledger.empty) {
          finishedNote.schedule(session, delegationId, null)
        }

        refreshStatus()
      }
    }

    const timer = window.setInterval(tick, 200)
    tick()

    return () => window.clearInterval(timer)
  }, [
    activeDelegation,
    askedCard,
    busy,
    corrections,
    finishedNote,
    ledger,
    refreshStatus,
    setDelegation,
    status
  ])

  const toggleMute = useCallback(() => {
    setMuted(value => {
      const next = !value
      sessionRef.current?.setMuted(next)

      return next
    })
  }, [])

  /** No explicit turn boundary in full duplex; a nudge tells the voice to answer now. */
  const stopTurn = useCallback(() => {
    sessionRef.current?.instruct('The user has finished speaking. Respond now to what they said.')
  }, [])

  useEffect(drain, [activeDelegation, busy, drain])

  // Auto's fallback swaps the engine while the conversation stays on: a new mode with no session
  // up starts that engine. Declared before the enable effect, so the first start is that effect's.
  const effectModeRef = useRef(mode)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- last-seen engine, not an atom mirror
  useEffect(() => {
    if (mode === effectModeRef.current) {
      return
    }

    effectModeRef.current = mode

    if (enabled && wasEnabledRef.current && !sessionRef.current && !startingRef.current) {
      void start()
    }
  }, [enabled, mode, start])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (enabled && !wasEnabledRef.current) {
      void start()
    }

    if (!enabled && wasEnabledRef.current) {
      void end()
    }

    wasEnabledRef.current = enabled
  }, [enabled, end, start])

  useEffect(() => () => void end(), [end])
  useEffect(
    () => () => {
      spokenLines.dispose()
      micFeed.reset()
    },
    [micFeed, spokenLines]
  )

  return {
    end,
    levelStore,
    micLevelStore: micFeed.level,
    muted,
    start,
    status,
    stopTurn,
    toggleMute,
    wordsStore: micFeed.words
  }
}

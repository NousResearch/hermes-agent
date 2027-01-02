import { atom, type WritableAtom } from 'nanostores'
import { useCallback, useEffect, useRef, useState } from 'react'

import type { OwnerScope } from '@/api/client'
import { useI18n } from '@/i18n'
import { sanitizeTextForSpeech } from '@/lib/speech-text'
import { cancelsTaskElsewhere } from '@/lib/voice-fixed-phrases'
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
import { replyHandOff, replySentences, SpokenLedger, unheardAnswerContext } from '@/lib/voice-live-reply'
import { voiceFinishedNote, voiceProgressNote, type VoiceTurnProgress } from '@/lib/voice-progress'
import { capSpokenReply, cutReplyClosing } from '@/lib/voice-reply-length'
import { isVoiceStatusQuestion, isVoiceStopCommand, withoutStatusQuestions } from '@/lib/voice-stop-word'
import type { BusyInputMode } from '@/store/busy-input-mode'
import { notify, notifyError } from '@/store/notifications'
import type { VoicePrompts } from '@/store/voice-prompts'
import type { VoiceSpokenLineSink } from '@/store/voice-spoken-lines'

import { useComposerScope } from '../scope'

import { createLiveMicFeed, type LiveMicFeed } from './live-mic-feed'
import {
  type AdmissionRoute,
  admissionTurn,
  type LiveAdmission,
  type LiveUndelivered,
  neededFrom,
  pruneTurnStarts,
  type TurnStart,
  type TurnWindow
} from './live-voice-admissions'
import { LiveAskedCard } from './live-voice-asked-card'
import { LiveVoiceCaptions } from './live-voice-captions'
import { LiveVoiceCorrections, type PendingVoiceResponse } from './live-voice-corrections'
import { LiveFinishedNote } from './live-voice-finished-note'
import { LiveHandOffs } from './live-voice-handoffs'
import {
  answeredByVoice,
  delegationPrompt,
  delegationTurn,
  missingTranscriptTail,
  requestKey
} from './live-voice-prompt'
import { micError } from './use-mic-recorder'
import type { ConversationStatus } from './voice-conversation-status'
import { useQuietHangUp } from './wake-call-quiet'

/** Said when a request did not get through. Its words stay in the chat with a Send button. */
const UNDELIVERED_LINES: Record<LiveUndelivered['undelivered'], string> = {
  offline:
    'I have lost the connection to Hermes, so I did not pass that on. Your words are in the chat. Press Send there once the connection is back.',
  refused: 'I could not pass that on to Hermes. Your words are in the chat with a Send button.',
  unconfirmed:
    'I lost the connection to Hermes while passing that on, so Hermes may already have it. Check the chat before you send it again.'
}

/** How long an accepted delegation may sit before the gateway shows the turn running. */
const SUBMIT_SETTLE_GRACE_MS = 15_000
// How often a waiting request's admission receipt may be read while nothing runs.
const RECEIPT_CHECK_MS = 2_000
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

type DelegationHeard = ReturnType<typeof delegationPrompt>

interface VoiceLiveConversationOptions {
  busy: boolean
  enabled: boolean
  /** Which live engine to mount (latched at conversation start). */
  mode?: LiveEngineMode
  /** The chat's `display.busy_input_mode`: `steer`/`queue` keep a running turn alive for a new request. */
  busyInputMode?: BusyInputMode | null
  /** Redirect the Hermes turn already running (`session.redirect`, or `session.steer` for mode
   *  `steer`); false when refused. */
  onSteer?: (text: string, mode?: 'interrupt' | 'steer') => Promise<boolean> | boolean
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
  /** The agent the call was pinned to when it started: every session of the call (the first and
   *  each engine restart) opens for it, never for the composer's owner of the moment. */
  callOwner?: () => null | OwnerScope
  /** Whether the chat's machine has no connection now: a running turn can be neither stopped nor redirected. */
  chatOffline?: () => boolean
  /** Interrupt the in-flight Hermes turn (Stop-button seam). Fired when a new
   *  delegation supersedes one still running. */
  onInterrupt?: () => Promise<void> | void
  onStopWord?: () => void
  /** End the call once nobody has spoken for this long (wake-call-quiet.ts); null: never. */
  quietLimitMs?: null | number
  /** The quiet limit was reached: the call is over. */
  onQuietEnd?: () => void
  /** Submit a Hermes turn: `text` is the user's last words (the bubble and the
   *  persisted row), `voiceContext` the recent spoken exchange for the model. */
  onSubmit: (
    text: string,
    voiceContext: string
  ) => LiveAdmission | LiveUndelivered | Promise<LiveAdmission | LiveUndelivered | void> | void
  /** The voice starts a line in its own words: where to show it once it is over (bound now, to
   *  the chat on screen), or null. Shown in the chat only (store/voice-spoken-lines.ts), never
   *  submitted or given to any model. */
  beginSpokenLine?: () => null | VoiceSpokenLineSink
  /** The unspoken reply; `turn`: only that admission's turn. */
  pendingResponse: (turn?: TurnWindow) => PendingVoiceResponse | null
  consumePendingResponse: (turn?: TurnWindow) => void
  /** The session's turn starts since the call began, by owner admission (live-voice-admissions.ts).
   *  With it a request made while a turn runs (busy_input_mode steer/queue) waits for its own
   *  admission to start, and each delegation's reply is its own turn. Absent: it takes over at once.
   *  The hook prunes the starts no running or waiting request needs any more. */
  turnStarts?: () => TurnStart[]
  /** The owner's receipt status of an admission (`prompt.receipt`): a queued one that ended unstarted. */
  admissionStatus?: (admissionId: string, route?: AdmissionRoute) => Promise<null | string>
  /** Retire a waiting admission on the owner (`prompt.cancel`): a spoken cancel drops what waits too. */
  cancelAdmission?: (admissionId: string, route?: AdmissionRoute) => Promise<unknown> | void
  /** Text turns to seed the live model with when the session opens. */
  seedHistory: () => LiveHistoryMessage[]
  /** How far the running turn has got (quiet progress for the voice). */
  turnProgress?: () => null | VoiceTurnProgress
  /** A clarify question or approval the turn is blocked on: asked aloud, answered by voice. */
  voicePrompts?: VoicePrompts
  beforeMicOpen?: () => Promise<void> | void
}

/** Call `fn` for `admission` on the route its request carries (none known: as the caller has it). */
const onRoute = <R>(fn: (admissionId: string, route?: AdmissionRoute) => R, admission: string, route?: AdmissionRoute) =>
  route ? fn(admission, route) : fn(admission)

/** A request waiting for its own admission's turn (busy_input_mode steer/queue). */
interface QueuedDelegation {
  /** The owner admission its submit got (absent until the ack). */
  admission?: string
  /** A spoken cancel dropped it before its ack came back. */
  cancelled?: boolean
  /** The newest turn start when it was sent: its own start can only come after it (pruning keeps those). */
  after?: null | TurnStart
  /** `prompt.cancel` bound to the chat it was submitted in (the call may be on another by then). */
  cancel?: (admissionId: string, route?: AdmissionRoute) => Promise<unknown> | void
  /** Where its admission lives (the session its submit went to and that session's owner route, as
   *  acked): every receipt read, cancel and Retry of it goes this way. */
  route?: AdmissionRoute
  id: string
  request: null | string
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


/** cancel_hermes with a question card open waits this long for the words it is for. */
const CANCEL_WORDS_WAIT_MS = 2_000

/** A stop phrase with nothing after it (or nothing at all). */
const isBareStop = (prompt: string) => !prompt || isVoiceStopCommand(prompt)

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
  busyInputMode = null,
  enabled,
  mode = 'gpt-live',
  onAuthFallback,
  onFatalError,
  onAside,
  onReconnect,
  callOwner,
  chatOffline,
  onInterrupt,
  onStartFailed,
  onSteer,
  onStopWord,
  quietLimitMs = null,
  onQuietEnd,
  onSubmit,
  beginSpokenLine,
  pendingResponse,
  consumePendingResponse,
  seedHistory,
  turnStarts,
  admissionStatus,
  cancelAdmission,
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
  // The engine's request the running delegation was submitted for (`requestKey`).
  const runningRequestRef = useRef<null | string>(null)
  // Requests made while a turn ran (busy_input_mode steer/queue), oldest first, each bound to the
  // owner admission its submit got (undefined until the ack): it takes the call over once that
  // admission's turn starts, and leaves when it was refused or ended unstarted.
  const queuedRef = useRef<QueuedDelegation[]>([])
  // The running delegation's admission (undefined: not acked yet; null: untracked).
  const activeAdmissionRef = useRef<null | string | undefined>(null)
  // The running delegation as a request of its own: its chat's `prompt.cancel`, and whether a spoken
  // cancel came before its ack (then it is retired when the ack names it).
  const activeEntryRef = useRef<null | QueuedDelegation>(null)

  /** Whether a late async result still belongs to what is current: the call it started in and,
   *  given a request, that request running or still waiting. A new call can reuse a delegation id
   *  (`recovered_1`), so ids never prove it: every continuation checks this before touching state. */
  const stillOwns = useCallback(
    (session: null | VoiceLiveTransport, entry?: null | QueuedDelegation, epoch?: number) =>
      sessionRef.current === session &&
      (epoch === undefined || cancelEpochRef.current === epoch) &&
      (entry === undefined ||
        (entry !== null && (activeEntryRef.current === entry || queuedRef.current.includes(entry)))),
    []
  )
  const receiptCheckedAtRef = useRef(0)
  const activeCheckedAtRef = useRef(0)
  // The sentences of this delegation's reply already handed to the voice (lib/voice-live-reply.ts).
  const ledgerRef = useRef<null | SpokenLedger>(null)
  ledgerRef.current ??= new SpokenLedger()
  const ledger = ledgerRef.current
  // Steer cuts and the asides the voice kept to itself (live-voice-corrections.ts).
  const [corrections] = useState(() => new LiveVoiceCorrections())
  // Submitted while the superseded turn still ran: its busy is not this request's.
  const awaitingFreshTurnRef = useRef(false)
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
  // Bumped by every delegation: a steer refused after a newer request or a cancel must not resubmit.
  const delegationGenRef = useRef(0)
  // Bumped only by what stops the user's requests: a spoken cancel, a hang-up, a Stop. A deferred
  // continuation snapshots it when it starts and acts only if it is unchanged (delegationGenRef
  // means a newer request superseded one, a different thing).
  const cancelEpochRef = useRef(0)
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
  const [handOffs] = useState(() => new LiveHandOffs()) // this request's hand-offs (live-voice-handoffs.ts)
  // The card asked aloud and the user's spoken answer to it: one tracker per call (start), so a
  // previous call's utterance numbers and pending answers never decide a newer call's words.
  const askedCardRef = useRef<LiveAskedCard | null>(null)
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

  const options = {
    turnProgress,
    voicePrompts,
    beforeMicOpen,
    busyInputMode,
    onAside,
    onFatalError,
    onAuthFallback,
    onReconnect,
    callOwner,
    chatOffline,
    onInterrupt,
    onStartFailed,
    onSteer,
    onStopWord,
    onSubmit,
    beginSpokenLine,
    pendingResponse,
    consumePendingResponse,
    seedHistory,
    turnStarts,
    admissionStatus,
    cancelAdmission
  }
  const latest = useRef(options)
  latest.current = options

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
      if (id === null) {
        activeEntryRef.current = null
      }

      delegationRef.current = id
      corrections.requestChanged()
      setActiveDelegation(id)
    },
    [corrections]
  )

  /** The sentences of a FINISHED answer the voice never got to say (it waited for quiet). A running
   *  turn's partial answer is not a result and does not count. */
  const unheardFinishedAnswer = useCallback((): string[] => {
    // Only the voice request still holding the call, from its own admission's turn: a typed turn's
    // reply is never the next request's context. A legacy gateway (no admissions) reads as before.
    const starts = latest.current.turnStarts?.()
    // A running request whose ack named no admission is a legacy gateway's.
    const legacy = !starts || (delegationRef.current !== null && activeAdmissionRef.current === null)
    const own = legacy ? null : admissionTurn(starts ?? [], activeAdmissionRef.current)

    // Only while a request holds the call (a typed turn's reply is no voice request's), from its turn.
    if (!delegationRef.current || (own && !own.started)) {
      return []
    }

    const pending = latest.current.pendingResponse(own?.window)
    const response = corrections.speakable(pending)

    if (!response || response.pending || pending?.stopped || (busyRef.current && !own?.over)) {
      return []
    }

    return handOffs.notHeard(replySentences(response.text, { final: true, sealed: true }))
  }, [corrections, handOffs])

  /** The request was replaced (a redirect, a cancel, a newer request): nothing of its reply is
   *  said from here, including what the transport still holds for the voice to read. */
  const forgetUnsaid = useCallback(() => {
    ledger.clear()
    handOffs.clear()
    sessionRef.current?.dropQueuedSpeech?.()
  }, [handOffs, ledger])

  const refreshStatus = useCallback(() => {
    if (!sessionRef.current) {
      setStatus('idle')

      return
    }

    if (speakingRef.current) {
      setStatus('speaking')
    } else if (delegationRef.current || queuedRef.current.length > 0) {
      setStatus('thinking')
    } else {
      setStatus('listening')
    }
  }, [])

  /** A waiting request whose admission's turn has started takes the call over once no delegation
   *  holds it. The answer before it may still be playing: only the sentence ledger starts over. */
  /** Keep the turn starts bounded: drop the ones no running or waiting request still needs. */
  const pruneStarts = useCallback(() => {
    const starts = latest.current.turnStarts?.()

    if (!starts) {
      return
    }

    const outstanding = [activeEntryRef.current, ...queuedRef.current].filter(entry => entry !== null)
    pruneTurnStarts(starts, outstanding.map(entry => neededFrom(starts, entry.admission, entry.after)))
  }, [])

  const promoteStarted = useCallback(() => {
    const starts = latest.current.turnStarts?.() ?? []
    const index = queuedRef.current.findIndex(entry => admissionTurn(starts, entry.admission).started)

    if (delegationRef.current !== null || index < 0) {
      return
    }

    const [next] = queuedRef.current.splice(index, 1)
    setDelegation(next.id)
    activeAdmissionRef.current = next.admission
    activeEntryRef.current = next
    runningRequestRef.current = next.request
    ledger.clear()
    handOffs.clear()
    progressNoteRef.current = null
    sentNoteRef.current = null
    turnObservedRef.current = false
    awaitingFreshTurnRef.current = false
    idleHoldMsRef.current = IDLE_SETTLE_MS
    idleSinceRef.current = null
    submittedAtRef.current = Date.now()
    progressCadenceRef.current.reset()
    resultFlowingRef.current = false
  }, [handOffs, ledger, setDelegation])

  /** A waiting admission the owner ended without starting it (cancelled, failed) leaves: read from its
   *  receipt while nothing runs, the moment its turn would otherwise have begun. */
  const dropUnstarted = useCallback(() => {
    const status = latest.current.admissionStatus
    const now = Date.now()

    if (!status || busyRef.current || now - receiptCheckedAtRef.current < RECEIPT_CHECK_MS) {
      return
    }

    const unstarted = (entry: QueuedDelegation) =>
      Boolean(entry.admission) && !admissionTurn(latest.current.turnStarts?.() ?? [], entry.admission).started

    receiptCheckedAtRef.current = now
    const session = sessionRef.current

    for (const entry of queuedRef.current.filter(unstarted)) {
      void onRoute(status, entry.admission!, entry.route)
        .catch(() => null)
        .then(state => {
          if ((state === 'terminal' || state === 'unknown') && stillOwns(session, entry) && unstarted(entry)) {
            queuedRef.current = queuedRef.current.filter(queued => queued !== entry)
            refreshStatus()
          }
        })
    }
  }, [refreshStatus, stillOwns])

  /** Retire `admission` in the chat `entry` was submitted in. A failed cancel is reported with a
   *  retry: the request is otherwise still queued on the owner and would run. */
  const retireWaiting = useCallback(
    (entry: QueuedDelegation, admission: string) => {
      const cancel = entry.cancel

      if (!cancel) {
        return
      }

      void Promise.resolve()
        .then(() => onRoute(cancel, admission, entry.route))
        .catch(error =>
          notifyError(error, t.composer.queueCancelFailed, {
            action: { label: t.common.retry, onClick: () => retireWaiting(entry, admission) }
          })
        )
    },
    [t]
  )

  /** "Cancel that" drops what waits as well: each waiting request's admission is retired on the
   *  owner (one not acked yet is retired when its ack comes back). */
  const cancelWaiting = useCallback(() => {
    for (const entry of queuedRef.current) {
      entry.cancelled = true

      if (entry.admission) {
        retireWaiting(entry, entry.admission)
      }
    }

    queuedRef.current = []
  }, [retireWaiting])

  /** "Cancel that" for the running voice request: only what its own admission produced. A legacy
   *  gateway (no admissions) interrupts as before. With admissions: its turn running is interrupted;
   *  still queued on the owner it is retired; not acked yet, it is retired when the ack names it; a
   *  turn that is not the voice's (a typed one) is never touched. */
  const cancelRunning = useCallback(() => {
    const starts = latest.current.turnStarts?.()
    const own = activeEntryRef.current
    const admission = activeAdmissionRef.current

    if (!starts) {
      void latest.current.onInterrupt?.()

      return
    }

    if (!delegationRef.current || !own || own.id !== delegationRef.current) {
      return
    }

    // An ack naming no admission is a legacy gateway's: its turn is stopped as before.
    if (admission === null) {
      void latest.current.onInterrupt?.()

      return
    }

    if (admission === undefined) {
      own.cancelled = true

      return
    }

    const turn = admissionTurn(starts, admission)

    if (!turn.started) {
      retireWaiting(own, admission)
    } else if (!turn.over && busyRef.current) {
      void latest.current.onInterrupt?.()
    }
  }, [retireWaiting])

  /** The chat's own Stop/Esc halted the run: like a spoken cancel for what the voice still has in
   *  flight (a deferred steer or note and its refusal fallback, the waiting requests), without a
   *  second interrupt (the halt itself stopped the run). */
  const cancelPending = useCallback(() => {
    cancelEpochRef.current += 1
    cancelWaiting()
    refreshStatus()
  }, [cancelWaiting, refreshStatus])

  const end = useCallback(async () => {
    startEpochRef.current += 1
    cancelEpochRef.current += 1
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
    queuedRef.current = []
    setDelegation(null)
    ledger.clear()
    speakingRef.current = false
    session?.close()
    micFeed.reset()
    setMuted(false)
    levelStore.set(0)
    setStatus('idle')
  }, [finishedNote, ledger, levelStore, micFeed, setDelegation, spokenLines])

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
    const askedCard = new LiveAskedCard(() => latest.current.voicePrompts)
    askedCardRef.current = askedCard
    taskInCallRef.current = false
    // A new call: no reply state of an earlier one is retried or counted as heard.
    handOffs.clear()

    /** Redirect the running turn. The redirect restarts it (a longer quiet spell before it counts as
     *  over). Its correction row goes into the chat as it is sent (flagged spoken), and only what
     *  follows that row is spoken (live-voice-corrections.ts::afterLastCorrection). */
    const redirectRunningTurn = (
      steer: (text: string) => Promise<boolean> | boolean,
      prompt: string,
      generation: number,
      submit: () => void
    ) => {
      idleHoldMsRef.current = STEER_SETTLE_MS
      forgetUnsaid()
      // Only a known refusal is a fresh request: a steer that failed ambiguously may have landed,
      // and sending it again would run it twice. The call and the generation decide, never whether
      // the turn it corrected still holds the call: one that finished meanwhile still gets its fresh
      // request, so the words are never lost.
      const epoch = cancelEpochRef.current
      void Promise.resolve()
        // Deferred a tick: a hang-up or a cancel in between means it is never sent (a second request
        // in the same frame does not: it is not a cancel).
        .then(() => (stillOwns(session, undefined, epoch) ? steer(prompt) : undefined))
        .then(
          accepted => {
            if (delegationGenRef.current === generation && accepted === false && stillOwns(session, undefined, epoch)) {
              submit()
            }
          },
          // The connection went away under it: it may have landed, and its words are held like a lost request's.
          () => {
            if (stillOwns(session, undefined, epoch)) {
              session.speak(delegationRef.current, UNDELIVERED_LINES.unconfirmed)
            }
          }
        )
    }

    /** Without a connection a redirect or a note reaches nothing: as a request its words are kept. */
    const turnReachable = () => busyRef.current && !latest.current.chatOffline?.()

    /** A steer redirects the turn already running (its reply keeps streaming into this call); an
     *  aside joins it as a note. With nothing running, or when the turn refuses, either is a fresh
     *  request. */
    const joinRunningTurn = (
      action: VoiceLiveDelegationOptions['action'],
      prompt: string,
      generation: number,
      submit: () => void,
      request: null | string
    ) => {
      const steer = latest.current.onSteer
      const note = latest.current.onAside

      // Gemini can send one hand-off twice, ~1 s apart: the same request again is the turn
      // already running (its tool call was answered as working), never a newer request that
      // supersedes and fails it.
      // A request already waiting is the same request, whatever holds the call (a typed turn, too).
      const queued = queuedRef.current.some(entry => entry.request === request)
      const running = delegationRef.current !== null && request === runningRequestRef.current

      if (action === 'ask' && request !== null && (queued || running)) {
        // Not a newer request: a pending steer's refusal fallback still belongs to the original.
        if (delegationGenRef.current === generation) {
          delegationGenRef.current -= 1
        }

        return
      }

      const reachable = turnReachable()

      if (action === 'steer' && reachable && steer) {
        redirectRunningTurn(steer, prompt, generation, submit)
      } else if (
        // GPT-Live's ordinary hand-off carries no action: it is a request too.
        (action === undefined || action === 'ask') &&
        latest.current.busyInputMode === 'steer' &&
        reachable &&
        delegationRef.current &&
        steer
      ) {
        // busy_input_mode steer: a newer request joins the voice's running turn (#142410). Tracked
        // as the running request, so Gemini's repeated hand-off of it is not steered twice.
        runningRequestRef.current = request
        redirectRunningTurn(text => steer(text, 'steer'), prompt, generation, submit)
      } else if (action === 'aside' && reachable && delegationRef.current && note) {
        return noteRunningTurn(note, prompt, generation, submit)
      } else {
        submit()
      }
    }

    /** Words the voice kept to itself join the running turn as a note; refused, a fresh request. */
    const noteRunningTurn = (
      note: (text: string) => Promise<boolean> | boolean,
      prompt: string,
      generation: number,
      submit: () => void
    ) => {
      idleHoldMsRef.current = STEER_SETTLE_MS
      // Keep GPT-Live's queued reading on hold until a refused note has replaced the request. Like a
      // steer, the call, no cancel since, and the generation decide (the noted turn may have
      // finished meanwhile).
      const epoch = cancelEpochRef.current
      return Promise.resolve(note(prompt))
        .catch(() => false)
        .then(accepted => {
          if (!stillOwns(session, undefined, epoch) || delegationGenRef.current !== generation) {
            return
          }

          if (accepted) {
            corrections.asideJoined(latest.current.turnProgress?.()?.stepsDone)
          } else {
            submit()
          }
        })
    }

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
    const asideForTask = async (utterance: number, request: string, epoch: number) => {
      const answeredCard = askedCard.claim(utterance, request)
      const answered = answeredCard && (await answeredCard)

      // Judged after an await: an ended or cancelled call's aside concerns nothing (ignored).
      return stillOwns(session, undefined, epoch) && !answered && corrections.concernsTask(request, asideView)
    }

    /** Settle the words' claim on the card the turn is blocked on: true when they answered it (taken
     *  through `through`) or the call ended meanwhile (nothing of it is touched then). */
    const cardHandled = async (claim: Promise<boolean>, through: typeof delegatedThroughRef.current, epoch: number) => {
      const answered = await claim

      if (!stillOwns(session, undefined, epoch)) {
        return true
      }

      if (answered) {
        delegatedThroughRef.current = through
      }

      return answered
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

    /** The voice produced output (audio, or a transcript fragment with words in it) while timed-out
     *  hand-offs wait for their retry and nothing else is in flight: their reading started late, so
     *  they were heard after all. Output after the user spoke answers them (a status question): the
     *  retry still comes, in quiet. */
    const voiceOutput = (text?: string) => {
      if ((text !== undefined && !text.trim()) || handOffs.userSpoke || handOffs.inFlight) {
        return
      }

      ledger.mark(handOffs.heardLate().flatMap(record => (record.unmarked ? record.sentences : [])))
      handOffs.stopRetry()
    }

    /** The voice answers a status question itself: those words are handled, never the next
     *  request's. An aside that is not about the task may be half of a new request, so it stays. */
    const voiceHandled = (heard: DelegationHeard, action: VoiceLiveDelegationOptions['action']) => {
      if (action !== 'aside') {
        delegatedThroughRef.current = heard.through
      }
    }

    /** After the hold the transcript is still a strict word prefix of the hand-off's own text: its
     *  tail never arrived. The partial words are consumed (never prepended to the retry) and the
     *  voice asks for the full request, once: a second miss in a row goes to Hermes as heard, so a
     *  voice whose hand-off adds words of its own can never stall every request of the call. An
     *  aside is no hand-off (the retry's own settle can come before its hand-off): it changes nothing. */
    let askedRepeat = false
    const askedForRepeat = (delegationId: string, heard: DelegationHeard, options?: VoiceLiveDelegationOptions) => {
      if (options?.action === 'aside') {
        return false
      }

      askedRepeat = !askedRepeat && missingTranscriptTail(heard.said, options?.handoffText)

      if (askedRepeat) {
        delegatedThroughRef.current = heard.through
        session.speak(delegationId, 'I may have missed the end. Could you repeat the full request?')
      }

      return askedRepeat
    }

    /** cancel_hermes while a question card is open can be the user's answer to it ("Cancel" of Cancel /
     *  Send): true when the card took the words, or there is nothing left to cancel. The call can come
     *  before they are written. */
    const cardTakesCancel = async (epoch: number) => {
      const until = Date.now() + CANCEL_WORDS_WAIT_MS

      while (session.userWordsSettled?.() === false && Date.now() < until && stillOwns(session, undefined, epoch)) {
        await new Promise(resolve => window.setTimeout(resolve, 50))
      }

      // The call ended, or another cancel came first, meanwhile.
      if (!stillOwns(session, undefined, epoch)) {
        return true
      }

      const heard = delegationPrompt(session.contextWindow(), delegatedThroughRef.current)
      const claim = askedCard.claimCancel(utteranceIdRef.current, userUtteranceRef.current.trim() || heard.prompt)

      return claim !== null && (await cardHandled(claim, heard.through, epoch))
    }

    /** cancel_hermes: the running task and what waits behind it stop, unless a question card took the words. */
    const cancelTask = async (context: LiveTranscriptFragment[], utterance: number, epoch: number) => {
      const cardFirst = askedCard.openQuestion() !== null || askedCard.picked(utterance)

      if (cardFirst && (await cardTakesCancel(epoch))) {
        return
      }

      delegationGenRef.current += 1
      cancelEpochRef.current += 1
      // "Cancel that" is taken: it never opens the next request.
      delegatedThroughRef.current = delegationPrompt(context, delegatedThroughRef.current).through
      cancelRunning()
      cancelWaiting()
      setDelegation(null)
      forgetUnsaid()
      progressNoteRef.current = null
      sentNoteRef.current = null
      resultFlowingRef.current = false
      refreshStatus()
    }

    /** GPT-Live keeps a bare "Abbrechen!" to itself: it stops the task it was said about. Not while a card
     *  asks something, nor when it answered one: there it may be the name of an option. */
    const cancelsAside = (delegationId: string, utterance: number, options?: VoiceLiveDelegationOptions) =>
      options?.action === 'aside' &&
      delegationId === delegationRef.current &&
      cancelsTaskElsewhere(options.request ?? '') &&
      !latest.current.voicePrompts?.pending() &&
      !askedCard.picked(utterance)

    const handlers: VoiceLiveHandlers = {
      onAuthFallback: whileCurrent(fallback => latest.current.onAuthFallback?.(fallback, modeRef.current)),
      // The voice model answers a bare "stop" itself (it just goes quiet) and
      // never delegates it, so the spoken stop phrase is judged on the user
      // transcript once the utterance settles.
      onTranscript: whileCurrent(fragment => {
        if (fragment.speaker !== 'user') {
          voiceOutput(fragment.text)
          spokenLines.voiceSaid(fragment)

          return
        }

        spokenLines.userSaid(fragment)
        handOffs.userSpoke = true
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

          if (!stillOwns(session)) {
            return
          }

          const id = utteranceIdRef.current
          void askedCard.claim(id, utterance)

          // "Cancel" that picked the card's Cancel ends nothing.
          if (isVoiceStopCommand(utterance) && !askedCard.picked(id)) {
            stopTimerRef.current = window.setTimeout(() => {
              stopTimerRef.current = null

              if (stillOwns(session)) {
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
        spokenLines.flush()
        micFeed.reset()
        queuedRef.current = []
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

        const utterance = options?.utterance ?? utteranceIdRef.current
        const { heard, owned } = heardForDelegation(context)
        // Snapshot before any await: a spoken cancel or a hang-up meanwhile takes this one too.
        const epoch = cancelEpochRef.current

        if (cancelsAside(delegationId, utterance, options)) {
          return cancelTask(context, utterance, epoch)
        }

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
              !(await asideForTask(utterance, options.request ?? '', epoch))
            : notForHermes(heardPrompt, options?.action)

        // The aside judgement may have awaited: a call that ended meanwhile takes nothing more.
        if (ignored || !stillOwns(session, undefined, epoch)) {
          voiceHandled(heard, options?.action)

          return
        }

        // Only for words that go to Hermes: a status question is the voice's to answer, however it is worded.
        if (askedForRepeat(delegationId, heard, options)) {
          return
        }

        if (options?.action === 'cancel') {
          return cancelTask(context, utterance, epoch)
        }

        const generation = ++delegationGenRef.current

        // What the user just said became a Hermes request: its prompt row shows it.
        spokenLines.delegated()

        // "The second one." / "Yes, go ahead." answers the card the turn is blocked on, not a new task.
        const answering = askedCard.claim(utterance, heard.prompt || heardPrompt)

        if (answering && (await cardHandled(answering, heard.through, epoch))) {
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

          if (!stillOwns(session, undefined, epoch)) {
            return
          }

          reread = delegationPrompt(session.contextWindow(), owned)
        }

        const source = reread ?? heard
        const voiceContext = `${source.context}${restatement}`
        const prompt = reread ? reread.prompt : heardPrompt
        delegatedThroughRef.current = source.through

        if (stopOnly && isBareStop(prompt)) {
          void end()
          latest.current.onStopWord?.()

          return
        }

        const request = requestKey(options?.request)

        /** Say that a request did not get through, unless the user called it off or the call is over. */
        const sayUndelivered = (
          entry: QueuedDelegation,
          result: LiveAdmission | LiveUndelivered | void
        ): LiveAdmission | void => {
          if (!result || !('undelivered' in result)) {
            return result
          }

          if (!entry.cancelled && stillOwns(session, entry)) {
            session.speak(delegationId, UNDELIVERED_LINES[result.undelivered])
          }

          return false
        }

        const submit = () => {
          // A newer request supersedes an in-flight turn: stop it so the answer the voice speaks is
          // for what the user asked last. busy_input_mode steer/queue keeps the turn (and its tool
          // call) running; the busy submit queues the request behind it (#142410).
          const busyMode = latest.current.busyInputMode

          // Without a connection too: this request probably fails, so the turn it follows goes on and keeps its answer.
          const keepsTurn = busyMode === 'steer' || busyMode === 'queue' || Boolean(latest.current.chatOffline?.())

          if (busyRef.current && !keepsTurn) {
            void latest.current.onInterrupt?.()
          }

          pruneStarts()
          const unheard = unheardFinishedAnswer()
          const after = latest.current.turnStarts?.().at(-1) ?? null
          const turnContext = unheard.length ? `${voiceContext}\n${unheardAnswerContext(unheard)}` : voiceContext

          // While a turn runs, a delegation still holds the call or requests wait, this request waits
          // for its own admission's turn: nothing running, waiting or still to be said is replaced.
          const waits = busyRef.current || delegationRef.current !== null || queuedRef.current.length > 0

          if (keepsTurn && waits && latest.current.turnStarts) {
            const entry: QueuedDelegation = { after, cancel: latest.current.cancelAdmission, id: delegationId, request }
            const leave = () => {
              queuedRef.current = queuedRef.current.filter(queued => queued !== entry)
              refreshStatus()
            }
            queuedRef.current.push(entry)
            taskInCallRef.current = true
            floor.touch(Date.now())
            refreshStatus()
            void Promise.resolve(latest.current.onSubmit(prompt, turnContext)).then(
              result => {
                const admitted = sayUndelivered(entry, result)

                // Refused, or accepted with no admission to follow: no turn of its own to wait for.
                if (admitted && admitted.admissionId) {
                  // The route travels with the request: its receipt, cancel and every Retry use it.
                  entry.route = admitted.route
                }

                if (admitted && admitted.admissionId && entry.cancelled) {
                  // Cancelled before its ack came back: retire it now (in its own chat).
                  retireWaiting(entry, admitted.admissionId)
                } else if (!stillOwns(session, entry)) {
                  return
                } else if (admitted && admitted.admissionId) {
                  entry.admission = admitted.admissionId
                } else {
                  leave()
                }
              },
              error => {
                notifyError(error, voiceCopy.liveDelegationFailed, { durationMs: 0 })

                if (stillOwns(session, entry)) {
                  leave()
                  session.speak(delegationId, 'Sorry, I could not reach Hermes for that request.')
                }
              }
            )

            return
          }

          const superseded = latest.current.pendingResponse()

          setDelegation(delegationId)
          activeAdmissionRef.current = undefined
          const own: QueuedDelegation = { after, cancel: latest.current.cancelAdmission, id: delegationId, request }
          activeEntryRef.current = own
          corrections.requestSuperseded(superseded)
          runningRequestRef.current = request
          taskInCallRef.current = true
          forgetUnsaid()
          progressNoteRef.current = null
          sentNoteRef.current = null
          turnObservedRef.current = false
          awaitingFreshTurnRef.current = busyRef.current
          idleHoldMsRef.current = IDLE_SETTLE_MS
          idleSinceRef.current = null
          submittedAtRef.current = Date.now()
          floor.touch(submittedAtRef.current)
          progressCadenceRef.current.reset()
          resultFlowingRef.current = false
          latest.current.consumePendingResponse()
          refreshStatus()
          void Promise.resolve(latest.current.onSubmit(prompt, turnContext)).then(result => {
            const admitted = sayUndelivered(own, result)
            own.route = admitted ? admitted.route : undefined

            if (own.cancelled && admitted && admitted.admissionId) {
              // A spoken cancel came before the ack: retire what it names.
              retireWaiting(own, admitted.admissionId)
            } else if (!stillOwns(session, own)) {
              // A late ack of an ended call (or a request since replaced) acts on nothing current.
              return
            } else if (admitted === false) {
              // Refused (middleware, the session lock): no turn of its own, so it holds the call no more.
              setDelegation(null)
              promoteStarted()
              refreshStatus()
            } else {
              // An ack naming no admission (or a caller that returns none) is a legacy gateway's.
              activeAdmissionRef.current = admitted ? admitted.admissionId : null
              own.admission = activeAdmissionRef.current ?? undefined
            }
          }, error => {
            notifyError(error, voiceCopy.liveDelegationFailed, { durationMs: 0 })

            if (stillOwns(session, own)) {
              session.speak(delegationId, 'Sorry, I could not reach Hermes for that request.')
              setDelegation(null)
              refreshStatus()
            }
          })
        }

        return joinRunningTurn(options?.action, prompt, generation, submit, request)
      },
      onError: whileCurrent((message, fatal) => {
        notify({ kind: fatal ? 'error' : 'warning', message, title: voiceCopy.liveError })
      }),
      onUserSpeaking: whileCurrent(speaking => {
        floor.userSpeakingChange(speaking, Date.now())

        if (speaking) {
          handOffs.userSpoke = true
          resultFlowingRef.current = false
          finishedNote.send()
        }
      }),
      onSpeakingChange: whileCurrent(speaking => {
        floor.mouthSpeakingChange(speaking, Date.now())

        if (speaking) {
          voiceOutput()
        }

        speakingRef.current = speaking

        corrections.voiceSpeaking(speaking, Date.now())
        levelStore.set(speaking ? 0.6 : 0)
        refreshStatus()
      }),
      // Which hand-offs' readings the voice started (voice-live-commentary.ts).
      onSpeechHeard: whileCurrent(ids => handOffs.heard(ids)),
      // Hand-offs whose reading the voice never started get one retry each, when the floor is free.
      // Still driving: their sentences are un-marked, so the reply hands them over again in order.
      // Settled: they are said again as they were. A newer request (forgetUnsaid) drops them.
      onSpeechUnheard: whileCurrent((ids, delegationId) => {
        const retryable = handOffs.unheard(ids)

        if (!retryable.length || !delegationId) {
          return
        }

        if (delegationRef.current === delegationId) {
          retryable.forEach(record => (record.unmarked = true))
          ledger.unmark(retryable.flatMap(record => record.sentences))
          resultFlowingRef.current = false

          return
        }

        if (delegationRef.current !== null || handOffs.retrying) {
          return
        }

        handOffs.retryEvery(() => {
          const waiting = handOffs.waiting()

          if (sessionRef.current !== session || delegationRef.current !== null || !waiting.length) {
            handOffs.stopRetry()
          } else if (floorRef.current.free(Date.now())) {
            handOffs.stopRetry()
            handOffs.userSpoke = false
            const content = waiting.map(record => record.content).join(' ')
            handOffs.handed(session.speak(delegationId, content), content, waiting.flatMap(record => record.sentences))
          }
        }, 200)
      })
    }

    const sessionMode = modeRef.current
    const session = LIVE_ENGINES[sessionMode].create(handlers, latest.current.callOwner?.() ?? ownerRef.current)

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
    cancelRunning,
    cancelWaiting,
    corrections,
    promoteStarted,
    pruneStarts,
    retireWaiting,
    stillOwns,
    end,
    finishedNote,
    forgetUnsaid,
    handOffs,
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
    // The call's own card tracker, created with its session.
    const askedCard = askedCardRef.current

    if (!session || !askedCard) {
      return undefined
    }

    if (!delegationId) {
      // No delegation holds the call: waiting requests take it over as their own turns start.
      const waiting = () => {
        if (sessionRef.current === session && !delegationRef.current && queuedRef.current.length > 0) {
          dropUnstarted()
          promoteStarted()
        }
      }

      const timer = window.setInterval(waiting, 200)

      return () => window.clearInterval(timer)
    }

    const trackBusy = () => {
      if (busyRef.current) {
        // Still the superseded turn: the new request has not started running yet.
        if (!awaitingFreshTurnRef.current) {
          turnObservedRef.current = true
        }

        idleSinceRef.current = null
      } else {
        awaitingFreshTurnRef.current = false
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

    /** Before any reply: ask a blocking card aloud (again after an unclear answer), or say a
     *  progress line on a long silence. */
    const speakWhileWaiting = (now: number, hasReply: boolean) => {
      const prompt = latest.current.voicePrompts?.pending() ?? null

      if (prompt && askedCard.isDue(prompt) && floorRef.current.free(now)) {
        session.speak(delegationId, askedCard.ask(prompt))
      }

      const note = progressNoteRef.current

      if (!hasReply && !prompt && ledger.empty && progressCadenceRef.current.due(now, floorRef.current.quietFor(now), note)) {
        progressCadenceRef.current.said(now, note)
        session.progress(delegationId, note)
      }
    }

    /** Progress, cards and waiting lines describe the running turn: only while that is this request's
     *  own (`over`: a later admission's turn, a typed one, is not the voice's to report). */
    const reportWhileRunning = (over: boolean, response: null | PendingVoiceResponse, now: number) => {
      if (over) {
        return
      }

      // A complete answer has its finished note (driveReply): a running note sent now would replace it.
      if (!response || response.pending || busyRef.current) {
        sendProgressNote()
      }

      speakWhileWaiting(now, Boolean(response))
    }

    /** Hand the reply's unsaid sentences over when the floor allows; true once the turn is settled. */
    const driveReply = (
      response: PendingVoiceResponse,
      now: number,
      idleSettled: boolean,
      over: boolean,
      turn: TurnWindow | undefined,
      stopped: boolean
    ): boolean => {
      turnObservedRef.current = true

      // A turn another admission's turn followed is over, though busy now reads that one.
      const final = !response.pending && (over || !busyRef.current)

      // The voice may be asked how it is going before it says the answer: from now on it is done.
      if (final && doneNotedRef.current !== delegationId) {
        doneNotedRef.current = delegationId
        session.think(delegationId, voiceFinishedNote(response.text, false))
      }

      // A long answer: its start is spoken, the rest stays in the chat (closed by wrapUp below).
      // A stopped reply (Desktop Stop) has nothing more to say: it settles as any other does.
      const capped = capSpokenReply(stopped ? '' : response.text, { streaming: !final })
      const unsaid = ledger.unsaid(
        replyHandOff(capped.text, { final: final || capped.cut, sealed: idleSettled || capped.cut }, final)
      )
      // Never over the user or the voice's own answer: unsaid sentences wait here for quiet, and a
      // newer delegation (submit clears the ledger and consumes this reply) drops them.
      const mayRelease = resultFlowingRef.current ? !floorRef.current.userTalking(now) : floorRef.current.free(now)

      if (unsaid.length > 0 && mayRelease) {
        handOffs.handOver(unsaid, content => session.speak(delegationId, content))
        ledger.mark(unsaid)
        handOffs.userSpoke = false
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

      latest.current.consumePendingResponse(turn)

      return true
    }

    /** This turn is over: a waiting request whose admission's turn has started takes the call over;
     *  the others keep waiting (the next start promotes them: `promoteStarted`). */
    const handOver = () => {
      setDelegation(null)
      promoteStarted()
      pruneStarts()
    }

    /** The running request's admission, read from its receipt while nothing runs: ended without
     *  starting, it holds the call no longer. */
    const releaseIfEnded = (admission: string) => {
      const status = latest.current.admissionStatus
      const now = Date.now()

      if (!status || busyRef.current || now - activeCheckedAtRef.current < RECEIPT_CHECK_MS) {
        return
      }

      activeCheckedAtRef.current = now
      const own = activeEntryRef.current
      void onRoute(status, admission, own?.route)
        .catch(() => null)
        .then(state => {
          const unstarted = !admissionTurn(latest.current.turnStarts?.() ?? [], admission).started

          // Still this call, this request and this admission: a late receipt never clears a newer one.
          const current =
            stillOwns(session, own) && delegationRef.current === delegationId && activeAdmissionRef.current === admission

          if ((state === 'terminal' || state === 'unknown') && unstarted && current) {
            handOver()
            refreshStatus()
          }
        })
    }

    const tick = () => {
      if (sessionRef.current !== session || delegationRef.current !== delegationId) {
        return
      }

      trackBusy()

      const now = Date.now()
      // This delegation's own turn: its reply window, and over once any later admission's turn began.
      const admission = activeAdmissionRef.current
      // An ack naming no admission is a legacy gateway's: its reply is read as before.
      const starts = admission === null ? undefined : latest.current.turnStarts?.()
      const { over, started, window: turn } = admissionTurn(starts ?? [], admission)

      if (starts && !started) {
        // Nothing to read until its own admission's turn has started; one the owner ended unstarted
        // (cancelled elsewhere) lets the call go.
        if (admission) {
          releaseIfEnded(admission)
        }

        return
      }

      // Idle must hold for a moment before the turn counts as over: the first submit in a new chat
      // re-homes the draft onto its real session, and a steer seals the partial answer and restarts
      // the turn, and busy reads false for a beat in both while Hermes is still working.
      const idleSettled = over || (idleSinceRef.current !== null && now - idleSinceRef.current >= idleHoldMsRef.current)

      const pending = latest.current.pendingResponse(turn)
      // Stop ends the reply where it is: nothing of it not yet heard is said, or retried, after it.
      const stopped = Boolean(pending?.stopped)

      // Only its own hand-offs: a finished earlier reply's sentence still queued is said as on main.
      const unheard = stopped ? handOffs.dropUnheard() : []

      if (unheard.length > 0) {
        session.dropQueuedSpeech?.(unheard)
      }

      const response = corrections.speakable(pending, {
        settled: idleSettled,
        steps: latest.current.turnProgress?.()?.stepsDone
      })

      reportWhileRunning(over, response, now)

      if (response) {
        if (driveReply(response, now, idleSettled, over, turn, stopped)) {
          handOver()
          finishedNote.schedule(session, delegationId, response.text)
          refreshStatus()
        }

        return
      }

      // The submit ack lags: give the turn time to be seen running before
      // reading "idle and no reply" as a finished turn.
      if (idleSettled && (turnObservedRef.current || now - submittedAtRef.current > SUBMIT_SETTLE_GRACE_MS)) {
        // Turn settled without a speakable reply (tool-only, error, interrupted).
        const saidNothing = ledger.empty

        if (turn !== undefined) {
          latest.current.consumePendingResponse(turn)
        }

        handOver()

        if (saidNothing) {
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
    busy,
    corrections,
    dropUnstarted,
    finishedNote,
    handOffs,
    ledger,
    promoteStarted,
    pruneStarts,
    refreshStatus,
    setDelegation,
    stillOwns,
    status
  ])

  // Only the user's turn counts toward the call's quiet limit (wake-call-quiet.ts).
  const userTurn = enabled && !muted && !busy && status === 'listening'
  useQuietHangUp(quietLimitMs, userTurn, floorRef, micFeed.stream, () => {
    void end()
    onQuietEnd?.()
  })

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
    cancelPending,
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

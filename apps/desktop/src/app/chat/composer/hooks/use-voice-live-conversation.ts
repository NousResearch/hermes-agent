import { atom, type WritableAtom } from 'nanostores'
import { useCallback, useEffect, useRef, useState } from 'react'

import type { OwnerScope } from '@/api/client'
import { useI18n } from '@/i18n'
import type { VoiceLiveCopy } from '@/i18n/types_voice_live'
import { LiveAudioUnsupportedError, type LiveAudioUnsupportedReason, type PrimedLiveAudio } from '@/lib/live-audio'
import { createLiveVoiceTransport } from '@/lib/live-voice-transport'
import { sanitizeTextForSpeech } from '@/lib/speech-text'
import type {
  LiveHistoryMessage,
  LiveTranscriptFragment,
  LiveVoiceEngine,
  LiveVoiceTransport
} from '@/lib/voice-live'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'
import { notify, notifyError } from '@/store/notifications'
import { $speakerBargeIn, speakerBargeInAllowed } from '@/store/voice-live'

import { useComposerScope } from '../scope'

import { micError, type MicRecorderErrorCopy } from './use-mic-recorder'
import type { ConversationStatus } from './use-voice-conversation'

/** How long an accepted delegation may sit before the gateway shows the turn running. */
const SUBMIT_SETTLE_GRACE_MS = 15_000
/** Quiet after the last user transcript fragment before the utterance is judged
 *  as a whole ("stop" ends the chat; "stop the container" is a request). */
const UTTERANCE_SETTLE_MS = 1_500
/** A turn still running after this long stops holding the voice: engines without
 *  a streamed reply are told it is still going (Hermes itself is not interrupted). */
export const DELEGATION_TIMEOUT_MS = 5 * 60_000
/** How long a superseding delegation waits for the turn it cancelled to stop running. */
const CANCEL_SETTLE_MS = 5_000
const CANCEL_POLL_MS = 50

const DELEGATION_TIMEOUT_RESULT = 'Hermes is still working on that; the answer will appear in the chat.'
const NO_SPOKEN_RESULT = 'Hermes finished that request without a spoken result.'
const SUPERSEDED_RESULT = 'Superseded by a newer request.'
const CHAT_SWITCHED_RESULT = 'The user moved to another chat before Hermes answered.'
const DELEGATION_FAILED_SPEECH = 'Sorry, I could not reach Hermes for that request.'

/** The copy key naming what is missing. A secure page without `mediaDevices` is not an HTTPS problem. */
const UNSUPPORTED_COPY: Record<LiveAudioUnsupportedReason, keyof VoiceLiveCopy> = {
  'insecure-context': 'insecureContext',
  'no-audio-context': 'noAudioContext',
  'no-media-devices': 'noMediaDevices'
}

interface PendingVoiceResponse {
  id: string
  pending: boolean
  text: string
}

interface VoiceLiveConversationOptions {
  busy: boolean
  enabled: boolean
  engine: LiveVoiceEngine
  onFatalError?: () => void
  /** Interrupt the in-flight Hermes turn (Stop-button seam). Fired only when a
   *  new delegation supersedes a turn THIS conversation submitted and still
   *  owns; never for a turn it cannot identify (closed session, other chat). */
  onInterrupt?: () => Promise<void> | void
  onStopWord?: () => void
  /** The (connection, profile) latched when Start was pressed; the transport, history and
   *  chat ownership stay on it. Defaults to the composer's scope. */
  owner?: OwnerScope
  /** The chat the composer is on. Voice-owned turns belong to one
   *  (connection, profile, chat): leaving it ends their ownership, so another
   *  chat's reply is never spoken into this call and Stop never reaches it. */
  sessionId?: null | string
  /** Submit a Hermes turn: `text` is the user's last words (the bubble and the
   *  persisted row), `voiceContext` the recent spoken exchange for the model.
   *  Resolves `false` when no turn was started. */
  onSubmit: (
    text: string,
    voiceContext: string,
    /** Reports the session identity the gateway admitted the turn into. Callers
     *  forward it to `SubmitTextOptions.onAccepted`; without it a fresh chat's
     *  first rendered id is trusted as the same chat. */
    onAccepted?: (identity: { runtimeSessionId: string; storedSessionId: null | string }) => void
  ) => Promise<boolean> | boolean
  pendingResponse: () => PendingVoiceResponse | null
  consumePendingResponse: () => void
  /** Text turns to seed the live model with when the session opens. */
  seedHistory: () => LiveHistoryMessage[]
  /** Names of tools currently running in the turn (quiet progress for the voice). */
  activeToolLabel?: () => null | string
  beforeMicOpen?: () => Promise<void> | void
  /** Audio primed inside the user's tap (iOS unlocks audio and the mic only there). */
  takePrimedAudio?: () => null | PrimedLiveAudio
}

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  last said (the persisted user row), `context` the recent spoken exchange
 *  that rides the model input only (see speech/voice/live.py). */
export function delegationPrompt(context: LiveTranscriptFragment[]): { context: string; prompt: string } {
  const turns: Array<{ speaker: 'assistant' | 'user'; text: string }> = []

  for (const fragment of context) {
    const last = turns.at(-1)

    if (last && last.speaker === fragment.speaker) {
      last.text += fragment.text
    } else {
      turns.push({ speaker: fragment.speaker, text: fragment.text })
    }
  }

  const lastUser = [...turns].reverse().find(turn => turn.speaker === 'user')
  const prompt = (lastUser?.text ?? '').replace(/\s+/g, ' ').trim()

  const transcript = turns
    .map(turn => `${turn.speaker === 'user' ? 'User' : 'Voice assistant'}: ${turn.text.replace(/\s+/g, ' ').trim()}`)
    .filter(line => !line.endsWith(': '))
    .join('\n')

  return { context: transcript, prompt: prompt || transcript.slice(-400) }
}

/**
 * Body of the session-end toast. `connection_lost` and `closed` are our own
 * machine reasons (`lib/voice-live.ts`) and get i18n copy; so does a blank
 * reason, which has no wording of its own. Any other reason is server-sent and
 * unbounded, so it passes through verbatim (issue #111987 — no redaction claim
 * for vendor strings).
 */
export function liveEndedMessage(
  reason: string,
  usageSeconds: null | number,
  copy: { liveEndedClosed: string; liveEndedConnectionLost: string }
): string {
  let text = reason?.trim() ?? ''

  if (text === 'connection_lost') {
    text = copy.liveEndedConnectionLost
  } else if (text === 'closed' || !text) {
    text = copy.liveEndedClosed
  }

  return usageSeconds != null ? `${text} (${Math.round(usageSeconds)}s)` : text
}

function startFailure(error: unknown, voiceCopy: MicRecorderErrorCopy, liveCopy: VoiceLiveCopy): unknown {
  if (error instanceof LiveAudioUnsupportedError) {
    return new Error(liveCopy[UNSUPPORTED_COPY[error.reason]])
  }

  // Only a mic DOMException gets the recorder's copy: the start catch also
  // takes non-mic failures ('GPT-Live session already started', 'Missing local
  // SDP offer', API errors) — those keep their own message.
  return error instanceof DOMException ? micError(error, voiceCopy) : error
}

/**
 * Live voice conversation engine (GPT-Live or Gemini Live) — same public shape
 * as `useVoiceConversation` so the composer can mount either from
 * `voice.voice_chat_mode`.
 *
 * Status mapping: `listening` = session up, voice idle; `speaking` = the
 * remote track is producing audio; `thinking` = the session is starting, the
 * model is working, or a delegation is in flight in Hermes. There is no
 * `transcribing` phase: the voice model owns speech.
 *
 * Reply drive: a transport that streams (`streamsReplies`, GPT-Live) is fed
 * Hermes' sentences as they are written; one that cannot (Gemini Live) gets the
 * whole spoken answer once, when the turn settles.
 */
export function useVoiceLiveConversation({
  busy,
  enabled,
  engine,
  onFatalError,
  onInterrupt,
  onStopWord,
  onSubmit,
  owner,
  pendingResponse,
  consumePendingResponse,
  seedHistory,
  sessionId,
  activeToolLabel,
  beforeMicOpen,
  takePrimedAudio
}: VoiceLiveConversationOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const liveCopy = t.voiceLive
  const [status, setStatus] = useState<ConversationStatus>('idle')
  const [muted, setMuted] = useState(false)
  // Event-owned mirror of `muted`: toggling must read it outside a state updater so the transport is called once per toggle.
  const mutedRef = useRef(false)
  const [needsResume, setNeedsResume] = useState(false)
  const [paused, setPaused] = useState(false)
  const [interruptible, setInterruptible] = useState(false)
  // Level is a coarse speaking/quiet signal here, but it shares the composer's
  // level-store contract so the meter never lands in ChatBar's render path.
  // Lazily initialized inside the ref: useRef(atom(0)) would allocate and
  // discard an atom on every render of the composer.
  const levelStoreRef = useRef<WritableAtom<number> | null>(null)
  levelStoreRef.current ??= atom(0)

  const levelStore = levelStoreRef.current
  // Mirrors delegationRef for the reply-drive effect: a new delegation must
  // restart the feed loop, and a ref write alone does not re-render.
  const [activeDelegation, setActiveDelegation] = useState<null | string>(null)
  const sessionRef = useRef<null | LiveVoiceTransport>(null)
  // The scope's session owner (a Bot's own connection + profile) picks the
  // GPT-Live backend and voice; a ref keeps the long-lived start closures
  // reading the current value.
  const composerScope = useComposerScope()
  const ownerConnectionId = owner ? owner.connectionId : composerScope.connectionId
  const ownerProfile = owner ? owner.profile : composerScope.profile
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  // Bumped by every start/end so an in-flight start() that lost the race
  // (StrictMode double-effect, quick toggle) closes its session instead of
  // leaving a second billed one running.
  const startEpochRef = useRef(0)
  // Bumped whenever the voice call's chat changes: every delegation captures it
  // and is withdrawn (never cancelled, never replied into) once it moved on.
  const chatEpochRef = useRef(0)
  const chatRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile, sessionId })
  // The session ids the gateway admitted the in-flight voice turn into; null until its receipt.
  const admittedRef = useRef<Set<string> | null>(null)
  const startingRef = useRef(false)
  // Set at delegation submit; a turn is only "settled" once it has been seen
  // running (busy) or produced a reply — the gateway ack lags the submit.
  const turnObservedRef = useRef(false)
  const submittedAtRef = useRef(0)
  const enabledRef = useRef(enabled)
  const busyRef = useRef(busy)
  const speakingRef = useRef(false)
  // The model is working (Gemini: thinking or holding a reply for Hermes), and
  // the session is audio-ready only once start() resolved.
  const modelBusyRef = useRef(false)
  const readyRef = useRef(false)
  // Delegation ids already given their one result, and the id whose Hermes turn
  // the transport has acknowledged: the result must never precede the ack.
  const settledRef = useRef(new Set<string>())
  const ackedDelegationRef = useRef<null | string>(null)
  // The delegation whose accepted Hermes turn this conversation owns, and the
  // tail of the submit queue: a new delegation waits for the prior one's submit
  // and for its cancellation, so two turns never overlap and a reply is only
  // ever matched to the delegation that submitted it.
  const ownedTurnRef = useRef<null | string>(null)
  // The call whose submit is awaiting the gateway, and a superseded call whose
  // answer waits for that submit's ack (a result must never precede the ack).
  const submittingRef = useRef<null | string>(null)
  const supersededUnackedRef = useRef<null | string>(null)
  const submitQueueRef = useRef<Promise<void>>(Promise.resolve())
  const replyTextRef = useRef('')
  const userUtteranceRef = useRef('')
  const utteranceTimerRef = useRef<null | number>(null)
  const delegationRef = useRef<null | string>(null)
  const spokenLengthRef = useRef(0)
  const spokenResponseIdRef = useRef<null | string>(null)
  const lastToolLabelRef = useRef<null | string>(null)
  const wasEnabledRef = useRef(enabled)

  const latest = useRef({
    activeToolLabel,
    beforeMicOpen,
    onFatalError,
    onInterrupt,
    onStopWord,
    onSubmit,
    pendingResponse,
    consumePendingResponse,
    seedHistory,
    takePrimedAudio
  })

  latest.current = {
    activeToolLabel,
    beforeMicOpen,
    onFatalError,
    onInterrupt,
    onStopWord,
    onSubmit,
    pendingResponse,
    consumePendingResponse,
    seedHistory,
    takePrimedAudio
  }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    enabledRef.current = enabled
  }, [enabled])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    busyRef.current = busy
  }, [busy])

  const setDelegation = useCallback((id: null | string) => {
    delegationRef.current = id

    if (id === null) {
      ownedTurnRef.current = null
    }

    setActiveDelegation(id)
  }, [])

  const refreshStatus = useCallback(() => {
    if (!sessionRef.current) {
      setStatus('idle')

      return
    }

    if (speakingRef.current) {
      setStatus('speaking')
    } else if (!readyRef.current || modelBusyRef.current || delegationRef.current) {
      setStatus('thinking')
    } else {
      setStatus('listening')
    }
  }, [])

  /** Session-scoped flags that must not outlive the session (end, close, failed start). */
  const clearSessionFlags = useCallback(() => {
    speakingRef.current = false
    modelBusyRef.current = false
    readyRef.current = false
    ackedDelegationRef.current = null
    ownedTurnRef.current = null
    submittingRef.current = null
    supersededUnackedRef.current = null
    submitQueueRef.current = Promise.resolve()
    replyTextRef.current = ''
    settledRef.current.clear()
    setNeedsResume(false)
    setPaused(false)
    setInterruptible(false)
  }, [])

  /** The one result a non-streaming transport gets for a delegation. */
  const deliverOnce = useCallback((session: LiveVoiceTransport, delegationId: string, text: string) => {
    if (settledRef.current.has(delegationId)) {
      return
    }

    settledRef.current.add(delegationId)
    session.deliverResult(delegationId, text)
  }, [])

  const end = useCallback(async () => {
    startEpochRef.current += 1
    startingRef.current = false

    if (utteranceTimerRef.current) {
      window.clearTimeout(utteranceTimerRef.current)
      utteranceTimerRef.current = null
    }

    userUtteranceRef.current = ''
    const session = sessionRef.current
    sessionRef.current = null
    setDelegation(null)
    spokenResponseIdRef.current = null
    spokenLengthRef.current = 0
    clearSessionFlags()
    session?.close()
    mutedRef.current = false
    setMuted(false)
    levelStore.set(0)
    setStatus('idle')
  }, [clearSessionFlags, levelStore, setDelegation])

  /** Wait (bounded) for the gateway to report the cancelled turn no longer running. */
  const waitUntilIdle = useCallback(async (session: LiveVoiceTransport) => {
    for (let waited = 0; busyRef.current && waited < CANCEL_SETTLE_MS; waited += CANCEL_POLL_MS) {
      if (sessionRef.current !== session) {
        return false
      }

      await new Promise<void>(resolve => window.setTimeout(resolve, CANCEL_POLL_MS))
    }

    return !busyRef.current
  }, [])

  /** Hand a delegation to Hermes, then ack it. The ack follows the submit so a
   *  turn that never started is reported as failed, not as running. */
  const submitDelegation = useCallback(
    async (
      session: LiveVoiceTransport,
      delegationId: string,
      prompt: string,
      voiceContext: string,
      chatEpoch: number
    ) => {
      const epoch = startEpochRef.current
      let accepted = false
      submittingRef.current = delegationId
      admittedRef.current = null

      try {
        accepted = await latest.current.onSubmit(prompt, voiceContext, identity => {
          admittedRef.current = new Set(
            [identity.runtimeSessionId, identity.storedSessionId].filter((id): id is string => Boolean(id))
          )
        })
      } catch (error) {
        notifyError(error, voiceCopy.liveDelegationFailed)
      }

      submittingRef.current = null

      // Stopped while the submit was in flight: the closed session is told
      // nothing. A turn that landed anyway can no longer be told apart from the
      // user's own (the chat may have changed), so it is left alone rather than
      // hit with the generic Stop.
      if (startEpochRef.current !== epoch || sessionRef.current !== session) {
        return
      }

      // The turn landed in a chat the call has since left: it is not this call's.
      accepted &&= chatEpochRef.current === chatEpoch
      session.acceptDelegation(delegationId, accepted)

      if (supersededUnackedRef.current === delegationId) {
        supersededUnackedRef.current = null

        if (accepted && !session.streamsReplies) {
          deliverOnce(session, delegationId, SUPERSEDED_RESULT)
        }
      }

      if (accepted) {
        ackedDelegationRef.current = delegationId
        ownedTurnRef.current = delegationId

        return
      }

      if (session.streamsReplies) {
        session.speak(delegationId, DELEGATION_FAILED_SPEECH)
      }

      if (delegationRef.current === delegationId) {
        setDelegation(null)
        refreshStatus()
      }
    },
    [deliverOnce, refreshStatus, setDelegation, voiceCopy]
  )

  /** One queued delegation: cancel the running turn and await it stopping, then submit. */
  const runDelegation = useCallback(
    async (
      session: LiveVoiceTransport,
      delegationId: string,
      prompt: string,
      voiceContext: string,
      chatEpoch: number
    ) => {
      const epoch = startEpochRef.current
      const live = () => sessionRef.current === session && startEpochRef.current === epoch

      // Never submitted: the transport is told this call did not run (not even
      // as running) and a still-current call is cleared.
      const withdraw = () => {
        if (!live()) {
          return
        }

        session.acceptDelegation(delegationId, false)

        if (delegationRef.current === delegationId) {
          setDelegation(null)
          refreshStatus()
        }
      }

      const skipped = () =>
        !live() || chatEpochRef.current !== chatEpoch || delegationRef.current !== delegationId

      if (skipped()) {
        withdraw()

        return
      }

      if (busyRef.current) {
        // The new request supersedes the running turn of this chat. Cancelling
        // it must be confirmed: a turn that may still run is never joined by a
        // second one.
        let cancelled = true

        try {
          await latest.current.onInterrupt?.()
        } catch (error) {
          cancelled = false
          notifyError(error, voiceCopy.liveDelegationFailed)
        }

        cancelled &&= await waitUntilIdle(session)

        if (!cancelled || skipped()) {
          withdraw()

          return
        }
      }

      ownedTurnRef.current = null

      if (skipped()) {
        withdraw()

        return
      }

      // Snapshot the transcript only now that the submit is certain and any Stop has settled: words
      // spoken while it waited in the queue or for the cancel belong to it, and a refused
      // predecessor's slice is back.
      const fresh = delegationPrompt(session.beginDelegation?.(delegationId) ?? [])

      turnObservedRef.current = false
      submittedAtRef.current = Date.now()
      latest.current.consumePendingResponse()

      await (fresh.context
        ? submitDelegation(session, delegationId, fresh.prompt || prompt, fresh.context, chatEpoch)
        : submitDelegation(session, delegationId, prompt, voiceContext, chatEpoch))
    },
    [refreshStatus, setDelegation, submitDelegation, voiceCopy, waitUntilIdle]
  )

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

    // Per start(): which terminal notification this session already showed.
    let fatalErrorShown = false
    let closeHandled = false

    const session = createLiveVoiceTransport(
      engine,
      {
        // The voice model answers a bare "stop" itself (it just goes quiet) and
        // never delegates it, so the spoken stop phrase is judged on the user
        // transcript once the utterance settles.
        onTranscript: fragment => {
          if (fragment.speaker !== 'user') {
            return
          }

          userUtteranceRef.current += fragment.text

          if (utteranceTimerRef.current) {
            window.clearTimeout(utteranceTimerRef.current)
          }

          utteranceTimerRef.current = window.setTimeout(() => {
            utteranceTimerRef.current = null
            const utterance = userUtteranceRef.current
            userUtteranceRef.current = ''

            if (sessionRef.current === session && isVoiceStopCommand(utterance)) {
              void end()
              latest.current.onStopWord?.()
            }
          }, UTTERANCE_SETTLE_MS)
        },
        onClosed: (reason, usageSeconds) => {
          if (sessionRef.current !== session) {
            return
          }

          closeHandled = true
          sessionRef.current = null
          setDelegation(null)
          clearSessionFlags()
          setStatus('idle')

          if (reason !== 'close_requested') {
            if (!fatalErrorShown) {
              notify({
                kind: 'warning',
                message: liveEndedMessage(reason, usageSeconds, voiceCopy),
                title: voiceCopy.liveEnded
              })
            }

            latest.current.onFatalError?.()
          }
        },
        onDelegation: (delegationId, context, request) => {
          if (sessionRef.current !== session) {
            return
          }

          const { context: voiceContext, prompt: transcriptPrompt } = delegationPrompt(context)
          // Gemini's call carries the model's own wording for when the transcript is empty.
          const prompt = transcriptPrompt || (request?.replace(/\s+/g, ' ').trim() ?? '')

          // A spoken stop command ends the conversation instead of becoming a turn.
          if (prompt && isVoiceStopCommand(prompt)) {
            void end()
            latest.current.onStopWord?.()

            return
          }

          const previous = delegationRef.current

          // Only an accepted call is ever answered; one still queued is
          // withdrawn (acked false) by its own queue slot, never delivered to.
          if (previous && previous !== delegationId && !session.streamsReplies) {
            if (submittingRef.current === previous) {
              supersededUnackedRef.current = previous
            } else if (ackedDelegationRef.current === previous) {
              deliverOnce(session, previous, SUPERSEDED_RESULT)
            }
          }

          setDelegation(delegationId)
          spokenResponseIdRef.current = null
          spokenLengthRef.current = 0
          lastToolLabelRef.current = null
          turnObservedRef.current = false
          ackedDelegationRef.current = null
          replyTextRef.current = ''
          submittedAtRef.current = Date.now()
          refreshStatus()

          // A newer request supersedes the owned in-flight turn: the queue stops
          // it before submitting, so the answer the voice speaks is for what the
          // user asked last.
          const chatEpoch = chatEpochRef.current
          // Every link settles: a transport that throws must not wedge the
          // queue and silence all later delegations.
          submitQueueRef.current = submitQueueRef.current
            .then(() => runDelegation(session, delegationId, prompt, voiceContext, chatEpoch))
            .catch(error => void notifyError(error, voiceCopy.liveDelegationFailed))
        },
        onError: (message, fatal) => {
          if (sessionRef.current !== session) {
            return
          }

          if (fatal) {
            fatalErrorShown = true
          }

          notify({ kind: fatal ? 'error' : 'warning', message, title: voiceCopy.liveError })
        },
        onSpeakingChange: speaking => {
          speakingRef.current = speaking
          levelStore.set(speaking ? 0.6 : 0)
          refreshStatus()
        },
        onModelBusy: working => {
          modelBusyRef.current = working
          refreshStatus()
        },
        onNeedsResume: setNeedsResume,
        onPausedChange: setPaused
      },
      ownerRef.current,
      { primed: latest.current.takePrimedAudio?.() ?? null, speakerBargeIn: speakerBargeInAllowed() }
    )

    sessionRef.current = session
    startingRef.current = false
    readyRef.current = false
    mutedRef.current = false
    setMuted(false)
    setInterruptible(typeof session.interrupt === 'function')
    setStatus('thinking')

    try {
      await session.start(latest.current.seedHistory())

      if (sessionRef.current !== session || startEpochRef.current !== epoch) {
        session.close()

        return
      }

      readyRef.current = true
      refreshStatus()
    } catch (error) {
      if (sessionRef.current === session) {
        sessionRef.current = null
      }

      session.close()

      // onClosed already cleaned up, notified and reported the failure for this start.
      if (startEpochRef.current !== epoch || closeHandled) {
        return
      }

      clearSessionFlags()

      if (!fatalErrorShown) {
        notifyError(startFailure(error, voiceCopy, liveCopy), voiceCopy.couldNotStartSession)
      }

      setStatus('idle')
      latest.current.onFatalError?.()
    }
  }, [
    clearSessionFlags,
    deliverOnce,
    end,
    engine,
    levelStore,
    liveCopy,
    refreshStatus,
    runDelegation,
    setDelegation,
    voiceCopy
  ])

  // Runs BEFORE the reply effect: a render that both switches chats and settles the new chat's
  // turn must drop ownership first, or that chat's reply would be delivered into this call.
  // Leaving the chat the call was serving ends its ownership of the turns it
  // submitted. A brand-new chat getting its first id is the same chat; whether
  // an accepted turn really landed there is the submit path's verdict (the
  // chat guard reports a turn admitted elsewhere as not accepted).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- previous-value tracker for chat-change edge, not an atom mirror
  useEffect(() => {
    // A fresh chat getting its first id is the same chat only when that id is
    // the one the gateway admitted the turn into (or its receipt is pending).
    const adoptsFreshChat = (previousId: null | string | undefined, nextId: null | string | undefined) => {
      if (previousId != null || (submittingRef.current === null && ownedTurnRef.current === null)) {
        return false
      }

      const admitted = admittedRef.current

      return !admitted || (nextId != null && admitted.has(nextId))
    }

    const previous = chatRef.current
    const next = { connectionId: ownerConnectionId, profile: ownerProfile, sessionId }
    chatRef.current = next

    const sameChat =
      previous.connectionId === next.connectionId &&
      previous.profile === next.profile &&
      (previous.sessionId === next.sessionId || adoptsFreshChat(previous.sessionId, next.sessionId))

    if (sameChat) {
      return
    }

    chatEpochRef.current += 1
    const session = sessionRef.current
    const delegationId = delegationRef.current
    const answered = delegationId !== null && ackedDelegationRef.current === delegationId
    ownedTurnRef.current = null
    ackedDelegationRef.current = null

    // An accepted call can no longer be answered from the chat it left; calls
    // still queued or submitting withdraw themselves on the epoch.
    if (session && delegationId && answered) {
      if (session.streamsReplies) {
        session.think(delegationId, NO_SPOKEN_RESULT)
      } else {
        deliverOnce(session, delegationId, CHAT_SWITCHED_RESULT)
      }

      setDelegation(null)
      refreshStatus()
    }
  }, [deliverOnce, ownerConnectionId, ownerProfile, refreshStatus, sessionId, setDelegation])

  // Drive the reply back into the voice. A streaming transport gets commentary
  // as Hermes writes it (sentence-chunked); either kind gets quiet tool progress
  // as thinking appends, and the delegation clears when the turn settles.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- turn-coordination refs (delegation id / spoken cursor), not atom mirrors
  useEffect(() => {
    const session = sessionRef.current
    const delegationId = delegationRef.current

    if (!session || !delegationId) {
      return undefined
    }

    const streams = session.streamsReplies

    const finish = () => {
      setDelegation(null)
      refreshStatus()
    }

    const announceTool = () => {
      const tool = latest.current.activeToolLabel?.() ?? null

      if (tool && tool !== lastToolLabelRef.current) {
        lastToolLabelRef.current = tool
        session.think(delegationId, `Hermes is working: ${tool}. Not done yet.`)
      }
    }

    // Append only completed sentences while streaming; the tail lands on settle.
    const speakCompletedSentences = (spoken: string) => {
      const boundary = spoken.lastIndexOf('. ', spoken.length - 2)
      const cut = boundary > spokenLengthRef.current ? boundary + 1 : spokenLengthRef.current

      if (cut > spokenLengthRef.current) {
        session.speak(delegationId, spoken.slice(spokenLengthRef.current, cut))
        spokenLengthRef.current = cut
      }
    }

    const handleReply = (response: PendingVoiceResponse) => {
      turnObservedRef.current = true

      if (spokenResponseIdRef.current !== response.id) {
        spokenResponseIdRef.current = response.id
        spokenLengthRef.current = 0
      }

      const spoken = sanitizeTextForSpeech(response.text)
      replyTextRef.current = spoken

      if (response.pending || busyRef.current) {
        if (streams) {
          speakCompletedSentences(spoken)
        }

        return
      }

      if (!streams) {
        deliverOnce(session, delegationId, spoken || NO_SPOKEN_RESULT)
      } else if (spoken.length > spokenLengthRef.current) {
        session.speak(delegationId, spoken.slice(spokenLengthRef.current))
        spokenLengthRef.current = spoken.length
      }

      latest.current.consumePendingResponse()
      finish()
    }

    // Turn settled without a speakable reply (tool-only, error, interrupted).
    const settleWithoutReply = () => {
      if (!streams) {
        deliverOnce(session, delegationId, replyTextRef.current || NO_SPOKEN_RESULT)
      } else if (spokenLengthRef.current === 0) {
        session.think(delegationId, NO_SPOKEN_RESULT)
      }

      finish()
    }

    const tick = () => {
      if (sessionRef.current !== session || delegationRef.current !== delegationId) {
        return
      }

      if (busyRef.current) {
        turnObservedRef.current = true
      }

      announceTool()

      if (!streams && Date.now() - submittedAtRef.current > DELEGATION_TIMEOUT_MS) {
        deliverOnce(session, delegationId, DELEGATION_TIMEOUT_RESULT)
        finish()

        return
      }

      // Nothing is read as this call's reply before its own turn is accepted:
      // until then pendingResponse can still be the cancelled turn's, and a
      // non-streaming result is a text turn after the ack of the call it answers.
      if (ackedDelegationRef.current !== delegationId) {
        return
      }

      const response = latest.current.pendingResponse()

      if (response) {
        handleReply(response)

        return
      }

      // The submit ack lags: give the turn time to be seen running before
      // reading "idle and no reply" as a finished turn.
      if (
        !busyRef.current &&
        (turnObservedRef.current || Date.now() - submittedAtRef.current > SUBMIT_SETTLE_GRACE_MS)
      ) {
        settleWithoutReply()
      }
    }

    const timer = window.setInterval(tick, 200)
    tick()

    return () => window.clearInterval(timer)
  }, [activeDelegation, busy, deliverOnce, refreshStatus, setDelegation, status])

  const toggleMute = useCallback(() => {
    const next = !mutedRef.current
    mutedRef.current = next
    setMuted(next)

    try {
      sessionRef.current?.setMuted(next)
    } catch {
      // Best-effort on a broken socket; the local mute state still applies.
    }
  }, [])

  /** No explicit turn boundary in full duplex: GPT-Live gets a nudge to answer now, Gemini Live the end of the mic stream. */
  const stopTurn = useCallback(() => {
    // Nothing is being heard while audio is paused: ending the mic stream would
    // send an empty turn boundary.
    if (!paused && !needsResume) {
      try {
        sessionRef.current?.stopTurn()
      } catch {
        // The transport already flushed locally; a dead socket must not throw out of the click handler.
      }
    }
  }, [needsResume, paused])

  /** Manual Interrupt of a reply being spoken (Gemini Live only; see `interruptible`). */
  const interrupt = useCallback(() => {
    sessionRef.current?.interrupt?.()
  }, [])

  /** Runs inside the tap: the browser only restarts audio from a user gesture. */
  const resume = useCallback(() => {
    sessionRef.current?.resume()
  }, [])

  // The setting can change mid-conversation; the transport re-reads it live.
  useEffect(
    () => $speakerBargeIn.listen(value => sessionRef.current?.setSpeakerBargeIn?.(speakerBargeInAllowed(value))),
    []
  )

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

  return {
    end,
    interrupt: interruptible ? interrupt : undefined,
    levelStore,
    muted,
    needsResume,
    paused,
    resume,
    start,
    status,
    stopTurn,
    toggleMute
  }
}

import type { PersistedTurn } from '@hermes/shared'
import type { QueryClient } from '@tanstack/react-query'
import { type MutableRefObject, useCallback, useEffect, useRef } from 'react'

import { translateNow } from '@/i18n'
import {
  appendAssistantTextPart,
  appendReasoningPart,
  assistantTextPart,
  type ChatMessage,
  type ChatMessagePart,
  chatMessageText,
  completeOpenTimelineParts,
  type GatewayEventPayload,
  hasUnresolvedToolCall,
  hiddenTurnMark,
  isRedeliveredToolEvent,
  isTurnPrompt,
  mergeFinalAssistantText,
  normalizeWs,
  partsText,
  queuedPromptAwaitsNextTurn,
  reasoningPart,
  renderMediaTags,
  sealOpenToolParts,
  toolEventOwnerMessageId,
  upsertToolPart,
  withStringText
} from '@/lib/chat-messages'
import type { ErrorSurface } from '@/lib/error-surface'
import {
  dedupeGeneratedImageEchoesInParts,
  generatedImageEchoSources,
  stripGeneratedImageEchoes
} from '@/lib/generated-images'
import { scheduleStreamWork } from '@/lib/stream-work-clock'
import { anySttLeaseActive } from '@/lib/stt-lease'
import { isTodoToolName, nextTodosFromToolEvent, parseTodoRevision } from '@/lib/todos'
import { anyTtsLeaseActive } from '@/lib/tts-lease'
import { turnDoneNotificationBody } from '@/lib/turn-done-notification-body'
import type { ScopedServerRequest } from '@/store/gateway'
import { dispatchNativeNotification } from '@/store/native-notifications'
import {
  DISK_FULL_NOTIFICATION_TTL_MS,
  diskFullNotificationKey,
  isDiskFullErrorMessage,
  notifyError
} from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { runtimeSessionOwner } from '@/store/session-states'
import { broadcastSessionsChanged } from '@/store/session-sync'
import { registerStreamDeltaFlush } from '@/store/stream-delta-flush'
import { pruneDelegateFallbackSubagents, upsertSubagent } from '@/store/subagents'
import { $todosBySession, setSessionTodos } from '@/store/todos'
import { broadcastTranscriptChanged } from '@/store/transcript-sync'
import { $voicePlayback } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import { $voiceStreamPaintOwners } from '@/store/voice-stream-paint'

import type { ClientSessionState } from '../../../types'
import { retireStop } from '../use-prompt-actions/stop-turn'
import { noteTurnSettled } from '../use-session-actions/settled-turns'

import {
  collapseDuplicateFinalAfterToolInterim,
  collapseDuplicateFinalOntoIdenticalInterim,
  type DuplicateFinalCollapse,
  identicalInterimSiblingIndex
} from './collapse-duplicate-final'
import { terminalCompletionState } from './completion-terminal-state'
import { useGatewayEventHandler } from './gateway-event'
import { handleServerRequest as dispatchServerRequest } from './gateway-event/server-requests'
import { bindReceiptUserRows, hasMissingReceiptUserRow } from './receipt-user-rows'
import { currentResponseParts, mergeCurrentResponseText } from './response-parts'
import { admitSegmentDelta, admitSegmentSeal, type SegmentCursor, type SegmentStamp } from './segment-identity'
import { completionErrorText, delegateTaskPayloads, isContentPolicyRefusal, streamFlushFloor } from './utils'

function shouldHydrateCompletedTurn({
  adoptedRunningTurn,
  completionError,
  deferredBatchPrompt,
  finalText,
  hasInlineError,
  localVisibleText,
  messages,
  pendingBranchGroup,
  persistedTurn,
  sawAssistantPayload,
  unresolvedUserTail
}: {
  adoptedRunningTurn: boolean
  completionError: string | null | undefined
  deferredBatchPrompt?: boolean
  finalText: string
  hasInlineError: boolean
  localVisibleText: string
  messages: readonly ChatMessage[]
  pendingBranchGroup: string | null
  persistedTurn?: PersistedTurn | null
  sawAssistantPayload: boolean
  unresolvedUserTail: boolean
}): boolean {
  return (
    !completionError &&
    !hasInlineError &&
    (!unresolvedUserTail || !finalText) &&
    !(localVisibleText && !finalText) &&
    // A deferred combined batch must always re-read stored history: the live
    // bubbles cover only the sends already on screen, never the whole joined
    // prompt, so binding the batch's single stored row cannot substitute.
    (deferredBatchPrompt === true ||
      adoptedRunningTurn ||
      !sawAssistantPayload ||
      (!pendingBranchGroup && hasMissingReceiptUserRow(messages, persistedTurn)))
  )
}

// When a turn goes live (message.start) but the backend dies before producing
// ANY assistant payload, no message.complete ever arrives and the gateway may
// stop heartbeating entirely. The existing 15s pre-start grace gate only covers
// turns that never went live; once turnLive=true, a dead backend leaves the
// spinner pinned until the 5-min session watchdog fires. This constant bounds
// that wait: if a live turn has produced nothing for this long, force-settle.
export const NO_PAYLOAD_WATCHDOG_MS = 60_000

interface MessageStreamOptions {
  activeGatewayProfile?: string
  activeSessionIdRef: MutableRefObject<string | null>
  hydrateFromStoredSession: (
    attempts?: number,
    storedSessionId?: string | null,
    runtimeSessionId?: string | null
  ) => Promise<void>
  queryClient: QueryClient
  refreshHermesConfig: () => Promise<void>
  refreshSessions: () => Promise<void>
  sessionStateByRuntimeIdRef: MutableRefObject<Map<string, ClientSessionState>>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null,
    liveDelta?: boolean
  ) => ClientSessionState
}

interface QueuedStreamDelta {
  occurredAt: number
  /** Segment offset of `text`'s first code unit, when the frame was stamped. */
  offset?: number
  text: string
  type: 'assistant' | 'reasoning'
}

// Date.now() alone can collide when an interim seal and the next segment's
// first delta land in the same millisecond — the new segment would then find
// the sealed bubble by id and append into it instead of starting fresh.
let streamMessageSeq = 0

function continuesInterim(finalText: string, existingText: string) {
  return Boolean(
    finalText && existingText &&
    (finalText.startsWith(existingText) || existingText.startsWith(finalText) || hasHighTextOverlap(finalText, existingText))
  )
}

function lastTurnPrompt(state: ClientSessionState, sessionId: string) {
  const responding = state.streamId || state.heartbeatSettledStreamId || state.sawAssistantPayload || state.interimBoundaryPending
  return state.messages.findLastIndex(
    message => isTurnPrompt(message) && !(responding && message.id === `user-queued-${sessionId}`)
  )
}

function fullerDetail(previous: string | undefined, incoming: string) {
  return previous && previous.length > incoming.length ? previous : incoming
}

// A start owns one failure slot, even when a redirect or next-turn prompt
// is painted below it. A fresh foreground submit can precede the next start.
function failureTarget(state: ClientSessionState) {
  const active = state.streamId ?? state.heartbeatSettledStreamId ?? state.failedTurnMessageId
  if (active && state.messages.some(m => m.id === active)) {
    return active
  }
  if (state.interimBoundaryPending) {
    return state.messages.findLast(m => m.role === 'assistant' && m.interim && !m.hidden)?.id
  }
  return null
}

const nextStreamMessageId = (prefix: string) => `${prefix}-${Date.now()}-${++streamMessageSeq}`

function streamMessageIndex(messages: readonly ChatMessage[], streamId: string): number {
  // Live output almost always owns the tail; late tool events may own a sealed row.
  const tailIndex = messages.length - 1

  return tailIndex >= 0 && messages[tailIndex].id === streamId
    ? tailIndex
    : messages.findIndex(message => message.id === streamId)
}

/**
 * A sealed stream can lose a few characters while the authoritative final
 * remains the same reply. Limit the tolerated edit distance so a separate
 * assistant segment cannot replace a merely similar interim.
 */
function hasHighTextOverlap(left: string, right: string): boolean {
  const maxLength = Math.max(left.length, right.length)

  if (maxLength < 160) {
    return false
  }

  const maxEdits = Math.max(1, Math.min(32, Math.floor(maxLength * 0.02)))

  if (Math.abs(left.length - right.length) > maxEdits) {
    return false
  }

  const [shorter, longer] = left.length < right.length ? [left, right] : [right, left]

  let previous = Array.from({ length: shorter.length + 1 }, (_, index) =>
    index <= maxEdits ? index : Number.POSITIVE_INFINITY
  )

  let current = new Array<number>(shorter.length + 1).fill(Number.POSITIVE_INFINITY)

  for (let longerIndex = 1; longerIndex <= longer.length; longerIndex += 1) {
    const start = Math.max(1, longerIndex - maxEdits)
    const end = Math.min(shorter.length, longerIndex + maxEdits)
    current.fill(Number.POSITIVE_INFINITY, start, end + 1)
    current[start - 1] = start === 1 ? longerIndex : Number.POSITIVE_INFINITY

    let rowMinimum = Number.POSITIVE_INFINITY

    for (let shorterIndex = start; shorterIndex <= end; shorterIndex += 1) {
      current[shorterIndex] = Math.min(
        previous[shorterIndex] + 1,
        current[shorterIndex - 1] + 1,
        previous[shorterIndex - 1] + Number(longer[longerIndex - 1] !== shorter[shorterIndex - 1])
      )
      rowMinimum = Math.min(rowMinimum, current[shorterIndex])
    }

    if (rowMinimum > maxEdits) {
      return false
    }

    const nextPrevious = current
    current = previous
    previous = nextPrevious
  }

  return previous[shorter.length] <= maxEdits
}

/** The (connection, profile) a settled turn belongs to — its own owner when the
 *  roster knows one, else the window's backend — so its alerts are scoped to
 *  the disk that actually holds it. */
function settledTurnBackend(sessionId: string): { connectionId: null | string; profile: null | string } {
  const owner = runtimeSessionOwner(sessionId)
  const ownerConnectionId = owner && typeof owner === 'object' ? owner.connectionId : null
  const ownerProfile = owner && typeof owner === 'object' ? owner.profile : owner

  return {
    connectionId: ownerConnectionId ?? $connection.get()?.connectionId ?? null,
    profile: ownerProfile ?? $activeGatewayProfile.get()
  }
}

interface SettledTurnAnnouncement {
  connectionId: null | string
  failure?: { error: string; partial: boolean; surface?: ErrorSurface | null }
  failureReason?: string
  profile: null | string
  sessionId: string
  status?: string
  text: string
}

/** What a settled turn tells the user outside the window. A failed turn gets
 *  its error alert — coalesced per backend for a full disk, since 24 failing
 *  subagents all describe one disk — and never a "Hermes finished". A healthy
 *  turn keeps the completion alert. A persistence / mid-turn disk-full failure
 *  lands here as a terminal frame, not a rejected prompt.submit, so its toast
 *  lives here too: a full disk never looks like a silent no-reply. */
function announceSettledTurn({
  connectionId,
  failure,
  failureReason,
  profile,
  sessionId,
  status,
  text
}: SettledTurnAnnouncement): void {
  const completionFailure = completionErrorText(renderMediaTags(text).trim(), status)
  const failureSignal = (failure?.error || (failure ? text : '') || completionFailure || '').trim()
  // The gateway's structured descriptor names the disk even when the sentence it
  // carries is localized or opaque (a raw errno from the host's own locale), where
  // the English text heuristic sees nothing.
  const diskFull =
    failure?.surface?.code === 'disk_full' || (Boolean(failureSignal) && isDiskFullErrorMessage(failureSignal))
  const diskFullKey = diskFullNotificationKey(connectionId, profile)

  if (diskFull) {
    notifyError(new Error(failureSignal || 'disk_full'), translateNow('notifications.errors.diskFull'), {
      id: diskFullKey
    })
  }

  if (failure || completionFailure || isContentPolicyRefusal(failure, failureReason)) {
    if (failureSignal) {
      dispatchNativeNotification({
        body: diskFull ? translateNow('notifications.errors.diskFull') : failureSignal,
        ...(diskFull ? { coalesceKey: diskFullKey, coalesceTtlMs: DISK_FULL_NOTIFICATION_TTL_MS } : {}),
        kind: 'turnError',
        sessionId,
        title: translateNow('notifications.native.turnErrorTitle')
      })
    }

    return
  }

  dispatchNativeNotification({
    body: turnDoneNotificationBody(text, translateNow('notifications.native.turnDoneBody')),
    kind: 'turnDone',
    sessionId,
    title: translateNow('notifications.native.turnDoneTitle')
  })
}

export function useMessageStream({
  activeGatewayProfile = 'default',
  activeSessionIdRef,
  hydrateFromStoredSession,
  queryClient,
  refreshHermesConfig,
  refreshSessions,
  sessionStateByRuntimeIdRef,
  updateSessionState
}: MessageStreamOptions) {
  const sessionInterrupted = useCallback(
    (sessionId: string) => sessionStateByRuntimeIdRef.current.get(sessionId)?.interrupted ?? false,
    [sessionStateByRuntimeIdRef]
  )

  // Patch the in-flight assistant message (or seed it). Centralises the
  // streamId/groupId bookkeeping every event callback would otherwise repeat.
  const mutateStream = useCallback(
    (
      sessionId: string,
      transform: (parts: ChatMessagePart[], message: ChatMessage) => ChatMessagePart[],
      seed: () => ChatMessagePart[],
      opts: {
        pending?: (message: ChatMessage) => boolean
        // Resolve the message an event should mutate by payload identity
        // rather than by the current stream position. A late `tool.complete`
        // that crosses an interim/settle boundary must attach to the bubble
        // that still owns the call, wherever that bubble now sits.
        eventTarget?: (state: ClientSessionState) => string | null
        // True when the event is a copy of something already applied, so
        // the state stays exactly as it is.
        skip?: (state: ClientSessionState) => boolean
      } = {},
      occurredAt = Date.now() / 1000
    ) => {
      const apply = () => {
        updateSessionState(
          sessionId,
          state => {
            // After a stop, drop any late deltas / tool events for the
            // cancelled turn so they don't keep growing the (now finalized)
            // assistant bubble or, worse, seed a brand-new bubble that
            // appears to belong to the next user message.
            if (state.interrupted || opts.skip?.(state)) {
              return state
            }

            const reconciledId = opts.eventTarget?.(state) ?? null
            const streamId = reconciledId ?? state.streamId ?? nextStreamMessageId('assistant-stream')
            // The event landed on a bubble that is NOT the live stream (sealed
            // by interim commentary, a mid-turn user message, or turn settle).
            // It is a patch to history: the bubble keeps its own pending bit
            // and the turn's stream bookkeeping is neither consulted nor changed.
            const patchesSealedBubble = reconciledId !== null && reconciledId !== state.streamId
            const groupId = state.pendingBranchGroup ?? undefined
            const prev = state.messages
            let nextMessages: ChatMessage[]

            // Copy the transcript once and patch only the owning row.
            const streamIndex = streamMessageIndex(prev, streamId)

            if (streamIndex === -1) {
              nextMessages = [
                ...prev,
                {
                  id: streamId,
                  role: 'assistant',
                  parts: seed(),
                  timestamp: occurredAt,
                  pending: true,
                  branchGroupId: groupId,
                  ...hiddenTurnMark(state, prev)
                }
              ]
            } else {
              const message = prev[streamIndex]
              const parts = transform(message.parts, message)
              const patched = { ...message, parts }

              // A bubble a steer sealed stays pending only while its own tools run.
              const pending = patchesSealedBubble
                ? Boolean(message.pending) && hasUnresolvedToolCall(patched)
                : opts.pending
                  ? opts.pending(message)
                  : true

              // A no-op event (e.g. a reasoning replace that lands after answer
              // text) must not publish a fresh transcript: the live view path
              // compares rows by reference, so a new wrapper would repaint.
              const turnUnchanged =
                patchesSealedBubble ||
                (state.streamId === streamId && state.sawAssistantPayload && !state.awaitingResponse)

              if (parts === message.parts && pending === Boolean(message.pending) && turnUnchanged) {
                return state
              }

              nextMessages = prev.slice()
              nextMessages[streamIndex] = { ...patched, pending }
            }

            if (patchesSealedBubble) {
              // Later deltas must not append into the bubble the late event
              // just updated, and a late event from an earlier phase must not
              // clear the wait state of the turn now in flight.
              return { ...state, messages: nextMessages }
            }

            return {
              ...state,
              messages: nextMessages,
              streamId,
              sawAssistantPayload: true,
              awaitingResponse: false
            }
          },
          undefined,
          true
        )
      }

      apply()
    },
    [updateSessionState]
  )

  // Turn-complete triggers a full sidebar refresh (recents + cron + messaging
  // REST fan-out, each scanning profile state.dbs server-side) plus a
  // cross-window broadcast that makes every other window do the same. Parallel
  // tiles / multi-window finishing near-simultaneously used to multiply that.
  // Coalesce completions into one trailing refresh per burst — a ~300ms title
  // lag is invisible; the redundant aggregator scans are not.
  const sessionsRefreshTimerRef = useRef<null | number>(null)

  const scheduleSessionsRefresh = useCallback(() => {
    if (sessionsRefreshTimerRef.current !== null) {
      return
    }

    const run = () => {
      sessionsRefreshTimerRef.current = null
      void refreshSessions().catch(() => undefined)
      // Sync freshly-titled rows to other windows (e.g. main, when the turn
      // ran in the pop-out).
      broadcastSessionsChanged()
    }

    if (typeof window === 'undefined') {
      run()

      return
    }

    sessionsRefreshTimerRef.current = window.setTimeout(run, 300)
  }, [refreshSessions])

  useEffect(
    () => () => {
      if (sessionsRefreshTimerRef.current !== null && typeof window !== 'undefined') {
        window.clearTimeout(sessionsRefreshTimerRef.current)
        sessionsRefreshTimerRef.current = null
      }
    },
    []
  )

  const queuedDeltasRef = useRef<Map<string, QueuedStreamDelta[]>>(new Map())
  const flushHandleRef = useRef<(() => void) | null>(null)
  const lastFlushAtRef = useRef<number>(0)
  // What the previous flush cost on the main thread — drives the adaptive
  // flush floor in scheduleDeltaFlush so multi-stream load yields to input.
  const lastFlushCostRef = useRef<number>(0)
  // The pending commit-cost measurement rAF, so a newer flush (or unmount)
  // can cancel it instead of letting parked callbacks pile up while hidden.
  const measureRafRef = useRef<number | null>(null)
  const nativeSubagentSessionsRef = useRef<Set<string>>(new Set())
  // Turns that auto-compacted: skip post-turn hydrate so live scrollback survives.
  const compactedTurnRef = useRef<Set<string>>(new Set())
  // Per session: how far the live turn's stamped reply has been applied, so a
  // re-sent delta or seal upserts instead of painting a second copy.
  const segmentCursorsRef = useRef<Map<string, SegmentCursor>>(new Map())
  // Last session we applied a session.info cwd for — lets us tell an agent
  // relocating the SAME session (follow it) from a session switch (don't yank).
  const lastCwdInfoSessionRef = useRef<null | string>(null)

  const flushQueuedDeltas = useCallback(
    (sessionId?: string) => {
      const queue = queuedDeltasRef.current
      const ids = sessionId ? [sessionId] : [...queue.keys()]

      for (const id of ids) {
        const queued = queue.get(id)

        if (!queued) {
          continue
        }

        queue.delete(id)

        const applyQueued = (parts: ChatMessagePart[]) =>
          queued.reduce(
            (next, delta) =>
              delta.type === 'assistant'
                ? dedupeGeneratedImageEchoesInParts(
                    appendAssistantTextPart(next, delta.text, delta.occurredAt, delta.offset)
                  )
                : appendReasoningPart(next, delta.text, delta.occurredAt),
            parts
          )

        mutateStream(id, applyQueued, () => applyQueued([]), {}, queued[0]?.occurredAt)
      }
    },
    [mutateStream]
  )

  // Turn-boundary orphan drop (#119543): discard queued bytes without
  // painting them. Used when a new turn starts while no turn is live — the
  // queue can only hold stragglers of the superseded attempt then.
  const dropQueuedDeltas = useCallback((sessionId?: string) => {
    const queue = queuedDeltasRef.current

    if (sessionId) {
      queue.delete(sessionId)

      return
    }

    queue.clear()
  }, [])

  const scheduleDeltaFlush = useCallback(() => {
    if (typeof window === 'undefined') {
      flushQueuedDeltas()

      return
    }

    // Enforce a floor on the gap between two flushes. Without it, an LLM
    // emitting tokens slower than the rAF cadence (~30-80 tok/sec is typical)
    // forces one React commit + Streamdown re-parse per token, and the
    // last-block markdown re-parse cost is roughly linear in current block
    // length. With this floor, slower streams still coalesce ~2 tokens per
    // commit and the synthetic harness shows longtask counts drop from ~5/5s
    // to ~1/5s on big sessions (see scripts/profile-typing-lag.md).
    //
    // ADAPTIVE: the floor scales with what the last flush actually cost.
    // With several sessions streaming at once (split tiles), one flush carries
    // every stream's commit + markdown re-parse; when that work approaches or
    // exceeds the 40ms base floor, back-to-back flushes leave the main
    // thread no idle frames and every interaction (typing, resize, hover)
    // stutters even though no render is wasted. Yielding 3x the measured cost
    // keeps the thread ~75% idle for input at any load: cheap flushes stay at
    // 25fps of text growth, expensive multi-stream flushes degrade text fps
    // instead of interactivity — capped so text never updates slower than 4/s.
    // The cost has to include the deferred view-sync frame where the commit
    // actually happens; see runFlush below.
    const sinceLast = performance.now() - lastFlushAtRef.current
    const hidden = typeof document !== 'undefined' && document.visibilityState !== 'visible'

    // Any voice consumer reads the transcript off-screen; never slow its feed.
    const voiceBusy =
      $autoSpeakReplies.get() ||
      $voicePlayback.get().status !== 'idle' ||
      $voiceStreamPaintOwners.get() > 0 ||
      anySttLeaseActive() ||
      anyTtsLeaseActive()

    const adaptiveFloor = streamFlushFloor(lastFlushCostRef.current, hidden, voiceBusy)

    if (flushHandleRef.current !== null && sinceLast < adaptiveFloor) {
      return
    }

    const runFlush = () => {
      flushHandleRef.current = null
      const startedAt = performance.now()
      lastFlushAtRef.current = startedAt
      flushQueuedDeltas()
      // The store write above is only the cheap half of a flush. While a
      // session streams, syncSessionStateToView defers the $messages publish
      // (and with it the React commit + Streamdown re-parse the floor is meant
      // to account for) to its own rAF inside updateSessionState, which runs
      // after this timer task. Stopping the clock here pins lastFlushCostRef
      // near zero and collapses the adaptive floor to its base no matter the load.
      // Our rAF is registered after the view-sync one, so it runs in the same
      // frame right after that commit; its timestamp marks frame start, so
      // (now - frameStart) counts only work done inside the frame, not the
      // vsync wait. A hidden renderer never fires rAF, so the write cost
      // stays as the fallback.
      const writeCost = performance.now() - startedAt
      lastFlushCostRef.current = writeCost

      // At most one measurement rAF may be pending: only the newest flush's
      // measurement matters (the guard below discards stale frames), and a
      // hidden renderer parks rAF callbacks — without cancellation a long
      // hidden stream at the floor would accumulate thousands of parked
      // closures that all fire in the first frame on refocus.
      if (measureRafRef.current !== null) {
        window.cancelAnimationFrame(measureRafRef.current)
      }

      measureRafRef.current = window.requestAnimationFrame(frameStart => {
        measureRafRef.current = null

        // A newer flush already started; its own measurement wins.
        if (lastFlushAtRef.current !== startedAt) {
          return
        }

        lastFlushCostRef.current = writeCost + Math.max(0, performance.now() - frameStart)
      })
    }

    // Incoming deltas can drain overdue work; the native deadline fallback
    // also commits a quiet tail without enabling hidden-window painting.
    if (flushHandleRef.current !== null) {
      flushHandleRef.current()
      runFlush()

      return
    }

    flushHandleRef.current = scheduleStreamWork(runFlush, Math.max(0, adaptiveFloor - sinceLast))
  }, [flushQueuedDeltas])

  const queueDelta = useCallback(
    (
      sessionId: string,
      key: 'assistant' | 'reasoning',
      delta: string,
      occurredAt = Date.now() / 1000,
      offset?: number
    ) => {
      if (!delta) {
        return
      }

      const queued = queuedDeltasRef.current.get(sessionId) ?? []
      const tail = queued.at(-1)
      // Only a contiguous chunk joins the queued one, so each entry keeps one offset.
      const contiguous = tail?.offset === undefined ? offset === undefined : offset === tail.offset + tail.text.length

      if (tail?.type === key && contiguous) {
        tail.text += delta
      } else {
        queued.push({ occurredAt, offset, text: delta, type: key })
      }

      queuedDeltasRef.current.set(sessionId, queued)
      scheduleDeltaFlush()
    },
    [scheduleDeltaFlush]
  )

  useEffect(
    () => () => {
      if (flushHandleRef.current !== null && typeof window !== 'undefined') {
        flushHandleRef.current()
      }

      flushHandleRef.current = null

      if (measureRafRef.current !== null && typeof window !== 'undefined') {
        window.cancelAnimationFrame(measureRafRef.current)
      }

      measureRafRef.current = null
      flushQueuedDeltas()
    },
    [flushQueuedDeltas]
  )

  // A steer seals the live bubble from outside this hook; it flushes our buffer first.
  useEffect(() => registerStreamDeltaFlush(sessionId => flushQueuedDeltas(sessionId)), [flushQueuedDeltas])

  // Page Visibility does not report every Windows/Linux focus transition.
  // Flush queued deltas on both signals so returning to a chat cannot leave a
  // completed chunk waiting for the next throttled timer.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- timer-handle clear inside effect, not an atom mirror
  useEffect(() => {
    const flushPendingDeltas = () => {
      if (flushHandleRef.current !== null) {
        flushHandleRef.current()
        flushHandleRef.current = null
      }

      flushQueuedDeltas()
    }

    const flushWhenVisible = () => {
      if (document.visibilityState === 'visible') {
        flushPendingDeltas()
      }
    }

    document.addEventListener('visibilitychange', flushWhenVisible)
    window.addEventListener('focus', flushPendingDeltas)

    return () => {
      document.removeEventListener('visibilitychange', flushWhenVisible)
      window.removeEventListener('focus', flushPendingDeltas)
    }
  }, [flushQueuedDeltas])

  const appendAssistantDelta = useCallback(
    (sessionId: string, delta: string, occurredAt?: number, stamp?: null | SegmentStamp) => {
      if (!delta) {
        return
      }

      let offset: number | undefined

      if (stamp) {
        const admitted = admitSegmentDelta(segmentCursorsRef.current.get(sessionId), stamp, delta)
        segmentCursorsRef.current.set(sessionId, admitted.cursor)
        // Admission trims only an already-applied head, so the rest starts that much later.
        offset = stamp.offset === undefined ? undefined : stamp.offset + delta.length - admitted.text.length
        delta = admitted.text
      }

      queueDelta(sessionId, 'assistant', delta, occurredAt, offset)
    },
    [queueDelta]
  )

  const appendReasoningDelta = useCallback(
    (sessionId: string, delta: string, replace = false, occurredAt = Date.now() / 1000) => {
      if (!delta) {
        return
      }

      if (!replace) {
        queueDelta(sessionId, 'reasoning', delta, occurredAt)

        return
      }

      flushQueuedDeltas(sessionId)

      mutateStream(
        sessionId,
        (parts, message) => {
          if (replace && chatMessageText(message).trim()) {
            return parts
          }

          if (replace) {
            return [...parts.filter(part => part.type !== 'reasoning'), reasoningPart(delta, occurredAt)]
          }

          return appendReasoningPart(parts, delta, occurredAt)
        },
        () => [reasoningPart(delta, occurredAt)],
        {},
        occurredAt
      )
    },
    [flushQueuedDeltas, mutateStream, queueDelta]
  )

  const upsertToolCall = useCallback(
    (
      sessionId: string,
      payload: GatewayEventPayload | undefined,
      phase: 'running' | 'complete',
      sourceEventType?: string,
      occurredAt = Date.now() / 1000
    ) => {
      // Text deltas flush on a timer but tool events apply now; flush first so
      // a tool part can't jump ahead of the text that preceded it.
      flushQueuedDeltas(sessionId)

      // Status-store projections (todo mirror, delegate subagent upserts)
      // bypass the interrupted gate below — they retire rows, they don't
      // repaint the sealed bubble. Only the assistant bubble stays sealed
      // after a Stop (mutateStream drops late writes on its own). Background
      // work outlives the turn, so completions must still retire status rows
      // (#81114).
      // The composer status stack owns todo display now (no inline panel) —
      // mirror every todo state the tool reports into its session store.
      if (payload && isTodoToolName(payload.name)) {
        const todos = nextTodosFromToolEvent($todosBySession.get()[sessionId] ?? [], payload)

        if (todos) {
          setSessionTodos(sessionId, todos, parseTodoRevision(payload))
        }
      }

      if (!nativeSubagentSessionsRef.current.has(sessionId)) {
        const updates = delegateTaskPayloads(payload, phase, sourceEventType, toolId =>
          pruneDelegateFallbackSubagents(sessionId, toolId)
        )

        for (const subagentPayload of updates) {
          upsertSubagent(
            sessionId,
            subagentPayload,
            true,
            phase === 'complete' ? 'delegate.complete' : 'delegate.running'
          )
        }
      }

      if (sessionInterrupted(sessionId)) {
        return
      }

      mutateStream(
        sessionId,
        parts => dedupeGeneratedImageEchoesInParts(upsertToolPart(parts, payload, phase, occurredAt)),
        () => upsertToolPart([], payload, phase, occurredAt),
        {
          pending: m => phase !== 'complete' || (m.pending ?? false),
          // A tool event belongs to the bubble that owns the call, not to
          // whatever is streaming now. Long tools (browser scrapes run
          // minutes) outlive the boundary that seals their bubble (interim
          // commentary, a message typed mid-turn, turn settle): without this
          // lookup a completion seeds a new bubble with a duplicate row while
          // the sealed one keeps reading "Result unavailable", and a running
          // event for the same id seeds a second live row with its own timer
          // under the user's message (#113035). Both phases route by id, but
          // a running-phase event only re-arms a sealed-no-result part on a
          // still-in-flight owner — a settled prior turn's sealed part is
          // history, so a new turn reusing the id seeds its own row instead
          // of clobbering the prior turn's command. With no turn live, a start
          // carrying a sealed row's exact arguments is a late copy of that call.
          eventTarget: state =>
            toolEventOwnerMessageId(state.messages, payload, phase, state.turnLive, state.turnAnchorId),
          // A copy of a call this turn already finished (re-delivered start or
          // completion) would otherwise draw that call a second time. A queued
          // prompt row is passed over only until its own turn starts; from then
          // on it is that turn's boundary.
          skip: state =>
            isRedeliveredToolEvent(state.messages, payload, phase, {
              queuedIsNextTurn: queuedPromptAwaitsNextTurn(state.messages),
              turnAnchorId: state.turnAnchorId
            })
        },
        occurredAt
      )
    },
    [flushQueuedDeltas, mutateStream, sessionInterrupted]
  )

  const finalizeInterimAssistantMessage = useCallback(
    (sessionId: string, text: string, occurredAt = Date.now() / 1000, stamp?: null | SegmentStamp) => {
      if (stamp) {
        const admitted = admitSegmentSeal(segmentCursorsRef.current.get(sessionId), stamp)
        segmentCursorsRef.current.set(sessionId, admitted.cursor)

        // A copy of a seal this turn already applied: its bubble is on screen.
        if (!admitted.fresh) {
          return
        }
      }

      updateSessionState(sessionId, state => {
        if (state.interrupted) {
          return state
        }

        const authoritativeText = renderMediaTags(text).trim()

        if (!authoritativeText) {
          return state
        }

        const streamId = state.streamId

        const replaceTextPart = (shown: ChatMessagePart[]) => {
          // The row being sealed may have been put in the store by something other than this stream.
          const parts = withStringText(shown)
          const visibleText = stripGeneratedImageEchoes(authoritativeText, generatedImageEchoSources(parts)).trim()

          // A later response can share this bubble after a suppressed interim.
          // A seal arriving after its tools, without any newer text, still
          // confirms the pre-tool response (legacy/delayed seal ordering).
          const hasNewResponse = currentResponseParts(parts).some(
            part => (part.type === 'text' || part.type === 'reasoning') && part.text.trim()
          )

          return hasNewResponse
            ? mergeCurrentResponseText(parts, visibleText, occurredAt)
            : mergeFinalAssistantText(parts, visibleText, occurredAt)
        }

        let nextMessages = state.messages

        if (streamId && nextMessages.some(m => m.id === streamId)) {
          // Seal the streaming bubble in place, marked interim so it renders
          // without an action footer (see ChatMessage.interim).
          nextMessages = nextMessages.map(m =>
            m.id === streamId
              ? {
                  ...m,
                  parts: completeOpenTimelineParts(replaceTextPart(m.parts), occurredAt),
                  completedAt: occurredAt,
                  pending: false,
                  interim: true
                }
              : m
          )
        } else {
          // No streaming bubble. Usually a duplicate delivery of the interim
          // that just sealed the stream (two sockets, one backend — #120005
          // family): the first copy sealed the bubble and cleared streamId,
          // so the second copy lands here. Appending would paint the same
          // reply twice (#120104). When this occurrence's newest visible
          // assistant row already carries the same text — including a skewed
          // duplicate landing after the turn settled — refresh it in place.
          // A turn with no row of its own whose first output is this seal (commentary before its
          // tools, not streamed): the row starts that turn, and nothing before it is a copy of it.
          const opensTurn = hiddenTurnMark(state, nextMessages)
          const lastUserIndex = opensTurn.afterHiddenPrompt
            ? nextMessages.length
            : nextMessages.findLastIndex(isTurnPrompt)
          const normalizedText = authoritativeText.replace(/\s+/g, ' ').trim()

          const prevSameText = nextMessages.findLast(
            (message, index) =>
              index > lastUserIndex &&
              message.role === 'assistant' &&
              !message.hidden &&
              chatMessageText(message).replace(/\s+/g, ' ').trim() === normalizedText
          )

          if (prevSameText) {
            nextMessages = nextMessages.map(m =>
              m.id === prevSameText.id
                ? {
                    ...m,
                    parts: completeOpenTimelineParts(replaceTextPart(m.parts), occurredAt),
                    completedAt: occurredAt,
                    pending: false,
                    interim: true
                  }
                : m
            )
          } else {
            // No streaming bubble — create a standalone interim message
            nextMessages = [
              ...nextMessages,
              {
                id: nextStreamMessageId('assistant-interim'),
                role: 'assistant' as const,
                parts: [{ ...assistantTextPart(authoritativeText, occurredAt), completedAt: occurredAt }],
                timestamp: occurredAt,
                completedAt: occurredAt,
                pending: false,
                interim: true,
                branchGroupId: state.pendingBranchGroup ?? undefined,
                ...opensTurn
              }
            ]
          }
        }

        return {
          ...state,
          messages: nextMessages,
          streamId: null,
          interimBoundaryPending: true,
          sawAssistantPayload: state.sawAssistantPayload || Boolean(authoritativeText)
        }
      })
    },
    [updateSessionState]
  )

  const completeAssistantMessage = useCallback(
    (
      sessionId: string,
      text: string,
      responsePreviewed?: boolean,
      failure?: { error: string; partial: boolean; surface?: ErrorSurface | null },
      occurredAt = Date.now() / 1000,
      persistedTurn?: PersistedTurn | null,
      responseTransformed?: boolean,
      status?: string,
      responseReused?: boolean,
      failureReason?: string,
      runtimeFooter?: string
    ) => {
      let shouldHydrate = false

      // The turn settled: a Stop still waiting on the gateway may no longer read it running again.
      retireStop(sessionId)

      const completedState = updateSessionState(sessionId, state => {
        // A cancelled turn or a provider safety-filter refusal collapses the
        // turn into a fully-formed terminal state instead of the dedupe/merge
        // below (see terminalCompletionState for the two cases and the WHY).
        const terminalState = terminalCompletionState(state, {
          text,
          occurredAt,
          persistedTurn,
          failure,
          status,
          failureReason
        })

        if (terminalState) {
          return terminalState
        }

        const finalText = renderMediaTags(text).trim()
        // Structured failure from the terminal frame wins over the legacy text
        // heuristic ("Error: <provider detail>" texts don't match the regexes).
        const completionError = failure?.error ?? completionErrorText(finalText, status)
        const streamId = completionError ? failureTarget(state) : state.streamId ?? state.heartbeatSettledStreamId
        // A partial failure's `text` is streamed output the user should keep,
        // not the error string — settle it like a normal reply AND mark the
        // bubble failed, instead of stripping the text.
        const keepFailedPartialText = Boolean(failure?.partial && finalText)
        const interimBoundaryPending = state.interimBoundaryPending
        // A failed turn's text is the retained buffer, never a reused response.
        const reusedResponse = Boolean(responseReused && finalText && !completionError)

        // Wall-clock seconds this turn actually ran (message.start stamped
        // turnStartedAt). Read BEFORE the state return below nulls it.
        const durationS = state.turnStartedAt
          ? Math.max(1, Math.round((Date.now() - state.turnStartedAt) / 1000))
          : undefined

        const replaceTextPart = (shown: ChatMessagePart[], interim: boolean) => {
          const parts = withStringText(shown)

          // The backend says every word of this final is already on screen; a
          // merge bounded at the last tool row would paint it twice. A bubble
          // that missed those deltas (reconnect) still merges.
          if (reusedResponse && normalizeWs(partsText(parts)).includes(normalizeWs(finalText))) {
            return parts
          }

          const visibleFinalText = stripGeneratedImageEchoes(finalText, generatedImageEchoSources(parts)).trim()

          // Partial terminal errors carry the whole retained assistant buffer,
          // not just the response after the last tool (unlike healthy finals).
          return interim || keepFailedPartialText
            ? mergeFinalAssistantText(parts, visibleFinalText, occurredAt)
            : mergeCurrentResponseText(parts, visibleFinalText, occurredAt)
        }

        const withPersistedIdentity = (message: ChatMessage): ChatMessage => {
          const finalRowId = persistedTurn?.final_assistant_row_id
          const hasFinalRow = typeof finalRowId === 'number' && Number.isSafeInteger(finalRowId) && finalRowId > 0
          const finalPartIndex = message.parts.findLastIndex(part => part.type === 'text')

          return {
            ...message,
            durableComplete: persistedTurn?.complete === true,
            persistedTurn: persistedTurn ?? undefined,
            ...(runtimeFooter ? { runtimeFooter } : {}),
            // A folded bubble can already address its first source row. Keep
            // that address and bind the final response's exact source as well.
            ...(hasFinalRow
              ? {
                  rowId: message.rowId ?? finalRowId,
                  parts: message.parts.map((part, index) =>
                    index === finalPartIndex ? { ...part, sourceRowId: finalRowId } : part
                  )
                }
              : {})
          }
        }

        // Settling the final response onto a bubble makes it the turn's real
        // reply — clear `interim` so it regains the action footer.
        const completeMessage = (message: ChatMessage): ChatMessage => {
          const settled = {
            ...message,
            completedAt: occurredAt,
            parts: completeOpenTimelineParts(message.parts, occurredAt),
            pending: false,
            interim: false,
            recovered: false,
            ...(durationS !== undefined ? { durationS } : {}),
            ...(completionError && failure?.surface ? { errorSurface: failure.surface } : {})
          }

          // Failed snapshots may extend a visible buffer, never rewrite it.
          if (completionError && (!keepFailedPartialText || !finalText.startsWith(partsText(settled.parts).trim()))) {
            return withPersistedIdentity({
              ...settled,
              error: fullerDetail(message.error, completionError)
            })
          }

          return withPersistedIdentity({
            ...settled,
            parts: completeOpenTimelineParts(replaceTextPart(settled.parts, Boolean(message.interim)), occurredAt),
            ...(completionError ? { error: fullerDetail(message.error, completionError) } : {})
          })
        }

        const newAssistantFromCompletion = (): ChatMessage =>
          withPersistedIdentity({
            id: nextStreamMessageId('assistant'),
            role: 'assistant',
            parts:
              completionError && !keepFailedPartialText
                ? []
                : [{ ...assistantTextPart(finalText, occurredAt), completedAt: occurredAt }],
            timestamp: occurredAt,
            completedAt: occurredAt,
            branchGroupId: state.pendingBranchGroup ?? undefined,
            ...(durationS !== undefined ? { durationS } : {}),
            ...(completionError && { error: completionError }),
            ...(completionError && failure?.surface ? { errorSurface: failure.surface } : {})
          })

        const prev = state.messages
        let nextMessages = prev

        // A new prompt or correction starts another occurrence, even when its
        // text (or answer) repeats. Hidden user rows are boundaries too.
        // A projected queued prompt is for the NEXT turn while this response
        // exists. message.start clears payload/interim ownership so a queued
        // turn completing without deltas still starts its own occurrence.
        const lastUserIndex = lastTurnPrompt(state, sessionId)

        // A redirect reserves its correction row below the live stream without
        // sealing it, so a still-pending stream row above the last user message
        // is this completion's own reply, not a stale earlier occurrence.
        const streamIndex = streamId
          ? prev.findIndex((message, index) => message.id === streamId && (completionError || index > lastUserIndex || message.pending))
          : -1

        const settleAt = (index: number) =>
          prev.map((message, messageIndex) => (messageIndex === index ? completeMessage(message) : message))

        let collapsed: DuplicateFinalCollapse | null = null

        const hasFailure = Boolean(failure) || Boolean(completionError)

        // #123801 — see identicalInterimSiblingIndex.
        const identicalInterimIndex = identicalInterimSiblingIndex(prev, lastUserIndex, finalText, {
          excludeIndex: streamIndex,
          hasFailure,
          interimBoundaryPending
        })

        if (streamIndex >= 0) {
          collapsed =
            collapseDuplicateFinalAfterToolInterim(prev, streamIndex, {
              completeMessage,
              finalText,
              hasFailure,
              interimBoundaryPending
            }) ??
            collapseDuplicateFinalOntoIdenticalInterim(prev, streamIndex, identicalInterimIndex, {
              completeMessage,
              finalText
            })
          nextMessages = collapsed?.messages ?? settleAt(streamIndex)
        } else {
          const fallbackIndex = prev.findLastIndex(
            (message, index) => index > lastUserIndex && message.role === 'assistant' && !message.hidden
          )

          if (fallbackIndex >= 0) {
            const index = fallbackIndex
            const existing = prev[index]

            const existingText = partsText(
              existing.interim || keepFailedPartialText ? existing.parts : currentResponseParts(existing.parts)
            ).trim()

            // The last assistant row is a sealed interim (a tool-call turn or a
            // verify-on-stop candidate — `message.interim` fires for BOTH, see
            // tui_gateway `_load_interim_assistant_messages`). When the final
            // completion is the SAME turn's reply, settle it onto that interim
            // instead of appending a second bubble. Continuity, not exact
            // equality: streaming can drop a small number of characters and
            // the final may add a trailing delta, so accept high overlap.
            // (mergeFinalAssistantText, via completeMessage, does the real
            // text merge — replaces the interim's text with the full final.)
            const finalContinuesInterim = existing.interim && continuesInterim(finalText, existingText)

            // The terminal frame names the stored row it settled; this
            // trailing bubble is a still-unsettled display-only interim that
            // never carried a durable rowId of its own. A rewritten final
            // (response_previewed / response_transformed) shares no prefix
            // with the streamed interim text, so the heuristics above miss
            // and the volatile boundary flag cannot speak for it once a
            // chained message.start reset it (#74560's ordering). The receipt
            // is the durable identity the flag never was: settle onto the
            // interim instead of painting a second bubble for one row
            // (#124128). A frame with no receipt keeps the rules below, so a
            // genuinely distinct reply still appends its own bubble.
            const finalRowId = persistedTurn?.final_assistant_row_id

            const settlesPersistedRow =
              existing.interim === true &&
              existing.rowId === undefined &&
              typeof finalRowId === 'number' &&
              Number.isSafeInteger(finalRowId) &&
              finalRowId > 0

            if (
              existing.pending ||
              settlesPersistedRow ||
              (!interimBoundaryPending && finalText && existingText === finalText)
            ) {
              nextMessages = settleAt(index)
            } else if (
              (interimBoundaryPending && (responsePreviewed || responseTransformed)) ||
              finalContinuesInterim
            ) {
              // Settle the interim in place instead of creating a duplicate —
              // the DB has one row, so the live UI must agree. Three distinct
              // settle paths with different boundary requirements:
              //
              // • settlesPersistedRow (above) keys on the frame's own durable
              //   row address, so it needs no boundary flag at all.
              //
              // • responsePreviewed covers the verify-on-stop continuation-
              //   budget case, where the final may be a rewrite sharing no
              //   prefix with the interim. Because there is no continuity
              //   guarantee, it must stay gated on the session's
              //   `interimBoundaryPending` flag: after a new `message.start`
              //   resets the flag, a previewed final is a DISTINCT reply and
              //   must append its own bubble, never overwrite the interim
              //   (otherwise interim('old') → message.start →
              //   complete({response_previewed: true, text: 'new'}) would
              //   silently destroy 'old').
              //
              // • responseTransformed (a transform_llm_output hook rewrote the
              //   final after streaming, e.g. pseudonym restore) shares the
              //   same no-continuity shape, so it takes the same boundary gate.
              //
              // • finalContinuesInterim (prefix-either-way or high-overlap
              //   continuity) is safe to settle
              //   flag-free within this user occurrence: a `message.start`
              //   reset between this turn's interim and completion must not
              //   force an append of a duplicate bubble (#74560). This also
              //   closes the non-previewed tool-call gap from #63679.
              nextMessages = settleAt(index)
            } else if (identicalInterimIndex >= 0) {
              // The reply is already on screen as the sealed interim: settle it
              // instead of appending the same text a second time (#123801).
              nextMessages = settleAt(identicalInterimIndex)
            } else if (finalText || completionError) {
              nextMessages = [...prev, newAssistantFromCompletion()]
            }
          } else {
            // Nothing streamed after the boundary and no `message.start` since
            // the seal: a completion whose text IS the sealed pre-boundary reply
            // is that reply's own completion (a redirect rejected after the row
            // was painted, or a steer the model absorbed without new output),
            // not a second occurrence. Anything else respects the boundary.
            const sealedIndex =
              !streamId && interimBoundaryPending && finalText
                ? prev.findLastIndex(
                    (message, index) => index < lastUserIndex && message.role === 'assistant' && !message.hidden
                  )
                : -1

            const sealed = sealedIndex >= 0 ? prev[sealedIndex] : null

            if (sealed?.interim === true && chatMessageText(sealed).trim() === finalText) {
              nextMessages = settleAt(sealedIndex)
            } else if (finalText || completionError) {
              nextMessages = [...prev, newAssistantFromCompletion()]
            }
          }
        }

        // Turn-settle reconciliation: a `tool.complete` event lost to a
        // degraded websocket leaves its tool row spinning forever. The turn is
        // provably done here — nothing can still be running — so seal any
        // tool-call parts that never saw their completion event.
        // A bubble a steer sealed while its tool ran stays pending for that tool's
        // result; the turn is over now, so a lost tool.complete must not keep it spinning.
        nextMessages = nextMessages.map(message =>
          message.pending ? { ...message, pending: false } : message
        )
        nextMessages = bindReceiptUserRows(sealOpenToolParts(nextMessages), persistedTurn)

        const hasInlineError = nextMessages.some(
          (m, index) => index > lastUserIndex && m.role === 'assistant' && m.error && !m.hidden
        )

        const lastVisible = nextMessages.findLast(m => !m.hidden)
        const unresolvedUserTail = lastVisible?.role === 'user'

        const sameTurnId = collapsed?.keptId ?? (streamIndex >= 0 ? streamId : null)

        const sameTurnAssistant = sameTurnId
          ? nextMessages.find(m => m.id === sameTurnId)
          : nextMessages.findLast((m, index) => index > lastUserIndex && m.role === 'assistant' && !m.hidden)

        const localVisibleText = sameTurnAssistant ? chatMessageText(sameTurnAssistant).trim() : ''
        // Having streamed the reply normally means this window owns the whole
        // turn and re-reading stored history would be wasted work. That only
        // holds for a turn it STARTED: an adopted one (resumed onto a session
        // already running elsewhere) arrives reply-first, with no prompt row,
        // so it has to hydrate or the user's own message never shows up.
        // Adopted turns still hydrate so a resume-onto-running session can
        // pick up the user's prompt row — unless this window already has
        // visible assistant text and the terminal frame is empty. In that
        // case hydrate would replace the live bubble with a stored empty
        // row (#95514; adoptedRunningTurn must not short-circuit).
        shouldHydrate = shouldHydrateCompletedTurn({
          adoptedRunningTurn: state.adoptedRunningTurn,
          completionError,
          deferredBatchPrompt: state.deferredBatchPrompt,
          finalText,
          hasInlineError,
          localVisibleText,
          messages: nextMessages,
          pendingBranchGroup: state.pendingBranchGroup,
          persistedTurn,
          sawAssistantPayload: state.sawAssistantPayload,
          unresolvedUserTail
        })

        return {
          ...state,
          messages: nextMessages,
          failedTurnMessageId: completionError ? (streamId ?? nextMessages.at(-1)?.id) : null,
          adoptedRunningTurn: false,
          deferredBatchPrompt: false,
          heartbeatSettledStreamId: null,
          streamId: null,
          pendingBranchGroup: null,
          awaitingResponse: false,
          busy: false,
          needsInput: false,
          interimBoundaryPending: false,
          turnStartedAt: null,
          turnLive: false
        }
      })

      const { connectionId: ownerBackendConnectionId, profile: ownerBackendProfile } = settledTurnBackend(sessionId)

      scheduleSessionsRefresh()

      if (completedState.storedSessionId) {
        broadcastTranscriptChanged({
          connectionId: ownerBackendConnectionId,
          messageCount: completedState.messages.length,
          profile: ownerBackendProfile,
          sessionId: completedState.storedSessionId
        })
      }

      if (compactedTurnRef.current.delete(sessionId)) {
        shouldHydrate = false
      }

      if (shouldHydrate) {
        void hydrateFromStoredSession(3, completedState.storedSessionId, sessionId)
      }

      announceSettledTurn({
        connectionId: ownerBackendConnectionId,
        failure,
        failureReason,
        profile: ownerBackendProfile,
        sessionId,
        status,
        text
      })
    },
    [hydrateFromStoredSession, scheduleSessionsRefresh, updateSessionState]
  )

  const failAssistantMessage = useCallback(
    (sessionId: string, errorMessage: string, occurredAt = Date.now() / 1000, surface?: ErrorSurface | null) => {
      let endedTurn = false
      updateSessionState(sessionId, state => {
        const groupId = state.pendingBranchGroup ?? undefined
        const prev = state.messages
        const error = errorMessage.trim() || 'Hermes reported an error'
        // The `error` event carries no descriptor; the dispatcher may recover
        // one from the text (SESSION_NOT_OWNED, disk_full) so the card gates
        // its buttons like a classified turn.
        const errorSurface = surface ? { errorSurface: surface } : {}

        const durationS = state.turnStartedAt
          ? Math.max(1, Math.round((Date.now() - state.turnStartedAt) / 1000))
          : undefined

        // compute_host_bridge also reports a failed manual compression through
        // the generic error channel. It isn't a turn and owns no turn slot.
        const standalone = !state.turnLive && error.startsWith('compression failed:')
        endedTurn = !standalone
        const streamId = (!standalone && failureTarget(state)) || nextStreamMessageId('assistant-error')
        const failedCard = (message?: ChatMessage): ChatMessage => ({
          ...(message ?? { id: streamId, role: 'assistant' as const, timestamp: occurredAt, branchGroupId: groupId }),
          completedAt: occurredAt,
          error: fullerDetail(message?.error, error),
          interim: false,
          ...errorSurface,
          parts: message ? completeOpenTimelineParts(message.parts, occurredAt) : [],
          pending: false,
          ...(durationS !== undefined ? { durationS } : {})
        })

        const updated = prev.map(message =>
          message.id === streamId ? failedCard(message) : message.pending ? { ...message, pending: false } : message
        )

        const nextMessages = sealOpenToolParts(prev.some(m => m.id === streamId) ? updated : [...updated, failedCard()])

        return {
          ...state,
          messages: nextMessages,
          failedTurnMessageId: standalone ? state.failedTurnMessageId : streamId,
          streamId: null,
          pendingBranchGroup: null,
          sawAssistantPayload: true,
          heartbeatSettledStreamId: standalone ? state.heartbeatSettledStreamId : null,
          awaitingResponse: false,
          adoptedRunningTurn: false,
          deferredBatchPrompt: false,
          busy: false,
          needsInput: false,
          interimBoundaryPending: false,
          turnStartedAt: null,
          turnLive: false
        }
      })
      if (endedTurn) {
        noteTurnSettled(sessionId, false)
      }
    },
    [updateSessionState]
  )

  // No-payload watchdog: a turn that went live (message.start) but whose
  // backend died before producing any assistant text leaves turnLive=busy=true
  // forever — no message.complete arrives, and a dead gateway stops
  // heartbeating, so the existing session.info running=false settle never
  // fires. The 5-min session watchdog is the only existing backstop; this
  // bounds the wait to NO_PAYLOAD_WATCHDOG_MS.
  //
  // Lazy-armed, not a global interval: a permanent window timer would break
  // consumers that count outstanding timers (vi.getTimerCount) and cost a
  // tick per window forever. The single bounded timer exists only while some
  // session sits in the stuck shape, and it re-checks every guard at fire time
  // (plus under the settle updater), so a payload that arrives late or a turn
  // settled by any other path between arm and fire is left untouched.
  const watchdogTimerRef = useRef<null | number>(null)
  const armNoPayloadWatchdogRef = useRef<() => void>(() => undefined)

  useEffect(() => {
    const fire = () => {
      watchdogTimerRef.current = null
      const now = Date.now()
      let stillStuck = false

      for (const [sid, state] of sessionStateByRuntimeIdRef.current.entries()) {
        if (
          state.turnLive &&
          !state.sawAssistantPayload &&
          state.busy &&
          state.awaitingResponse &&
          typeof state.turnStartedAt === 'number'
        ) {
          if (now - state.turnStartedAt > NO_PAYLOAD_WATCHDOG_MS) {
            updateSessionState(sid, s => {
              // Re-check under the updater — state may have advanced since
              // the scan above (a late payload, a settle, a Stop).
              if (!s.turnLive || s.sawAssistantPayload || !s.busy || !s.awaitingResponse) {
                return s
              }

              return {
                ...s,
                awaitingResponse: false,
                busy: false,
                pendingBranchGroup: null,
                streamId: null,
                turnStartedAt: null,
                turnLive: false
              }
            })
            scheduleSessionsRefresh()
          } else {
            stillStuck = true
          }
        }
      }

      // A candidate is still inside the grace window — rearm once, bounded.
      if (stillStuck) {
        armNoPayloadWatchdogRef.current()
      }
    }

    const arm = () => {
      if (watchdogTimerRef.current !== null) {
        return
      }

      watchdogTimerRef.current = window.setTimeout(fire, NO_PAYLOAD_WATCHDOG_MS)
    }

    armNoPayloadWatchdogRef.current = arm

    return () => {
      armNoPayloadWatchdogRef.current = () => undefined

      if (watchdogTimerRef.current !== null) {
        window.clearTimeout(watchdogTimerRef.current)
        watchdogTimerRef.current = null
      }
    }
  }, [scheduleSessionsRefresh, sessionStateByRuntimeIdRef, updateSessionState])

  // Arming rides updateSessionState — the one chokepoint every stuck-shape
  // write flows through. message.start / the session.info running=true edge /
  // the optimistic submit arm all produce the shape (turnLive, no payload,
  // busy, awaiting a response, clock seeded); every settle path produces a
  // state that fails the predicate, so the timer never re-arms itself after
  // its own settle. The watchdog's own settle write intentionally bypasses
  // the wrapper (raw updateSessionState inside the effect above).
  const watchfulUpdateSessionState = useCallback(
    (
      sessionId: string,
      updater: (state: ClientSessionState) => ClientSessionState,
      storedSessionId?: string | null
    ): ClientSessionState => {
      const next = updateSessionState(sessionId, updater, storedSessionId)

      if (
        next.turnLive &&
        !next.sawAssistantPayload &&
        next.busy &&
        next.awaitingResponse &&
        typeof next.turnStartedAt === 'number'
      ) {
        armNoPayloadWatchdogRef.current()
      }

      return next
    },
    [updateSessionState]
  )

  const handleGatewayEvent = useGatewayEventHandler({
    activeGatewayProfile,
    appendAssistantDelta,
    appendReasoningDelta,
    activeSessionIdRef,
    compactedTurnRef,
    lastCwdInfoSessionRef,
    nativeSubagentSessionsRef,
    completeAssistantMessage,
    failAssistantMessage,
    flushQueuedDeltas,
    dropQueuedDeltas,
    finalizeInterimAssistantMessage,
    hydrateFromStoredSession,
    queryClient,
    refreshHermesConfig,
    scheduleSessionsRefresh,
    sessionInterrupted,
    sessionStateByRuntimeIdRef,
    updateSessionState: watchfulUpdateSessionState,
    upsertToolCall
  })

  // Server→client requests (clarify, approval, sudo, …) from every socket the
  // registry owns. The request answers itself over the socket it arrived on,
  // so no owner routing is involved here — only which card to show.
  const handleServerRequest = useCallback(
    (request: ScopedServerRequest): boolean =>
      dispatchServerRequest(
        request,
        { activeSessionIdRef, sessionInterrupted, sessionStateByRuntimeIdRef, updateSessionState, upsertToolCall },
        activeSessionIdRef.current
      ),
    [activeSessionIdRef, sessionInterrupted, sessionStateByRuntimeIdRef, updateSessionState, upsertToolCall]
  )

  return {
    appendAssistantDelta,
    appendReasoningDelta,
    completeAssistantMessage,
    handleGatewayEvent,
    handleServerRequest,
    finalizeInterimAssistantMessage,
    upsertToolCall
  }
}

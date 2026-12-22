import { useEffect, useRef } from 'react'

import { sameSessionBindingOwner, sessionAttachment, type SessionAttachment } from '@/api/session-attachment'
import {
  extendRefreshPageToOverlap,
  graftRefreshedTailOntoBackfill,
  olderPageReader
} from '@/app/chat/transcript-backfill'
import {
  captureSessionReadOwner,
  fetchStoredTranscriptAcrossBackends,
  getLatestSessionMessages,
  getSession,
  type ProfileScope,
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS
} from '@/hermes'
import { translateNow } from '@/i18n/runtime'
import {
  type ChatMessage,
  chatMessageText,
  type GatewayEventPayload,
  rearmRunningToolTail,
  toChatMessages
} from '@/lib/chat-messages'
import { markReasoningEffortPending } from '@/lib/chat-runtime'
import { type GuardedModelSwitchResult, surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import { noteSentMessage } from '@/store/ia-first-result'
import { noteDesktopChatSession } from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import {
  isReadOnlyRuntimeId,
  isStoredTranscriptReadOnly,
  readOnlyRuntimeIdFor,
  resumeWithStoredTranscriptFallback
} from '@/store/read-only-transcript'
import { $releasedTranscripts, clearTranscriptReleased } from '@/store/released-transcripts'
import { knownSessionOwner, ownerLookupSessionRows } from '@/store/session'
import { assertSessionOwnerResolved } from '@/store/session-owner-resolution'
import { isSessionRemovalPending } from '@/store/session-removal'
import {
  profileScopeForSessionOwner,
  requestForSessionProfile,
  sessionOwnerMatchesRoute,
  type SessionOwnerScope
} from '@/store/session-request-router'
import {
  $sessionTiles,
  publishSessionState,
  runtimeSessionOwner,
  type SessionTileDelegate,
  sessionTileOwnerRoute,
  setSessionTileDelegate
} from '@/store/session-states'
import type { SessionMessagesResponse, SessionResumeResult, SessionRuntimeInfo } from '@/types/hermes'

import { refreshCronRunWriteGate } from '../../cron/open-cron-run'
import { modelPickKey } from '../../session/hooks/model-pick-ledger'
import {
  fenceRuntimeSnapshotPatch,
  sessionInfoStatePatch,
  type SessionRuntimeStatePatch,
  STALE_REVISION_PATCH_KEYS
} from '../../session/hooks/use-message-stream/utils'
import type { usePromptActions } from '../../session/hooks/use-prompt-actions'
import { singleFlightSessionResume } from '../../session/hooks/use-prompt-actions/single-flight-resume'
import { markSessionRecentlyInterrupted, withSessionNotFoundResume } from '../../session/hooks/use-prompt-actions/utils'
import type { useSessionActions } from '../../session/hooks/use-session-actions'
import {
  graftTranscriptPage,
  rereadPageAfterResumeBarrier
} from '../../session/hooks/use-session-actions/resume-barrier-reread'
import {
  busyChangedDuringResume,
  chatMessageArraysEquivalent,
  overlayConcurrentMessageChanges,
  preserveLocalPendingTurnMessages,
  reconcileResumeMessages,
  resolveResumedBusy,
  resolveSessionOwner
} from '../../session/hooks/use-session-actions/utils'
import type { useSessionStateCache } from '../../session/hooks/use-session-state-cache'
import type { ClientSessionState } from '../../types'
import type { GatewayRequester } from '../types'

type SessionStateCache = ReturnType<typeof useSessionStateCache>

function missingTileHistory(required?: boolean, refreshed?: number, resumed?: number) {
  return required && !refreshed && !resumed
}

// Concurrent panes can share the resume RPC but finish separate history reads.
// A late timeout must not fail a pane another reader already populated.
function populatedTileOrThrow(
  binding: string | undefined,
  runtimeId: string,
  storedSessionId: string,
  state: ClientSessionState | undefined
): string {
  if (binding === runtimeId && state?.storedSessionId === storedSessionId && state.messages.length > 0) {
    return runtimeId
  }

  throw new Error(translateNow('desktop.sessionReconnectFailed'))
}

/** Runtime a stored session is bound to: the primary reverse lookup, else a retained tile. */
function boundTileRuntimeId(
  runtimeIdByStoredSessionIdRef: SessionStateCache['runtimeIdByStoredSessionIdRef'],
  sessionStateByRuntimeIdRef: SessionStateCache['sessionStateByRuntimeIdRef'],
  storedSessionId: string
): string | undefined {
  const mapped = runtimeIdByStoredSessionIdRef.current.get(storedSessionId)
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  // A sidebar row can have a same-id twin on another backend. The reverse
  // lookup is keyed by id alone; don't paint that twin into a newly opened tile.
  if (mapped && mapped !== tile?.runtimeId && tile?.ownerRoute) {
    const owner = sessionStateByRuntimeIdRef.current.get(mapped)?.owner ?? runtimeSessionOwner(mapped)

    if (!sessionOwnerMatchesRoute(owner, tile.ownerRoute)) {
      return tile.runtimeId
    }
  }

  return mapped ?? tile?.runtimeId
}

/** REST read scope for a tile's resolved owner (connection-scoped owners read their target profile). */
function tileRestScope(owner: SessionOwnerScope) {
  return owner && typeof owner === 'object'
    ? { connectionId: owner.connectionId, profile: owner.targetProfile || owner.profile }
    : owner
}

/** The model, policy and revision fields a tile resume writes, fenced like `applyRuntimeInfo`. The pick
 *  ledger key follows the tile's owner the way the tile's own `useModelControls` does (session-tile.tsx). */
function tileResumeRuntimeFields(
  info: SessionRuntimeInfo | undefined,
  state: ClientSessionState,
  runtimeId: string,
  owner: SessionOwnerScope
): SessionRuntimeStatePatch {
  if (!info) {
    return {}
  }

  const patch = sessionInfoStatePatch(info as GatewayEventPayload)
  const scope = tileRestScope(owner)

  fenceRuntimeSnapshotPatch(
    patch,
    state,
    scope && typeof scope === 'object'
      ? modelPickKey(runtimeId, scope.connectionId, scope.profile)
      : modelPickKey(runtimeId, null, scope)
  )

  return Object.fromEntries(
    STALE_REVISION_PATCH_KEYS.filter(key => patch[key] !== undefined).map(key => [key, patch[key]])
  ) as SessionRuntimeStatePatch
}

/** A cached binding still carrying this session's transcript (or mid-turn). */
function isWarmTileState(
  cached: ClientSessionState | undefined,
  storedSessionId: string
): cached is ClientSessionState {
  return cached?.storedSessionId === storedSessionId && (cached.busy || cached.messages.length > 0)
}

function mergeTileTranscript(
  previous: ChatMessage[],
  prefetched: ChatMessage[],
  streamId?: null | string
): ChatMessage[] {
  if (!prefetched.length) {
    return previous
  }

  const persisted = graftRefreshedTailOntoBackfill(prefetched, previous)

  // The known stream belongs to this turn even when its text repeats an older
  // answer; the generic reconnect reconciler only has text/ordinal heuristics.
  const stream = previous.find(message => message.id === streamId)

  const merged = preserveLocalPendingTurnMessages(
    reconcileResumeMessages(persisted, previous),
    stream ? previous.filter(message => message !== stream) : previous
  )

  if (!stream) {
    return merged
  }

  // Compaction shifts global assistant ordinals. Anchor this turn at its user
  // row instead; an older answer sharing the stream's prefix is not a match.
  const beforeStream = previous.slice(0, previous.indexOf(stream))
  const user = beforeStream.findLast(message => message.role === 'user')

  let anchor = user
    ? persisted.findIndex(
        message => message.id === user.id || (user.rowId !== undefined && message.rowId === user.rowId)
      )
    : -1

  if (user && anchor < 0) {
    const matches = persisted.filter(
      message => message.role === 'user' && chatMessageText(message) === chatMessageText(user)
    )

    anchor = matches.length === 1 ? persisted.indexOf(matches[0]) : -1
  }

  const turn = anchor < 0 ? [] : persisted.slice(anchor + 1)
  const nextUser = turn.findIndex(message => message.role === 'user')

  const ordinal = user
    ? beforeStream.slice(beforeStream.indexOf(user) + 1).filter(message => message.role === 'assistant').length
    : 0

  const counterpart =
    persisted.find(
      message => message.id === stream.id || (stream.rowId !== undefined && message.rowId === stream.rowId)
    ) ?? (nextUser < 0 ? turn : turn.slice(0, nextUser)).filter(message => message.role === 'assistant')[ordinal]

  const localText = chatMessageText(stream)
  const storedText = counterpart ? chatMessageText(counterpart) : ''

  if (!counterpart || !(storedText.startsWith(localText) || localText.startsWith(storedText))) {
    return [...merged, stream]
  }

  // Keep the stream id for subsequent deltas, but use REST's fuller answer.
  const reply =
    storedText.length > localText.length
      ? { ...reconcileResumeMessages([counterpart], [stream])[0], id: stream.id }
      : stream

  return merged.map((message, index) => (index === persisted.indexOf(counterpart) ? reply : message))
}

interface SessionTileDelegateParams {
  archiveSession: (storedSessionId: string) => Promise<unknown>
  branchLoadedSession: ReturnType<typeof useSessionActions>['branchLoadedSession']
  branchStoredSession: (storedSessionId: string) => Promise<unknown>
  executeSlashCommand: ReturnType<typeof usePromptActions>['executeSlashCommand']
  removeSession: (storedSessionId: string) => Promise<unknown>
  requestGateway: GatewayRequester
  runtimeIdByStoredSessionIdRef: SessionStateCache['runtimeIdByStoredSessionIdRef']
  sessionStateByRuntimeIdRef: SessionStateCache['sessionStateByRuntimeIdRef']
  updateSessionState: SessionStateCache['updateSessionState']
}

function resolveResumedTileMessages(params: {
  authoritativeSnapshot: boolean
  baselineMessages: ChatMessage[]
  cachedStreamId: string | null | undefined
  prefetchedMessages: ChatMessage[]
  previousMessages: ChatMessage[]
  resumedMessages: ChatMessage[]
  resumeRequestBaselineMessages: ChatMessage[]
  running: boolean
  stateStreamId: string | null
}): ChatMessage[] {
  const {
    authoritativeSnapshot,
    baselineMessages,
    cachedStreamId,
    prefetchedMessages,
    previousMessages,
    resumedMessages,
    resumeRequestBaselineMessages,
    running,
    stateStreamId
  } = params

  if (authoritativeSnapshot) {
    if (resumedMessages.length === 0) {
      return previousMessages
    }

    return overlayConcurrentMessageChanges(
      mergeTileTranscript(resumeRequestBaselineMessages, resumedMessages, running ? cachedStreamId : null),
      resumeRequestBaselineMessages,
      previousMessages
    )
  }

  if (previousMessages.length === 0) {
    return prefetchedMessages
  }

  if (prefetchedMessages.length === 0) {
    return previousMessages
  }

  const activeStreamId = running ? (cachedStreamId ?? stateStreamId) : null

  return overlayConcurrentMessageChanges(
    mergeTileTranscript(baselineMessages, prefetchedMessages, activeStreamId),
    baselineMessages,
    previousMessages
  )
}

/**
 * The REST transcript a cold tile resume merges. A long disconnected turn can
 * push every loaded row off the newest page, so graftTranscriptPage reads older
 * pages until one overlaps and the merge keeps earlier history. A turn that
 * committed between that read and an idle `session.resume` (omitted messages)
 * is missing from the early page, so a merged tail that is still local is read
 * once more after that barrier, as the main view does.
 */
async function refreshedTileTranscript(
  resumed: SessionResumeResult,
  prefetch: null | SessionMessagesResponse,
  baselineState: ClientSessionState | undefined,
  fallbackBaselineMessages: ChatMessage[],
  storedSessionId: string,
  scope: ProfileScope
): Promise<ChatMessage[] | null> {
  if (!prefetch) {
    return null
  }

  const baselineMessages = baselineState?.messages ?? fallbackBaselineMessages
  const early = await graftTranscriptPage(prefetch, baselineMessages, storedSessionId, scope)
  const reread = await rereadPageAfterResumeBarrier(resumed, early, storedSessionId, scope)

  return (reread.page ?? early).transcript
}

/**
 * A chat a tile opened or a Quick Entry send reached is one the user works in from this window, like
 * one shown on the main route: its completion may raise an OS notification while Desktop is
 * unfocused. Sessions no tile or send of this window touched (messaging, cron) stay untracked.
 */
/** Explicit reopen of a warm tile: graft the stored history over what the tile holds.
 *  A chat whose history the memory cap dropped holds only what arrived since, so an
 *  unreadable history fails the reopen (the tab offers Retry) instead of succeeding. */
async function refreshWarmTile(p: {
  cached: ClientSessionState
  existing: string
  prefetchError: () => unknown
  prefetchPromise: Promise<Awaited<ReturnType<typeof getLatestSessionMessages>> | null>
  readOwner: ReturnType<typeof captureSessionReadOwner>
  sessionStateByRuntimeIdRef: SessionStateCache['sessionStateByRuntimeIdRef']
  storedSessionId: string
  updateSessionState: SessionStateCache['updateSessionState']
}): Promise<string> {
  const { cached, existing, storedSessionId } = p
  const prefetch = await p.prefetchPromise

  // Rethrow the read's own error so 404 and wrong-backend handling still apply.
  if (!prefetch && $releasedTranscripts.get().has(existing)) {
    throw p.prefetchError() ?? new Error('session history unavailable')
  }

  // A long turn can push every rendered row off the newest page; read
  // older pages until they overlap so the graft keeps earlier history.
  const prefetched = await extendRefreshPageToOverlap(
    toChatMessages(prefetch?.messages ?? []),
    cached.messages,
    olderPageReader(storedSessionId, p.readOwner, prefetch)
  )

  // The overlap reads await; drop the page if the tile was rebound.
  if (p.sessionStateByRuntimeIdRef.current.get(existing)?.storedSessionId !== storedSessionId) {
    return existing
  }

  // Every caller that refreshes it (tab reload, menu actions, SDK) restores the history. Clear
  // first: publishing an over-budget transcript can evict it again, and that eviction re-marks it.
  clearTranscriptReleased(existing)

  // Deltas and completion may land while REST is in flight.
  p.updateSessionState(
    existing,
    state => {
      const merged = mergeTileTranscript(state.messages, prefetched, state.streamId ?? cached.streamId)

      return chatMessageArraysEquivalent(state.messages, merged) ? state : { ...state, messages: merged }
    },
    storedSessionId
  )

  return existing
}

function trackDesktopChats(delegate: SessionTileDelegate): SessionTileDelegate {
  return {
    ...delegate,
    resumeTile: async (storedSessionId, options) => {
      const runtimeId = await delegate.resumeTile(storedSessionId, options)
      noteDesktopChatSession(runtimeId)

      return runtimeId
    },
    submitToSession: async (runtimeId, text) => {
      noteDesktopChatSession(runtimeId)
      const accepted = await delegate.submitToSession(runtimeId, text)
      // A session-not-found recovery may have moved the send to a new runtime id.
      noteDesktopChatSession(accepted.runtimeSessionId)

      return accepted
    }
  }
}

/**
 * Publishes the session-tile delegate: resume / submit / interrupt / slash for
 * tiled sessions WITHOUT touching the primary view ($activeSessionId /
 * $messages stay the main thread's). Resume reuses a live runtime binding when
 * one exists (incl. the main thread's own session); a cold tile binds +
 * hydrates the cache, which publishSessionState mirrors to the tile.
 */
export function useSessionTileDelegate({
  archiveSession,
  branchLoadedSession,
  branchStoredSession,
  executeSlashCommand,
  removeSession,
  requestGateway,
  runtimeIdByStoredSessionIdRef,
  sessionStateByRuntimeIdRef,
  updateSessionState
}: SessionTileDelegateParams): void {
  // Updating the delegate's callbacks does not invalidate an attached read.
  const bindingGeneration = useRef(0)

  useEffect(() => () => { bindingGeneration.current++ }, [])

  useEffect(() => {
    // A tile's runtime binding can die the same way the foreground's does
    // (sleep/wake, backend restart). The cache maps stored -> runtime, so walk
    // it backwards to find the durable id this runtime belongs to.
    const storedSessionIdForRuntime = (runtimeId: string): null | string => {
      const cached = sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId

      if (cached) {
        return cached
      }

      for (const [storedId, mapped] of runtimeIdByStoredSessionIdRef.current) {
        if (mapped === runtimeId) {
          return storedId
        }
      }

      return null
    }

    // Repoint the stored -> runtime mapping at the recovered id so subsequent
    // tile actions use the live binding instead of re-recovering every call.
    const rebindTileRuntime = (deadRuntimeId: string) => (recoveredId: string, attachment?: SessionAttachment) => {
      const storedId = storedSessionIdForRuntime(deadRuntimeId)

      if (storedId) {
        if (attachment) {
          updateSessionState(recoveredId, state => state, storedId, attachment)
        }

        runtimeIdByStoredSessionIdRef.current.set(storedId, recoveredId)
      }
    }

    // Same ladder as the window's session-RPC dispatcher: tile route → the
    // row's owner (exact when connection-tagged, else the hint / profile) →
    // the async cross-profile probe (exact when the resolved row is tagged).
    const ownerForStoredSession = async (storedSessionId: string): Promise<SessionOwnerScope> => {
      const owner =
        sessionTileOwnerRoute(storedSessionId) ??
        knownSessionOwner(ownerLookupSessionRows(), storedSessionId) ??
        (await resolveSessionOwner(storedSessionId))

      return owner
    }

    const requestForStoredSession = async <T>(
      storedSessionId: string,
      method: string,
      params: Record<string, unknown>,
      timeoutMs?: number
    ): Promise<T> => {
      const owner = await ownerForStoredSession(storedSessionId)

      return requestForSessionProfile<T>(owner, requestGateway, method, params, timeoutMs)
    }

    setSessionTileDelegate(trackDesktopChats({
      archiveSession: async storedSessionId => {
        await archiveSession(storedSessionId)
      },
      branchSession: async storedSessionId => {
        await branchStoredSession(storedSessionId)
      },
      branchSessionAtMessage: async (storedSessionId, runtimeId, messageId, historyRowId) => {
        const state = sessionStateByRuntimeIdRef.current.get(runtimeId)

        // The tile can disappear between render and click. Without its live
        // state we cannot prove the transcript boundary, so do not manufacture
        // an empty branch.
        if (!state) {
          return false
        }

        // The tile's own machine: its stored id may also exist elsewhere.
        return await branchLoadedSession({
          cwd: state.cwd,
          historyRowId,
          messageId,
          messages: state.messages,
          owner: sessionTileOwnerRoute(storedSessionId),
          runtimeId,
          storedSessionId
        })
      },
      deleteSession: async storedSessionId => {
        await removeSession(storedSessionId)
      },
      executeSlash: async (rawCommand, sessionId, options) => {
        return await executeSlashCommand(rawCommand, { ...options, sessionId })
      },
      // The picker's wire (config.set model), always --session (never the profile default), with a
      // guarded target asked through the ONE shared confirm flow and awaited: true only once the switch
      // applied (or is queued for the next turn start), so a caller can safely re-run a turn on it;
      // false when the user kept the current model. A refused switch throws.
      switchSessionModel: async (runtimeId, model, provider) => {
        const storedSessionId = storedSessionIdForRuntime(runtimeId)

        const request = (confirmExpensiveModel: boolean) => {
          const params = {
            key: 'model',
            session_id: runtimeId,
            value: `${model} --provider ${provider} --session`,
            ...(confirmExpensiveModel ? { confirm_expensive_model: true } : {})
          }

          return storedSessionId
            ? requestForStoredSession<GuardedModelSwitchResult>(storedSessionId, 'config.set', params)
            : requestGateway<GuardedModelSwitchResult>('config.set', params)
        }

        const result = await request(false)

        if (!result?.confirm_required) {
          return true
        }

        return surfaceModelSwitchConfirm({
          confirmMessage: result.confirm_message,
          failureMessage: translateNow('desktop.modelSwitchFailed'),
          model,
          requestConfirmed: () => request(true)
        })
      },
      // Gateway reconnect (sleep/wake, backend respawn): every stored→runtime
      // binding recorded pre-reconnect points at a runtime id the respawned
      // backend no longer knows. Drop the map so resumeTile's warm path can't
      // re-bind a tile to a dead runtime; live bindings re-record from
      // post-reconnect events and fresh resumes. A binding whose runtime id IS
      // the durable id (the canonical gateway's) cannot be re-minted or
      // recycled into another chat, and the client re-attaches it on its next
      // request; dropping it made the next send re-resume the open chat, which
      // blanked its status stack and transcript until the resume answered.
      invalidateRuntimeBindings: preserveStoredSessionIds => {
        bindingGeneration.current++

        for (const [storedSessionId, runtimeId] of runtimeIdByStoredSessionIdRef.current) {
          if (runtimeId !== storedSessionId && !preserveStoredSessionIds?.has(storedSessionId)) {
            runtimeIdByStoredSessionIdRef.current.delete(storedSessionId)
          }
        }
      },
      dropRuntimeBindings: storedSessionIds => {
        for (const storedSessionId of storedSessionIds) {
          runtimeIdByStoredSessionIdRef.current.delete(storedSessionId)
        }
      },
      // Reconnect reconcile (#93059): retire an orphaned runtime's busy claim
      // through updateSessionState so the cache, focused view, busyRef and
      // tile mirrors settle together. A runtime this cache never held reports
      // false instead of minting an entry; the store downgrades its mirror.
      retireBusyClaim: runtimeId => {
        const cached = sessionStateByRuntimeIdRef.current.get(runtimeId)

        if (!cached || (!cached.busy && !cached.awaitingResponse)) {
          return false
        }

        updateSessionState(runtimeId, state => ({
          ...state,
          awaitingResponse: false,
          busy: false,
          turnLive: false,
          turnStartedAt: null
        }))

        return true
      },
      updateHeldSession: (runtimeId, updater) => {
        if (!sessionStateByRuntimeIdRef.current.has(runtimeId)) {
          return false
        }

        updateSessionState(runtimeId, updater)

        return true
      },
      interruptSession: async runtimeId => {
        // Read-only stored-transcript tiles have no live turn to interrupt.
        if (isReadOnlyRuntimeId(runtimeId)) {
          return
        }

        // Same cooldown as the primary chat's Stop (#83855): the gateway may
        // still be winding down after this interrupt, so a quick edit/resend
        // on the tile must go interrupt-first even though busy already reads
        // false. Mark the runtime id (and any recovered id) before the RPC so
        // the window covers the whole wind-down.
        markSessionRecentlyInterrupted(runtimeId)

        const storedSessionId = storedSessionIdForRuntime(runtimeId)

        const routedRequest = storedSessionId
          ? <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) =>
              requestForStoredSession<T>(storedSessionId, method, params ?? {}, timeoutMs)
          : requestGateway

        await withSessionNotFoundResume(
          runtimeId,
          storedSessionId,
          liveId => routedRequest('session.interrupt', { session_id: liveId }),
          {
            requestGateway: routedRequest,
            onRecovered: (recoveredId, attachment) => {
              markSessionRecentlyInterrupted(recoveredId)
              rebindTileRuntime(runtimeId)(recoveredId, attachment)
            }
          }
        )
      },
      resumeTile: async (storedSessionId, options) => {
        // A retained tile can still own its runtime after the primary view drops
        // its reverse lookup. Reconnect invalidates both bindings.
        const existing = boundTileRuntimeId(runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef, storedSessionId)

        const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)
        const existingState = existing ? sessionStateByRuntimeIdRef.current.get(existing) : undefined
        const tileRoute = tile?.ownerRoute

        const foreignCached = Boolean(existingState?.transcriptOwner && tileRoute &&
          !sameSessionBindingOwner(existingState.transcriptOwner, {
            connectionId: tileRoute.connectionId, profile: tileRoute.targetProfile ?? tileRoute.profile
          }))

        const cached = foreignCached ? undefined : existingState
        const resumeRequestBaselineMessages = cached?.messages ?? []
        const refreshTranscript = options?.refreshTranscript === true
        const authoritativeSnapshot = options?.authoritativeSnapshot === true

        // Warm path: reuse a live binding — but only when it still carries a
        // transcript (or is mid-turn, where messages legitimately stream in).
        // A binding whose cached state has no messages is either a released
        // transcript or a stale pre-reconnect survivor; reusing it painted the
        // post-sleep/wake tile permanently empty. Fall through to a real
        // resume instead — it's idempotent for a genuinely live session.
        //
        // Explicit reopen (`refreshTranscript`) must still REST-merge: the
        // warm snapshot is whatever the tile last painted, and cron bot-chat
        // deliveries that landed while the panel's WS was down never arrive
        // as realtime events (#96183).
        if (
          existing && isWarmTileState(cached, storedSessionId) &&
          (cached.messages.length > 0 || tile?.runtimeId === existing) &&
          !refreshTranscript && !authoritativeSnapshot
        ) {
          publishSessionState(existing, cached)

          return existing
        }

        // Resolve the owning profile before binding a runtime. A tile can open a
        // session from any profile, not just the active one; resuming (or
        // reading messages) without a profile lets the gateway fall back to the
        // launch-profile DB and fork the conversation into the wrong profile —
        // the same cross-profile bleed the recovery resumes had (#67603).
        const owner = await ownerForStoredSession(storedSessionId)

        const restScope = tileRestScope(owner)
        const readOwner = captureSessionReadOwner(storedSessionId, restScope)

        const attachOwner = typeof owner === 'string' && readOwner.connectionId
          ? { connectionId: readOwner.connectionId, profile: owner }
          : owner

        const readTranscript = () =>
          getLatestSessionMessages(storedSessionId, restScope, { verifyResolvedSession: true, readOwner })

        if (
          !authoritativeSnapshot && existing && isWarmTileState(cached, storedSessionId) &&
          (cached.messages.length > 0 || $releasedTranscripts.get().has(existing))
        ) {
          let prefetchError: unknown

          const prefetchPromise = readTranscript().catch((error: unknown) => {
            prefetchError = error

            return null
          })

          return refreshWarmTile({
            cached,
            existing,
            prefetchError: () => prefetchError,
            prefetchPromise,
            readOwner,
            sessionStateByRuntimeIdRef,
            storedSessionId,
            updateSessionState
          })
        }

        const statesAtResumeStart = new Map(sessionStateByRuntimeIdRef.current)
        const generation = bindingGeneration.current
        const states = sessionStateByRuntimeIdRef.current
        // #94724 no-owner recovery: dispatching the resume through the same
        // fail-closed gate as the window's RPC dispatcher keeps an unknown
        // owner off the ambient socket, and the wrapper opens the stored
        // transcript read-only instead of dead-ending the tile — the id-only
        // REST read routes no live session at all.
        const outcome = await resumeWithStoredTranscriptFallback(
          storedSessionId,
          () => {
            assertSessionOwnerResolved(owner, { method: 'session.resume', sessionId: storedSessionId })

            return singleFlightSessionResume(
              storedSessionId,
              () =>
                requestForSessionProfile<SessionResumeResult>(attachOwner, requestGateway, 'session.resume', {
                  session_id: storedSessionId,
                  cols: 96,
                  omit_messages: !authoritativeSnapshot,
                  ...(owner ? { profile: typeof owner === 'string' ? owner : owner.profile } : {})
                }),
              { fresh: options?.fresh, requiresMessages: authoritativeSnapshot, scope: profileScopeForSessionOwner(attachOwner) }
            )
          },
          async () => {
            const stored =
              (await getLatestSessionMessages(storedSessionId, restScope, { readOwner }).catch(() => null)) ??
              (await fetchStoredTranscriptAcrossBackends(storedSessionId))

            if (!stored) {
              throw new Error('stored transcript unavailable on every reachable backend')
            }

            return stored
          }
        )

        if (outcome.mode === 'read-only') {
          const readOnlyId = readOnlyRuntimeIdFor(storedSessionId)

          updateSessionState(
            readOnlyId,
            state => ({
              ...state,
              busy: false,
              awaitingResponse: false,
              messages: state.messages.length > 0 ? state.messages : toChatMessages(outcome.transcript?.messages ?? [])
            }),
            storedSessionId
          )

          notify({
            kind: 'info',
            title: translateNow('desktop.readOnlyTranscriptTitle'),
            message: translateNow('desktop.readOnlyTranscriptBody')
          })

          return readOnlyId
        }

        const resumed = outcome.resumed
        const attachment = sessionAttachment(resumed)

        const runtimeId = resumed?.session_id

        if (!runtimeId) {
          throw new Error('resume returned no session id')
        }

        // The attachment is the transcript barrier. If a turn already ended,
        // this read sees its durable reply. Otherwise the attached socket can
        // deliver its completion while the read is pending.
        const liveAtRead = states.get(runtimeId)

        const foreignRuntime = Boolean(
          attachment && liveAtRead && !sameSessionBindingOwner(attachment, liveAtRead.transcriptOwner)
        )

        const scopedBaseline = foreignRuntime ? [] : resumeRequestBaselineMessages
        const baseline = !foreignRuntime && liveAtRead?.messages.length ? liveAtRead.messages : scopedBaseline

        const hydration = authoritativeSnapshot
          ? ({ kind: 'snapshot' } as const)
          : await readTranscript().then(
              page => ({ kind: 'page', page }) as const,
              () => ({ kind: 'failed' }) as const
            )

        const page = hydration.kind === 'page' ? hydration.page : null

        const attachedStoredId =
          resumed.info?.stored_session_id || resumed.session_key || resumed.resumed || storedSessionId

        const early = page?.messages.length
          ? await graftTranscriptPage(page, baseline, storedSessionId, readOwner)
          : null

        const reread = early
          ? await rereadPageAfterResumeBarrier(resumed, early, storedSessionId, readOwner)
          : null

        const tail = (reread?.page ?? early)?.transcript ?? []

        const currentTile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

        if (isSessionRemovalPending(storedSessionId) || (tile && !currentTile)) {
          return runtimeId
        }

        const currentState = states.get(runtimeId)
        const readEpoch = liveAtRead?.transcriptAuthorityEpoch ?? 0
        const currentEpoch = currentState?.transcriptAuthorityEpoch ?? 0

        // The first session.info may bind the attached runtime to its stored id.
        // That single transition is part of attachment, not a lineage change.
        const firstStoredBinding =
          !liveAtRead?.storedSessionId &&
          currentState?.storedSessionId === attachedStoredId &&
          currentEpoch === readEpoch + 1

        if (
          attachment?.isCurrent() === false ||
          bindingGeneration.current !== generation ||
          states !== sessionStateByRuntimeIdRef.current ||
          currentTile?.ownerRoute !== tile?.ownerRoute ||
          currentTile?.ownerProfile !== tile?.ownerProfile ||
          (currentState?.storedSessionId &&
            currentState.storedSessionId !== storedSessionId &&
            currentState.storedSessionId !== attachedStoredId) ||
          (currentEpoch !== readEpoch && !firstStoredBinding)
        ) {
          throw new Error('Session binding changed while loading the transcript')
        }
        const currentBinding = boundTileRuntimeId(runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef, storedSessionId)

        // Another resume/rebind won while this request was in flight. Do not
        // publish the older response into the runtime the tile now owns.
        if (currentBinding && currentBinding !== existing && currentBinding !== runtimeId) {
          return currentBinding
        }

        // A reconnect clears the binding, not the old pane. Never trade that
        // pane for an empty new runtime if REST timed out and the resume omitted
        // history. The pane keeps its prior slice and offers its normal Retry.
        if (missingTileHistory(options?.requireTranscript, tail.length, resumed.messages?.length)) {
          return populatedTileOrThrow(currentBinding, runtimeId, storedSessionId, sessionStateByRuntimeIdRef.current.get(runtimeId))
        }

        if (
          hydration.kind === 'failed' && (foreignRuntime || !currentState?.messages.length) &&
          !scopedBaseline.length && !resumed.messages?.length
        ) {
          throw new Error('Could not load the session transcript')
        }

        const info = resumed?.info

        // Clear before publishing (an eviction this publish triggers re-marks the chat),
        // and only when history came back: an empty resume leaves the chat to reload.
        if (!missingTileHistory(true, tail.length, resumed.messages?.length)) {
          clearTranscriptReleased(runtimeId)
        }

        updateSessionState(
          runtimeId,
          state => {
            const baselineState = foreignRuntime ? undefined : (cached ?? statesAtResumeStart.get(runtimeId))
            const baselineMessages = baselineState?.messages ?? scopedBaseline
            const previousMessages = state.messages.length > 0 ? state.messages : baselineMessages
            const busyChangedWhileResuming = busyChangedDuringResume(state, baselineState)
            const running = resolveResumedBusy(resumed.running ?? info?.running, busyChangedWhileResuming)
            const messages = resolveResumedTileMessages({
              authoritativeSnapshot,
              baselineMessages: !authoritativeSnapshot ? baseline : baselineMessages,
              cachedStreamId: !authoritativeSnapshot ? liveAtRead?.streamId : baselineState?.streamId,
              prefetchedMessages: tail.length > 0 ? tail : toChatMessages(resumed.messages ?? []),
              previousMessages,
              resumedMessages: toChatMessages(resumed.messages ?? []),
              resumeRequestBaselineMessages: scopedBaseline,
              running,
              stateStreamId: state.streamId
            })

            // REST only supplies transcript content. State received while it
            // was pending already owns the live turn and model metadata.
            if (!authoritativeSnapshot && currentState !== liveAtRead) {
              return { ...state, messages }
            }
            const resumedTurnStartedAt =
              typeof resumed.turn_started_at === 'number' && resumed.turn_started_at > 0
                ? resumed.turn_started_at * 1000
                : null

            return {
              // The deferred build reports the session's own effort later (#79807).
              ...markReasoningEffortPending(state),
              ...tileResumeRuntimeFields(info, state, runtimeId, owner),
              owner: owner ?? state.owner,
              awaitingResponse: running && !resumed.inflight?.assistant,
              busy: running,
              turnLive: running,
              turnStartedAt: running ? (resumedTurnStartedAt ?? state.turnStartedAt ?? Date.now()) : null,
              ...(running ? {} : { streamId: null }),
              messages: running ? rearmRunningToolTail(messages) : messages
            }
          },
          storedSessionId,
          attachment
        )

        return runtimeId
      },
      submitToSession: async (runtimeId, text) => {
        const storedSessionId = storedSessionIdForRuntime(runtimeId)

        // A cron run's write gate is re-evaluated against its authoritative
        // row before the send (#88443) — the same gate as the primary chat's
        // `submit`, so a verdict never latches and a restored tile is gated.
        if (storedSessionId && !isReadOnlyRuntimeId(runtimeId)) {
          await refreshCronRunWriteGate(storedSessionId, id =>
            ownerForStoredSession(id).then(owner => getSession(id, profileScopeForSessionOwner(owner)))
          )
        }

        // A read-only stored-transcript tile has no live runtime to submit
        // into (#94724), and a never-closed cron run the scheduler no longer
        // owns (#88443) stays closed to writes when it is opened as a tile.
        // Refuse with the explanation instead of minting a misrouted prompt.
        if (isReadOnlyRuntimeId(runtimeId) || isStoredTranscriptReadOnly(storedSessionId)) {
          notify({ kind: 'info', message: translateNow('desktop.readOnlyTranscriptSendBlocked') })

          return { runtimeSessionId: runtimeId, storedSessionId: null }
        }

        const routedRequest = storedSessionId
          ? <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) =>
              requestForStoredSession<T>(storedSessionId, method, params ?? {}, timeoutMs)
          : requestGateway

        let acceptedRuntimeId = runtimeId

        await withSessionNotFoundResume(
          runtimeId,
          storedSessionId,
          liveId => routedRequest('prompt.submit', { session_id: liveId, text }, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS),
          {
            requestGateway: routedRequest,
            onRecovered: (recoveredId, attachment) => {
              acceptedRuntimeId = recoveredId
              rebindTileRuntime(runtimeId)(recoveredId, attachment)
            }
          }
        )

        // Counted once taken (noteSentMessage), from the tile that took it.
        const sentFrom = $sessionTiles.get().find(tile => tile.runtimeId === acceptedRuntimeId)
        noteSentMessage(sentFrom?.workspaceMode ?? 'sessions')

        return {
          runtimeSessionId: acceptedRuntimeId,
          // The durable binding for the accepted runtime — the only proof the
          // requested stored session is what actually took the prompt.
          storedSessionId: storedSessionIdForRuntime(acceptedRuntimeId) ?? null
        }
      },
      updateSession: (...args) => updateSessionState(...args)
    }))
  }, [
    archiveSession,
    branchLoadedSession,
    branchStoredSession,
    executeSlashCommand,
    removeSession,
    requestGateway,
    runtimeIdByStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    updateSessionState
  ])
}

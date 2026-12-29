/**
 * Prompt actions for a SESSION TILE — the same verbs the primary chat wires
 * (submit incl. slash, cancel, steer, edit, reload, restore, branch-hide
 * sync), targeted at the tile's session instead of the active one. State
 * writes go through the delegate's `updateSession` (the wiring cache), so
 * the cache, the primary view, and every tile mirror stay one truth; view
 * concerns (busy pill, transcript) reach the tile via its `$sessionStates`
 * slice — never the global `$busy`/`$messages`.
 */

import type { AppendMessage, ThreadMessage } from '@assistant-ui/react'
import { isUndeliveredCorrectionRefusal } from '@hermes/shared'
import { useCallback, useMemo, useRef } from 'react'

import { refusesParams } from '@/api/method-wire-rules'
import type { ClientSessionState, SessionRedirectResponse } from '@/app/types'
import type { WorkspaceMode } from '@/contrib/types'
import { useI18n } from '@/i18n'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { isSlashCommandText, sentAttachmentRefs } from '@/lib/chat-runtime'
import { rejectsSlashAttachments } from '@/lib/desktop-slash-commands'
import { triggerHaptic } from '@/lib/haptics'
import { isGatewayStagedKind } from '@/lib/media-attachments'
import type { VoiceAside } from '@/lib/voice-aside'
import type { ComposerAttachment, ComposerAttachmentPatch } from '@/store/composer'
import { serverOwnsComposerQueue } from '@/store/composer-queue'
import { resetSessionBackground } from '@/store/composer-status'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import { clearPreviewArtifacts } from '@/store/preview-status'
import { isReadOnlyRuntimeId, isStoredTranscriptReadOnly } from '@/store/read-only-transcript'
import { $sessions, knownSessionOwner, ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import {
  requestForSessionProfile,
  type SessionOwnerScope,
  type SessionProfileRoute
} from '@/store/session-request-router'
import {
  $sessionStates,
  $sessionTiles,
  isSessionRemote,
  patchSessionTile,
  sessionTileDelegate,
  sessionTileOwnerRoute
} from '@/store/session-states'
import { broadcastSessionsChanged } from '@/store/session-sync'
import { flushStreamDeltas } from '@/store/stream-delta-flush'
import { clearSessionTodos } from '@/store/todos'
import type { SessionInfo } from '@/types/hermes'

import type { GatewayRequester } from '../contrib/types'
import { uploadComposerAttachment } from '../session/hooks/use-prompt-actions'
import { isStaleTargetError } from '../session/hooks/use-prompt-actions'
import {
  applyBranchVisibility,
  applyReloadOptimistic,
  applyRewindOptimistic,
  deepCutConfirmRequest,
  durableRowIdsForRebind,
  planConfirmedEdit,
  planConfirmedReload,
  planRestore,
  rebindSurvivorRowIds,
  revalidateEditPlan,
  type RewindInterrupt,
  runRewindSubmit,
  sealAcceptedCorrection,
  type SurvivorUserRowIds
} from '../session/hooks/use-prompt-actions/rewind'
import { stageSteerImages } from '../session/hooks/use-prompt-actions/steer-images'
import {
  beginStop,
  claimStopRetry,
  clearStoppedTurnPanels,
  finishStop,
  offerStopRetry,
  revertStoppedTurn,
  stopHoldNotStored,
  stopInterruptParams
} from '../session/hooks/use-prompt-actions/stop-turn'
import { useSubmitPrompt } from '../session/hooks/use-prompt-actions/submit'
import { noteImageSteer } from '../session/hooks/use-prompt-actions/unread-steers'
import {
  isDeepTruncateRefusal,
  markSessionRecentlyInterrupted,
  shouldInterruptBeforeRewind,
  type SubmitTextOptions,
  withSessionNotFoundResume
} from '../session/hooks/use-prompt-actions/utils'
import { bindAcceptedCorrection } from '../session/hooks/use-session-actions/optimistic-user-dedup'
import { upsertOptimisticSession } from '../session/hooks/use-session-actions/utils'

import type { ComposerScope } from './composer/scope'

/**
 * List a tile's session in the sidebar/tab strip on its first send.
 *
 * A ⌘T tab's session is created UNLISTED (see `openNewSessionTile`), so it has
 * no `$sessions` row until its first turn persists and a refresh surfaces it —
 * for that whole first exchange the tab and the sidebar read "New session".
 * ⌘N has no such gap: its session is created per-send and seeded with the
 * user's text as the row preview. Seeding the same way here names the session
 * within the first message; the server's auto-title supersedes it once the turn
 * completes.
 *
 * No-ops on empty text and on a session that is already listed, so re-sends
 * never clobber a real title with a raw message preview.
 */
export function listTileSessionRow(deps: {
  cwd?: string
  model?: string
  preview: string
  runtimeId: string
  sessions: readonly SessionInfo[]
  storedSessionId: string
  workspaceMode?: WorkspaceMode
}): boolean {
  // Bot Mode tabs mirror hidden relationship chats (canonical Bot Chats stay
  // off the Sessions list by design — the bot row is the only door), so a
  // first send must not seed a flagless row the refresh keep-list would then
  // hold forever (#113273).
  if (deps.workspaceMode === 'bots') {
    return false
  }

  const preview = deps.preview.trim()

  if (!preview || deps.sessions.some(session => sessionMatchesStoredId(session, deps.storedSessionId))) {
    return false
  }

  const knownOwner =
    sessionTileOwnerRoute(deps.storedSessionId) ?? knownSessionOwner(deps.sessions, deps.storedSessionId)

  const ownerRoute: SessionProfileRoute | undefined =
    knownOwner && typeof knownOwner === 'object' ? knownOwner : undefined

  upsertOptimisticSession(
    { info: { cwd: deps.cwd, model: deps.model }, session_id: deps.runtimeId, stored_session_id: deps.storedSessionId },
    deps.storedSessionId,
    null,
    preview,
    null,
    undefined,
    ownerRoute
  )
  broadcastSessionsChanged()

  return true
}

interface SessionTileActionsArgs {
  requestGateway: GatewayRequester
  runtimeId: string
  scope: ComposerScope
  storedSessionId: string
}

export function useSessionTileActions({ requestGateway, runtimeId, scope, storedSessionId }: SessionTileActionsArgs) {
  const { t } = useI18n()
  const copy = t.desktop

  const runtimeIdRef = useRef(runtimeId)
  runtimeIdRef.current = runtimeId
  const storedIdRef = useRef(storedSessionId)
  storedIdRef.current = storedSessionId
  // A tile IS its session (see the comment on the useSubmitPrompt call below)
  // A tile owns one stable stored/runtime pair, so seed the shared ownership
  // cache explicitly rather than relying on the primary route cache.
  const runtimeIdByStoredSessionIdRef = useRef(new Map([[storedSessionId, runtimeId]]))
  runtimeIdByStoredSessionIdRef.current.set(storedSessionId, runtimeId)

  const bindRecoveredRuntime = useCallback((recoveredId: string) => {
    const storedId = storedIdRef.current

    runtimeIdRef.current = recoveredId
    runtimeIdByStoredSessionIdRef.current.set(storedId, recoveredId)
    patchSessionTile(storedId, { error: undefined, runtimeId: recoveredId })
  }, [])

  // Tile busy tracks the SESSION state, never the global $busy — and it must
  // read LIVE. A render-time snapshot goes stale (this hook's host doesn't
  // re-render on busy edges), and a stale `true` silently blocks every
  // subsequent submit ("tile only sends one message"). The setter is a no-op:
  // session state owns busy; submit's optimistic writes flow through
  // updateSession.
  const busyRef = useMemo(
    () =>
      ({
        get current() {
          return $sessionStates.get()[runtimeIdRef.current]?.busy ?? false
        },
        set current(_value: boolean) {
          // Owned by session state.
        }
      }) as { current: boolean },
    []
  )

  const update = useCallback(
    (updater: (state: ClientSessionState) => ClientSessionState) =>
      sessionTileDelegate()?.updateSession(runtimeIdRef.current, updater),
    []
  )

  const readState = useCallback(() => $sessionStates.get()[runtimeIdRef.current], [])
  const readMessages = useCallback(() => readState()?.messages ?? [], [readState])

  // Tile session RPCs must follow the tile's composite owner even when the
  // active gateway has moved to a same-named profile on another source.
  const requestSessionGateway = useCallback(
    <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal) => {
      const knownOwner: SessionOwnerScope =
        sessionTileOwnerRoute(storedIdRef.current) ?? knownSessionOwner(ownerLookupSessionRows(), storedIdRef.current)

      // A bare profile is the legacy/unknown tile shape. Preserve its ambient
      // behavior; only a composite route is strong enough to retarget a tile
      // across same-named sources.
      const owner: SessionOwnerScope = knownOwner && typeof knownOwner === 'object' ? knownOwner : undefined

      return requestForSessionProfile<T>(owner, requestGateway, method, params ?? {}, timeoutMs, signal)
    },
    [requestGateway]
  )

  // A ⌘T tab's session is unlisted until its first turn persists — seed the
  // row from the user's first message so the tab and sidebar name it right
  // away (see listTileSessionRow).
  const listTileSession = useCallback((preview: string) => {
    const runtimeId = runtimeIdRef.current
    const state = $sessionStates.get()[runtimeId]

    listTileSessionRow({
      cwd: state?.cwd,
      model: state?.model,
      preview,
      runtimeId,
      sessions: $sessions.get(),
      storedSessionId: storedIdRef.current,
      workspaceMode: $sessionTiles.get().find(tile => tile.storedSessionId === storedIdRef.current)?.workspaceMode
    })
  }, [])

  // Tile-side attachment staging: same upload rules as the primary submit
  // (skip synced/pathless, byte-upload files+images), against the tile scope.
  const syncAttachmentsForSubmit = useCallback(
    async (
      sessionId: string,
      attachments: ComposerAttachment[],
      options: { updateComposerAttachments?: boolean } = {}
    ): Promise<{ attachments: ComposerAttachment[]; sessionId: string }> => {
      const remote = isSessionRemote(storedIdRef.current ?? sessionId)
      let liveSessionId = sessionId
      const synced: ComposerAttachment[] = []

      // A tile owns its own runtime binding, so a recovery here rebinds the
      // tile's ref rather than the foreground session's.
      const onSessionRecovered = (recoveredId: string) => {
        liveSessionId = recoveredId
        bindRecoveredRuntime(recoveredId)
      }

      for (const attachment of attachments) {
        if (!attachment.path || attachment.attachedSessionId === liveSessionId) {
          synced.push(attachment)

          continue
        }

        if (isGatewayStagedKind(attachment.kind)) {
          const next = await uploadComposerAttachment(attachment, {
            backendCwd: readState()?.cwd,
            remote,
            requestGateway: requestSessionGateway,
            sessionId: liveSessionId,
            storedSessionId: storedIdRef.current,
            onSessionRecovered
          })

          if (options.updateComposerAttachments ?? true) {
            if (attachment.occurrenceId) {
              // Merge staging into the latest state for this exact tile-chip
              // occurrence. A preview may complete while upload is pending,
              // and remove + same-path reattach must not receive stale staging.
              scope.attachments.updateIfCurrent(attachment, {
                attachedSessionId: next.attachedSessionId,
                label: next.label,
                path: next.path,
                mime: next.mime,
                refText: next.refText,
                stagedUpload: next.stagedUpload,
                uploadState: next.uploadState
              })
            } else {
              scope.attachments.update(next)
            }
          }

          synced.push(next)

          continue
        }

        synced.push(attachment)
      }

      return { attachments: synced, sessionId: liveSessionId }
    },
    [bindRecoveredRuntime, readState, requestSessionGateway, scope.attachments]
  )

  // The REAL submit pipeline with tile seams: session always exists, and the
  // scope's writers replace the global view/attachment writes.
  // One set of seams per bound session: the pipeline's callback is keyed on every one of them, so
  // inline ones made a new `submitText` on each render and redrew a hidden tab's whole chat.
  const seams = useMemo(
    () => ({
      createBackendSessionForSend: async () => runtimeIdRef.current,
      getRoutedStoredSessionId: () => storedIdRef.current,
      getRuntimeIdForStoredSession: (storedId: string) =>
        storedId === storedIdRef.current ? runtimeIdRef.current : null,
      // A tile IS its session — no route to abandon, so the create-abort guard's
      // token is a stable constant (the guard never trips for a tile).
      getRouteToken: () => runtimeId,
      // Tile ids are always bound before this hook mounts, so routed recovery is
      // unreachable here; keep the shared submit contract explicit.
      resumeStoredSession: () => undefined,
      updateSessionState: (sessionId: string, updater: (state: ClientSessionState) => ClientSessionState) =>
        sessionTileDelegate()!.updateSession(sessionId, updater),
      scope: {
        removeAttachments: (attachments: readonly ComposerAttachment[]) =>
          scope.attachments.removeOccurrences(attachments),
        patchAttachment: (expected: ComposerAttachment, patch: ComposerAttachmentPatch) =>
          void scope.attachments.updateIfCurrent(expected, patch),
        readAttachments: () => scope.attachments.$attachments.get(),
        // Busy/messages flow through updateSession -> the tile's state slice;
        // the primary view atoms must never see a tile turn.
        setAwaitingResponse: () => undefined,
        setBusy: () => undefined,
        setMessages: () => undefined
      }
    }),
    [runtimeId, scope.attachments]
  )

  const submitPromptText = useSubmitPrompt({
    ...seams,
    activeSessionIdRef: runtimeIdRef,
    busyRef,
    copy,
    onRuntimeRecovered: bindRecoveredRuntime,
    requestGateway: requestSessionGateway,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionIdRef: storedIdRef,
    syncAttachmentsForSubmit
  })

  const submitText = useCallback(
    async (rawText: string, options?: SubmitTextOptions) => {
      const visibleText = rawText.trim()
      const attachments = options?.attachments ?? scope.attachments.$attachments.get()

      listTileSession(visibleText)

      if (options?.displayKind !== 'hidden' && isSlashCommandText(visibleText)) {
        if (attachments.length && rejectsSlashAttachments(visibleText)) {
          notify({
            kind: 'warning',
            title: copy.slashCommandIgnoredTitle,
            message: copy.slashCommandIgnoredBody
          })

          return false
        }

        triggerHaptic('selection')
        const delegate = sessionTileDelegate()

        if (!delegate) {
          return false
        }

        const accepted = await delegate.executeSlash(visibleText, runtimeIdRef.current, {
          ...options,
          attachments,
          storedSessionId: storedIdRef.current,
          submitSlashPrompt: submitPromptText,
          syncSlashAttachments: syncAttachmentsForSubmit
        })

        return accepted !== false
      }

      return await submitPromptText(rawText, options)
    },
    [copy, listTileSession, scope.attachments.$attachments, submitPromptText, syncAttachmentsForSubmit]
  )

  const cancelRun = useCallback(async (intent?: 'advance') => {
    const sessionId = runtimeIdRef.current

    // Frontend busy clears immediately; gateway wind-down can lag (#83855).
    markSessionRecentlyInterrupted(sessionId)
    flushStreamDeltas(sessionId)

    // The main chat's Stop, exactly (stop-turn.ts): the turn ends, its background processes and
    // subagents do not.
    const attempt = beginStop(sessionId, update)
    const storedSessionId = storedIdRef.current

    try {
      const { result: reply } = await withSessionNotFoundResume(
        sessionId,
        storedSessionId,
        liveId =>
          requestSessionGateway('session.interrupt', stopInterruptParams(liveId, [storedSessionId, sessionId], intent)),
        {
          requestGateway: requestSessionGateway,
          onRecovered: bindRecoveredRuntime
        }
      )

      if (stopHoldNotStored(reply)) {
        notify({ kind: 'warning', message: copy.stopHoldNotStored })
      }

      // A new send while the Stop was pending owns the tile now: leave its panels.
      if (finishStop(attempt, readState())) {
        clearStoppedTurnPanels(sessionId)
      }
    } catch (err) {
      const { before, stopped } = attempt
      let retry = false

      // The agent is still working: the tile reads running again, with a Retry for that same turn
      // only. Not when the turn settled (or another Stop began) meanwhile: that state is newer.
      if (finishStop(attempt, readState()) && before && stopped) {
        const reverted = update(current => revertStoppedTurn(current, before, stopped))
        retry = offerStopRetry(attempt, reverted)
      }

      const onRetry = () => {
        // A tile rebound to another runtime since the refusal shows another chat's turn.
        const current = runtimeIdRef.current === sessionId ? update(state => state) : undefined

        if (claimStopRetry(attempt, current)) {
          void cancelRunRef.current(intent)
        }
      }

      notifyError(err, copy.stopFailed, retry ? { action: { label: copy.stopRetry, onClick: onRetry } } : {})
    }
  }, [bindRecoveredRuntime, copy.stopFailed, copy.stopHoldNotStored, copy.stopRetry, readState, requestSessionGateway, update])

  const cancelRunRef = useRef(cancelRun)
  cancelRunRef.current = cancelRun

  // A hidden note mid-turn rides session.steer into the model's next tool
  // result: no optimistic bubble, no user turn. The main composer has the same
  // primitive in use-prompt-actions.
  const injectHiddenPrompt = useCallback(
    async (rawText: string, voiceAside?: VoiceAside): Promise<boolean> => {
      const text = rawText.trim()
      const sessionId = runtimeIdRef.current

      if (!text || !sessionId) {
        return false
      }

      try {
        const { result } = await withSessionNotFoundResume(
          sessionId,
          storedIdRef.current,
          liveId =>
            requestSessionGateway<{ status?: string }>('session.steer', {
              session_id: liveId,
              text,
              ...(voiceAside && { voice_aside: voiceAside })
            }),
          {
            requestGateway: requestSessionGateway,
            onRecovered: bindRecoveredRuntime
          }
        )

        return result?.status === 'queued'
      } catch {
        return false
      }
    },
    [bindRecoveredRuntime, requestSessionGateway]
  )

  const steerPrompt = useCallback(
    async (
      rawText: string,
      mode: 'interrupt' | 'steer' = 'interrupt',
      voiceAside?: VoiceAside,
      images: ComposerAttachment[] = [],
      onUnread?: (queueKey: string) => void
    ): Promise<boolean> => {
      const text = rawText.trim()
      const sessionId = runtimeIdRef.current

      if ((!text && !images.length) || !sessionId) {
        return false
      }

      // As in the main chat (use-prompt-actions redirectPrompt): an older `hermes serve` would send a
      // staged image again with the next prompt.
      if (images.length && !serverOwnsComposerQueue(storedIdRef.current ?? sessionId)) {
        return false
      }

      const messageId = `user-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`

      const mutate = (updater: (state: ClientSessionState) => ClientSessionState) =>
        sessionTileDelegate()?.updateSession(sessionId, updater)

      const attachmentRefs = sentAttachmentRefs(images)

      // Reserve the correction's arrival position without sealing the stream.
      // Deltas arriving during a refused RPC must keep their live bubble.
      mutate(state => {
        const message = {
          id: messageId,
          role: 'user' as const,
          parts: [textPart(text)],
          ...(attachmentRefs.length && { attachmentRefs }),
          ...(voiceAside && { voiceAside: true as const })
        }

        return { ...state, messages: [...state.messages, message] }
      })

      const discardOptimisticMessage = () =>
        mutate(state => ({
          ...state,
          messages: state.messages.filter(message => message.id !== messageId)
        }))

      const moveOptimisticMessageToEnd = () =>
        mutate(state => {
          const message = state.messages.find(candidate => candidate.id === messageId)

          return message
            ? { ...state, messages: [...state.messages.filter(candidate => candidate.id !== messageId), message] }
            : state
        })

      try {
        const { result } = await withSessionNotFoundResume(
          sessionId,
          storedIdRef.current,
          async liveId => {
            const staged = images.length
              ? await stageSteerImages({
                  images,
                  onStaged: refs =>
                    mutate(state => ({
                      ...state,
                      messages: state.messages.map(row =>
                        row.id === messageId ? { ...row, attachmentRefs: refs } : row
                      )
                    })),
                  requestGateway: requestSessionGateway,
                  sessionId: liveId,
                  storedSessionId: storedIdRef.current,
                  sync: syncAttachmentsForSubmit,
                  text
                })
              : { session_id: liveId, text }

            // Not staged: nothing was sent, and the composer queues the message.
            return staged
              ? requestSessionGateway<SessionRedirectResponse>(
                  mode === 'steer' ? 'session.steer' : 'session.redirect',
                  { ...staged, ...(voiceAside && { voice_aside: voiceAside }) }
                )
              : null
          },
          {
            requestGateway: requestSessionGateway,
            onRecovered: bindRecoveredRuntime
          }
        )

        if (result?.status === 'redirected' || result?.status === 'queued') {
          mutate(state => bindAcceptedCorrection(state, messageId, result.submission_id))

          if (onUnread) {
            const [runtimeId, storedSessionId] = [runtimeIdRef.current ?? sessionId, storedIdRef.current]
            noteImageSteer({ bubbleId: messageId, onUnread, runtimeId, storedSessionId, submissionId: result.submission_id })
          }
        }

        if (result?.status === 'redirected') {
          if (mode === 'interrupt') {
            flushStreamDeltas(sessionId)
            mutate(state => sealAcceptedCorrection(state, messageId))
          }

          triggerHaptic('submit')

          return true
        }

        if (result?.status === 'queued') {
          // A redirect queued in the build window is the next turn; an
          // accepted steer joins this one after its running tool.
          if (mode === 'steer') {
            flushStreamDeltas(sessionId)
            mutate(state => sealAcceptedCorrection(state, messageId, { keepRunningTools: true }))
          } else {
            moveOptimisticMessageToEnd()
          }

          triggerHaptic('submit')

          return true
        }
      } catch (err) {
        discardOptimisticMessage()

        // Refused before any agent saw it: the composer re-queues the words (#141644).
        // A gateway older than image steers refuses the `attachments` key the same way.
        if (isUndeliveredCorrectionRefusal(err) || (images.length && refusesParams(err))) {
          return false
        }

        notifyError(err, copy.promptFailed)
        throw err
      }

      discardOptimisticMessage()

      return false
    },
    [bindRecoveredRuntime, copy.promptFailed, requestSessionGateway, syncAttachmentsForSubmit]
  )

  // Rewind primitive (interrupt-first for live turns, busy-retry) — shared with
  // the primary chat so the two can't diverge.
  const submitRewind = useCallback(
    (
      text: string,
      truncateOrdinal: number | undefined,
      interruptFirst: RewindInterrupt,
      truncateMessageId?: string,
      truncateRowId?: number,
      sourceText?: string,
      rebindRowIds?: readonly number[],
      confirmDeepTruncate?: boolean,
      submissionId?: string,
      attachmentRefs?: readonly string[]
    ) =>
      runRewindSubmit(
        requestSessionGateway,
        runtimeIdRef.current,
        text,
        truncateOrdinal,
        truncateMessageId,
        interruptFirst,
        {
          storedSessionId: storedIdRef.current,
          onSessionRecovered: bindRecoveredRuntime
        },
        truncateRowId,
        sourceText,
        rebindRowIds,
        confirmDeepTruncate,
        submissionId,
        attachmentRefs
      ),
    [bindRecoveredRuntime, requestSessionGateway]
  )

  // After a durable rewind the surviving bubbles' cached rowIds are stale (the
  // gateway re-inserted the kept prefix as new SQLite rows). Rebind them to the
  // authoritative post-rewrite ids so the NEXT rewind/edit/regenerate doesn't
  // send a dead id and get refused with 4018 (consecutive-rewind staleness,
  // #83202 review).
  const applySurvivorRowIds = useCallback(
    (survivorRowIds: SurvivorUserRowIds | undefined) => {
      if (!survivorRowIds) {
        return
      }

      update(state => ({ ...state, messages: rebindSurvivorRowIds(state.messages, survivorRowIds) }))
    },
    [update]
  )

  // answeredFor is internal (the 4033 re-run); assistant-ui calls onReload(parentId, config).
  const runReload = useCallback(
    async (parentId: string | null, answeredFor?: ChatMessage[]): Promise<void> => {
      const state = readState()
      const runtimeId = runtimeIdRef.current

      if (!state || state.busy || isReadOnlyRuntimeId(runtimeId) || isStoredTranscriptReadOnly(storedIdRef.current)) {
        return
      }

      const confirmDeep = () => confirm(deepCutConfirmRequest(t.assistant.thread))
      // The user's answer to a 4033 covers only the transcript they answered for: any change asks again.
      const forceDeep = answeredFor !== undefined && answeredFor === state.messages
      const planned = await planConfirmedReload(state.messages, parentId, forceDeep ? async () => true : confirmDeep)
      const plan = planned && forceDeep ? { ...planned, confirmDeepTruncate: true } : planned
      const after = readState()

      // The confirm is a wait of user length: a turn that started or output that landed meanwhile
      // makes the plan (and the rollback snapshot) stale, so drop it rather than cut a live turn.
      if (!plan || !after || after.busy || after.messages !== state.messages) {
        return
      }

      const messages = state.messages

      update(current => applyReloadOptimistic(current, plan))

      try {
        // Recovery for a dead runtime id rides inside submitRewind →
        // runRewindSubmit (withSessionNotFoundResume + runtime rebind), so the
        // PR-era inline prompt.submit wrapper is superseded on current main.
        applySurvivorRowIds(
          await submitRewind(
            plan.text,
            plan.truncateOrdinal,
            'never',
            plan.truncateMessageId,
            plan.truncateRowId,
            plan.sourceText,
            durableRowIdsForRebind(messages),
            plan.confirmDeepTruncate,
            plan.submissionId,
            plan.attachmentRefs
          )
        )
      } catch (err) {
        // Mirror the primary-chat reload catch: optimistic hide/truncate
        // must roll back when the submit is rejected (#95745).
        update(current => ({
          ...current,
          busy: false,
          awaitingResponse: false,
          turnLive: false,
          turnStartedAt: null,
          messages
        }))

        if (!isDeepTruncateRefusal(err) || plan.confirmDeepTruncate) {
          notifyError(err, copy.regenerateFailed)
        } else if ((await confirmDeep()) && runtimeIdRef.current === runtimeId) {
          // Re-run from the top: the session is re-read and re-validated after this wait. The answer
          // belongs to this runtime: a rebind during the dialog drops it.
          await runReloadRef.current(parentId, messages)
        }
      }
    },
    [applySurvivorRowIds, copy.regenerateFailed, readState, submitRewind, t, update]
  )

  const runReloadRef = useRef(runReload)
  runReloadRef.current = runReload
  const reloadFromMessage = useCallback((parentId: string | null) => runReload(parentId), [runReload])

  const restoreToMessage = useCallback(
    async (messageId: string, target?: { text?: string; userOrdinal?: number | null }) => {
      const sessionId = runtimeIdRef.current
      const messages = readMessages()
      const plan = planRestore(messages, messageId, target)

      clearSessionTodos(sessionId)
      resetSessionBackground(sessionId)
      clearPreviewArtifacts(sessionId)

      const interruptFirst = shouldInterruptBeforeRewind({
        busy: readState()?.busy ?? false,
        sessionId
      })

      update(state => applyRewindOptimistic(state, plan.sourceIndex, plan.restoredMessage))

      try {
        applySurvivorRowIds(
          await submitRewind(
            plan.text,
            plan.truncateOrdinal,
            interruptFirst,
            plan.truncateMessageId,
            plan.truncateRowId,
            plan.sourceText,
            durableRowIdsForRebind(messages),
            true,
            plan.submissionId,
            plan.attachmentRefs
          )
        )
      } catch (err) {
        // Same stale-target hazard as the primary chat's restore (#107593): a
        // tile's cached durable row ids go stale after optimistic sends, resume
        // drift, or session.branch remapping, and the gateway refuses with 4018.
        // Mirror edit's recovery: refresh the transcript from the stored
        // session, recompute the restore plan against fresh history, retry once.
        if ((plan.truncateMessageId || plan.truncateRowId !== undefined) && isStaleTargetError(err)) {
          try {
            const refreshed = await sessionTileDelegate()!.resumeTile(storedIdRef.current, {
              refreshTranscript: true
            })

            if (typeof refreshed === 'string' && refreshed && refreshed !== sessionId) {
              runtimeIdRef.current = refreshed
            }

            const freshMessages = readMessages()

            const retryPlan = planRestore(freshMessages, messageId, {
              text: target?.text ?? plan.sourceText,
              userOrdinal: target?.userOrdinal ?? plan.truncateOrdinal
            })

            if (retryPlan.truncateMessageId || retryPlan.truncateRowId !== undefined) {
              applySurvivorRowIds(
                await submitRewind(
                  retryPlan.text,
                  retryPlan.truncateOrdinal,
                  interruptFirst,
                  retryPlan.truncateMessageId,
                  retryPlan.truncateRowId,
                  retryPlan.sourceText,
                  durableRowIdsForRebind(freshMessages),
                  true,
                  retryPlan.submissionId,
                  retryPlan.attachmentRefs
                )
              )

              return
            }
          } catch {
            // Fall through to the rollback below: the optimistic truncation
            // must never survive a failed retry.
          }
        }

        update(state => ({
          ...state,
          busy: false,
          awaitingResponse: false,
          turnLive: false,
          turnStartedAt: null,
          messages
        }))
        throw err
      }
    },
    [applySurvivorRowIds, readMessages, readState, submitRewind, update]
  )

  const runEdit = useCallback(
    async (edited: AppendMessage, answeredFor?: ChatMessage[]): Promise<void> => {
      const planning = readMessages()
      const runtimeAtPlan = runtimeIdRef.current
      const confirmDeep = () => confirm(deepCutConfirmRequest(t.assistant.thread))
      const forceDeep = answeredFor !== undefined && answeredFor === planning
      const planned = await planConfirmedEdit(planning, edited, forceDeep ? async () => true : confirmDeep)
      const forced = planned && forceDeep ? { ...planned, confirmDeepTruncate: true } : planned

      // A confirm is a wait of user length: an answer given after a runtime rebind is not for this one.
      if (!forced || runtimeIdRef.current !== runtimeAtPlan) {
        return
      }

      // Same re-aim as the primary edit: a stream may have grown the transcript during the confirm.
      const messages = forced.confirmDeepTruncate ? readMessages() : planning
      const plan = messages === planning ? forced : revalidateEditPlan(forced, planning, messages, edited)

      if (!plan) {
        // The edited turn moved while the confirm was open: nothing was sent.
        notify({ kind: 'warning', message: copy.editFailed })

        return
      }

      const sessionId = runtimeIdRef.current

      clearSessionTodos(sessionId)
      resetSessionBackground(sessionId)
      clearPreviewArtifacts(sessionId)

      const interruptFirst = shouldInterruptBeforeRewind({
        busy: readState()?.busy ?? false,
        sessionId
      })

      update(state => applyRewindOptimistic(state, plan.sourceIndex, plan.editedMessage))

      try {
        applySurvivorRowIds(
          await submitRewind(
            plan.text,
            plan.truncateOrdinal,
            interruptFirst,
            plan.truncateMessageId,
            plan.truncateRowId,
            plan.sourceText,
            durableRowIdsForRebind(messages),
            plan.confirmDeepTruncate,
            plan.submissionId,
            plan.attachmentRefs
          )
        )
      } catch (err) {
        update(state => ({
          ...state,
          busy: false,
          awaitingResponse: false,
          turnLive: false,
          turnStartedAt: null,
          messages
        }))

        if (!isDeepTruncateRefusal(err) || plan.confirmDeepTruncate) {
          notifyError(err, copy.editFailed)
        } else if ((await confirmDeep()) && runtimeIdRef.current === sessionId) {
          // Re-run from the top: the session is re-read and re-validated after this wait. The answer
          // belongs to this runtime: a rebind during the dialog drops it.
          await runEditRef.current(edited, planning)
        }
      }
    },
    [applySurvivorRowIds, copy.editFailed, readMessages, readState, submitRewind, t, update]
  )

  const runEditRef = useRef(runEdit)
  runEditRef.current = runEdit
  const editMessage = useCallback((edited: AppendMessage) => runEdit(edited), [runEdit])

  // Branch-visibility sync (assistant-ui hides non-active branches).
  const handleThreadMessagesChange = useCallback(
    (nextMessages: readonly ThreadMessage[]) => update(state => applyBranchVisibility(state, nextMessages)),
    [update]
  )

  const dismissError = useCallback(
    (messageId: string) => {
      update(state => ({ ...state, messages: state.messages.filter(m => m.id !== messageId) }))
    },
    [update]
  )

  const branchInNewChat = useCallback(
    (messageId: string, historyRowId?: null | number) =>
      sessionTileDelegate()?.branchSessionAtMessage(
        storedIdRef.current,
        runtimeIdRef.current,
        messageId,
        historyRowId
      ) ?? Promise.resolve(false),
    []
  )

  return useMemo(
    () => ({
      branchInNewChat,
      cancelRun,
      dismissError,
      editMessage,
      handleThreadMessagesChange,
      injectHiddenPrompt,
      reloadFromMessage,
      restoreToMessage,
      steerPrompt,
      submitText
    }),
    [
      branchInNewChat,
      cancelRun,
      dismissError,
      editMessage,
      handleThreadMessagesChange,
      injectHiddenPrompt,
      reloadFromMessage,
      restoreToMessage,
      steerPrompt,
      submitText
    ]
  )
}

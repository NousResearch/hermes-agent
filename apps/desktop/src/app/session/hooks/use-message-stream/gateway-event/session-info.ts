import { mergeUsage, usageFromTick } from '@hermes/shared'

import { finalizeInterruptedMessages } from '@/lib/chat-messages'
import { normalizePersonalityValue } from '@/lib/chat-runtime'
import { modelOptionsQueryKey, releaseCatalogPick } from '@/lib/model-options'
import { reconcileApprovalModeForOwner } from '@/store/approval-mode'
import { clearSettledClarifyRequest } from '@/store/clarify'
import { reconcileSessionCompacting } from '@/store/compaction'
import { refreshBackgroundProcesses } from '@/store/composer-status'
import { requestDesktopOnboardingForCredentialWarning } from '@/store/onboarding'
import { pendingSnapshotFence, reconcilePendingSubmissions } from '@/store/pending-submissions'
import { followActiveSessionCwd } from '@/store/projects'
import { clearAllPrompts } from '@/store/prompts'
import {
  $activeSessionId,
  $currentCwd,
  $currentModel,
  $currentProvider,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  applySessionTitle,
  sessionMatchesStoredId,
  setActiveSessionId,
  setCurrentBranch,
  setCurrentCwdTransient,
  setCurrentFastMode,
  setCurrentPersonality,
  setCurrentReasoningEffort,
  setCurrentReasoningEffortWire,
  setCurrentServiceTier,
  setCurrentUsage,
  setTerminalBackend,
  setWorkspaceCwdOwner,
  setYoloActive
} from '@/store/session'
import { reportInstallMethodWarning } from '@/store/updates'
import type { SessionMessage } from '@/types/hermes'

import type { ClientSessionState } from '../../../../types'
import {
  modelPickKey,
  noteAuthoritativeModel,
  noteHeldConfirmedPolicy,
  shouldHoldBackSessionInfoModel
} from '../../model-pick-ledger'
import { unsentMessageIndices } from '../../use-prompt-actions/utils'
import { transcriptRowIds } from '../../use-session-actions/pending-turn-identity'
import { sessionInfoApprovalOwner } from '../../use-session-actions/runtime-owner'
import { noteTurnSettled } from '../../use-session-actions/settled-turns'
import { isRowId, isTurnUserBubble } from '../receipt-user-rows'
import {
  applySessionInfoStatePatch,
  hasSessionInfoStatePatch,
  HELD_MODEL_PATCH_KEYS,
  monotonicRevision,
  PRE_TURN_LIVE_SETTLE_GRACE_MS,
  sessionInfoStatePatch,
  type SessionRuntimeStatePatch,
  STALE_REVISION_PATCH_KEYS,
  stripPatchKeys
} from '../utils'

import { payTurnEndReport, runningEdge } from './turn-end-report'
import type { GatewayEventContext } from './types'

function noteIdleSessionInfoSettled(
  sessionId: string,
  event: { execution_generation?: number },
  payload: { execution_generation?: number; running?: boolean } | undefined,
  nextBusy: boolean | undefined
): void {
  const identified =
    typeof event.execution_generation === 'number' || typeof payload?.execution_generation === 'number'

  if (identified && payload?.running === false && nextBusy === false) {
    noteTurnSettled(sessionId, false)
  }
}

/**
 * Whether a `session.info` payload's `stored_session_id` may be treated as the
 * selected conversation's, so its cwd and branch can be claimed for it
 * (#71254, #92888).
 *
 * Absent is not the same as different: the backend omits the id on a
 * not-yet-built (`lazy`) session, and refusing there would leave the workspace
 * marked un-owned for the rest of the conversation. That only reads as the
 * selection when the event is the pane's OWN runtime, though: an unscoped
 * event applies precisely when no session is active, and the fan-outs
 * (`broadcast_session_info`, the approvals loop) re-emit for every live
 * session at once, each with its own cwd. As an unconditional wildcard those
 * repoint `$currentCwd` and claim it for whatever is selected — nothing, in
 * the report this comes from — until the next release drops the claim again.
 * Hence `boundToPane`: with no binding there is no evidence, and no evidence
 * must not become an ownership claim.
 *
 * Matching goes through the lineage (`sessionMatchesStoredId`) so a
 * compression-rotated tip and the root a pinned-row selection may hold still
 * read as one conversation.
 */
function sessionInfoDescribesSelectedSession(storedSessionId: string | undefined, boundToPane: boolean): boolean {
  const infoStoredSessionId = storedSessionId?.trim() || null
  const selected = $selectedStoredSessionId.get() ?? null

  if (!infoStoredSessionId) {
    return boundToPane
  }

  // A named session cannot describe a fresh draft. Treating a null selection as
  // a wildcard let a background tile's `session.info` rehome the draft to the
  // tile's workspace.
  if (!selected) {
    return false
  }

  if (infoStoredSessionId === selected) {
    return true
  }

  // Either id may be the live tip or the lineage root, so ask whether ONE row
  // answers to both rather than assuming which side rotated.
  return $sessions
    .get()
    .some(session => sessionMatchesStoredId(session, infoStoredSessionId) && sessionMatchesStoredId(session, selected))
}

/**
 * Adopt a rebuilt runtime back into the open pane (#93942 scenario B).
 *
 * A mid-conversation model/provider switch rebuilds the agent runtime: the
 * new runtime emits `session.info` (and every later event) under a NEW
 * explicit session_id while the pane still holds the dead one as its active
 * id — so `isActiveEvent` is false for the same conversation and the view
 * stops receiving live updates until a full resume. When an incoming
 * `session.info` lineage-matches the selected conversation but carries a
 * different runtime id, and the OLD runtime shows no live turn (not busy,
 * not streaming), re-bind: adopt the new id as the active session id,
 * keeping the durable selection untouched. A live turn on the old runtime
 * (overlap window during a manual switch) refuses the adoption.
 */
function maybeRebindPaneToRebuiltRuntime(ctx: GatewayEventContext): boolean {
  const { deps, explicitSid, isActiveEvent, payload } = ctx

  if (!explicitSid || isActiveEvent || typeof payload?.stored_session_id !== 'string') {
    return false
  }

  const selected = $selectedStoredSessionId.get()

  // A rebuilt runtime announces itself for a conversation that is already
  // persisted, so it always names one; an unnamed payload has no lineage to
  // match and must not capture the pane's active runtime id.
  if (!selected || !sessionInfoDescribesSelectedSession(payload.stored_session_id, false)) {
    return false
  }

  const activeId = $activeSessionId.get()
  // During reconnect the resume deliberately detaches the painted pane.
  // A fresh runtime can announce metadata before its REST history arrives.
  // Cache the event, but leave binding to resume: adopting it here would
  // immediately sync an empty slice and re-enable Send on an unproven route.
  if (!activeId && $messages.get().length) {
    return false
  }

  const oldState = activeId ? deps.sessionStateByRuntimeIdRef.current.get(activeId) : undefined

  // Only a dead old runtime may be adopted over: hijacking a streaming turn
  // would split one conversation's events across two panes.
  if (oldState?.busy || oldState?.awaitingResponse || oldState?.streamId) {
    return false
  }

  setActiveSessionId(explicitSid)
  ctx.deps.activeSessionIdRef.current = explicitSid

  return true
}

/** Project the runtime's pending-submission receipts onto the durable
 *  session's composer queue (keyed by stored id when known). */
function reconcileSessionInfoPendingSubmissions(ctx: GatewayEventContext): void {
  const { deps, event, payload, sessionId } = ctx

  if (sessionId) {
    const storedId =
      payload?.stored_session_id ?? deps.sessionStateByRuntimeIdRef.current.get(sessionId)?.storedSessionId ?? sessionId

    // A canonical frame's own place in the session's event order fences absence-based retirement.
    reconcilePendingSubmissions(
      storedId,
      (payload as Record<string, unknown>)?.pending_submissions,
      pendingSnapshotFence(event.replay_epoch, event.seq),
      (payload as Record<string, unknown>)?.queue_held
    )
  }
}

interface SessionInfoModelPatchResult {
  hasStatePatch: boolean
  holdModel: boolean
  invalidateModelOptions: boolean
  staleRevision: boolean
  statePatch: SessionRuntimeStatePatch
}

function sessionInfoRouteChanged(
  incomingModel: string | undefined,
  incomingProvider: string | undefined,
  knownState: ClientSessionState | undefined
): boolean {
  const currentModel = knownState?.model ?? $currentModel.get()
  const currentProvider = knownState?.provider ?? $currentProvider.get()

  return (
    (incomingModel !== undefined && incomingModel !== currentModel) ||
    (incomingProvider !== undefined && incomingProvider !== currentProvider)
  )
}

function recordAuthoritativeSessionInfo(
  pickKey: string,
  payload: GatewayEventContext['payload'],
  knownState: ClientSessionState | undefined,
  revision: number
): void {
  const incomingModel = typeof payload?.model === 'string' ? payload.model : undefined
  const incomingProvider = typeof payload?.provider === 'string' ? payload.provider : undefined

  if (incomingModel === undefined && incomingProvider === undefined) {
    return
  }

  noteAuthoritativeModel(pickKey, {
    model: incomingModel ?? knownState?.model ?? '',
    provider: incomingProvider ?? knownState?.provider ?? '',
    reasoningEffortWire: typeof payload?.reasoning_effort_wire === 'string' ? payload.reasoning_effort_wire : undefined,
    revision
  })
}

function recordHeldSessionInfoPolicy(
  pickKey: string,
  payload: GatewayEventContext['payload'],
  revision: number | undefined
): void {
  if (revision === undefined) {
    return
  }

  noteHeldConfirmedPolicy(
    pickKey,
    revision,
    {
      ...(typeof payload?.fast === 'boolean' ? { fast: payload.fast } : {}),
      ...(typeof payload?.reasoning_effort === 'string' ? { reasoningEffort: payload.reasoning_effort } : {}),
      ...(typeof payload?.reasoning_effort_wire === 'string'
        ? { reasoningEffortWire: payload.reasoning_effort_wire }
        : {}),
      ...(typeof payload?.service_tier === 'string' ? { serviceTier: payload.service_tier } : {})
    },
    {
      model: typeof payload?.model === 'string' ? payload.model : undefined,
      provider: typeof payload?.provider === 'string' ? payload.provider : undefined
    }
  )
}

/** Fence model/policy fields on `session.info` against stale revisions and
 *  in-flight optimistic model picks, and record newer authoritative routes. */
function resolveSessionInfoModelPatch(
  ctx: GatewayEventContext,
  knownState: ClientSessionState | undefined
): SessionInfoModelPatchResult {
  const { event, fromActiveSource, payload, sessionId } = ctx
  const statePatch = sessionInfoStatePatch(payload)
  const payloadRevision = typeof payload?.revision === 'number' ? payload.revision : undefined

  const staleRevision =
    payloadRevision !== undefined && knownState?.revision !== undefined && payloadRevision < knownState.revision

  const incomingModel = typeof payload?.model === 'string' ? payload.model : undefined
  const incomingProvider = typeof payload?.provider === 'string' ? payload.provider : undefined
  const pickKey = sessionId ? modelPickKey(sessionId, event.connectionId, event.profile, fromActiveSource()) : ''

  const holdModel =
    Boolean(sessionId) &&
    (staleRevision ||
      shouldHoldBackSessionInfoModel(pickKey, {
        model: incomingModel,
        provider: incomingProvider,
        revision: payloadRevision
      }))

  if (staleRevision) {
    stripPatchKeys(statePatch, STALE_REVISION_PATCH_KEYS)
  } else if (holdModel) {
    recordHeldSessionInfoPolicy(pickKey, payload, payloadRevision)
    stripPatchKeys(statePatch, HELD_MODEL_PATCH_KEYS)
  } else if (sessionId && payloadRevision !== undefined) {
    recordAuthoritativeSessionInfo(pickKey, payload, knownState, payloadRevision)
  }

  const invalidateModelOptions = !holdModel && sessionInfoRouteChanged(incomingModel, incomingProvider, knownState)

  return {
    hasStatePatch: hasSessionInfoStatePatch(statePatch),
    holdModel,
    invalidateModelOptions,
    staleRevision,
    statePatch
  }
}

/** Foreground runtime preferences; workspace ownership is reconciled separately. */
function reconcileSessionInfoPreferences(
  payload: GatewayEventContext['payload'],
  fence: { holdModel: boolean; staleRevision: boolean }
): void {
  if (typeof payload?.terminal_backend === 'string') {
    setTerminalBackend(payload.terminal_backend)
  }

  if (typeof payload?.personality === 'string') {
    setCurrentPersonality(normalizePersonalityValue(payload.personality))
  }

  if (typeof payload?.yolo === 'boolean') {
    setYoloActive(payload.yolo)
  }

  if (fence.staleRevision || fence.holdModel) {
    return
  }

  if (typeof payload?.reasoning_effort === 'string') {
    setCurrentReasoningEffort(payload.reasoning_effort)
  }

  if (typeof payload?.reasoning_effort_wire === 'string') {
    setCurrentReasoningEffortWire(payload.reasoning_effort_wire)
  }

  if (typeof payload?.service_tier === 'string') {
    setCurrentServiceTier(payload.service_tier)
  }

  if (typeof payload?.fast === 'boolean') {
    setCurrentFastMode(payload.fast)
  }
}

function applyCommittedModelUpdate(
  ctx: GatewayEventContext,
  sessionId: string,
  knownState: ClientSessionState | undefined,
  record: Record<string, unknown>,
  revision: number
): void {
  const { deps, event, fromActiveSource, isActiveEvent } = ctx
  const nextModel = record.model as string
  const nextProvider = typeof record.provider === 'string' ? record.provider : undefined
  const nextEffort = typeof record.effort === 'string' ? record.effort : undefined
  const pickKey = modelPickKey(sessionId, event.connectionId, event.profile, fromActiveSource())

  if (
    shouldHoldBackSessionInfoModel(pickKey, {
      explicitModelMutation: true,
      model: nextModel,
      provider: nextProvider,
      revision
    })
  ) {
    return
  }

  noteAuthoritativeModel(pickKey, {
    explicitModelMutation: true,
    model: nextModel,
    provider: nextProvider ?? knownState?.provider ?? '',
    revision
  })

  const routeChanged = sessionInfoRouteChanged(nextModel, nextProvider, knownState)

  deps.updateSessionState(sessionId, state => {
    const nextRev = monotonicRevision(state.revision, revision)
    const nextModelRev = monotonicRevision(state.modelRevision, revision)

    const sliceRouteChanged =
      state.model !== nextModel || (nextProvider !== undefined && state.provider !== nextProvider)

    return {
      ...state,
      model: nextModel,
      ...(nextProvider !== undefined ? { provider: nextProvider } : {}),
      ...(nextEffort !== undefined ? { reasoningEffort: nextEffort, reasoningEffortPending: false } : {}),
      ...(sliceRouteChanged ? { reasoningEffortWire: '' } : {}),
      ...(nextRev !== undefined ? { revision: nextRev } : {}),
      ...(nextModelRev !== undefined ? { modelRevision: nextModelRev } : {})
    }
  })

  if (isActiveEvent && nextEffort !== undefined) {
    setCurrentReasoningEffort(nextEffort)
  }

  if (!confirmCommittedCatalog(ctx, record, revision, knownState) && routeChanged) {
    void deps.queryClient.invalidateQueries({
      exact: true,
      queryKey: modelOptionsQueryKey(event.profile || deps.activeGatewayProfile, sessionId, event.connectionId)
    })
  }
}

function recordRedundantModelCommit(
  ctx: GatewayEventContext,
  sessionId: string,
  knownState: ClientSessionState | undefined,
  record: Record<string, unknown>,
  revision: number
): void {
  const { event, fromActiveSource } = ctx
  const pickKey = modelPickKey(sessionId, event.connectionId, event.profile, fromActiveSource())

  noteAuthoritativeModel(pickKey, {
    explicitModelMutation: true,
    model: record.model as string,
    provider: typeof record.provider === 'string' ? record.provider : (knownState?.provider ?? ''),
    revision
  })
  // The owner projects model-only session.info before it publishes session.updated
  // at the SAME revision. The slice already changed, but the catalog is still held.
  if (record.model === knownState?.model && record.provider === knownState?.provider) {
    confirmCommittedCatalog(ctx, record, revision, knownState)
  }
}

/**
 * An edit, regenerate, restore or undo removed a stored prompt and everything after it. Another window on the chat
 * still shows those messages, and so does this one if it stopped a running reply for the change: the history read
 * after the stop brought them back. A later read can take them for older pages and keep them for good.
 */
function dropRewoundMessages(
  ctx: GatewayEventContext,
  sessionId: string,
  revision: number,
  record: Record<string, unknown> | undefined
) {
  const target = record?.operation === 'rewind' ? (record.target_message as SessionMessage | undefined) : undefined
  const rowId = target?.id

  if (!isRowId(rowId)) {
    return
  }

  ctx.deps.updateSessionState(sessionId, state => {
    // An old event that is delivered again would also cut the messages that came after it.
    if (revision < (state.revision ?? 0)) {
      return state
    }

    // The prompt this window is sending stays: it is new, but can still carry *rowId*.
    const sending = state.awaitingResponse && !state.turnLive
    const end = sending ? state.messages.findLastIndex(isTurnUserBubble) : state.messages.length

    const cut = state.messages.findIndex(
      (message, index) =>
        index < end &&
        // A reply that was just stopped knows its rows only from its receipt. It goes when its whole turn goes.
        [...transcriptRowIds(message), message.persistedTurn?.row_ids[0] ?? 0].some(id => id >= rowId)
    )

    if (cut < 0) {
      return state
    }

    // A prompt that failed to send stays too: the gateway never had it, and nothing else keeps its text.
    const unsent = unsentMessageIndices(state.messages)

    return {
      ...state,
      messages: state.messages.filter((_, index) => index < cut || index >= end || unsent.has(index))
    }
  })
}

/** Committed canonical `session.updated` frames (refused/confirm stay in deferred-pick). */
export function handleSessionUpdatedEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId } = ctx

  if ((event.type as string) !== 'session.updated') {
    return false
  }

  const record = payload as Record<string, unknown> | undefined
  const status = record?.status

  if (status === 'refused' || status === 'confirmation_required' || status === 'deferred') {
    return false
  }

  const payloadSessionId = typeof record?.session_id === 'string' ? record.session_id : ''
  const revision = typeof record?.revision === 'number' ? record.revision : undefined

  if (!sessionId || (payloadSessionId && payloadSessionId !== sessionId) || revision === undefined) {
    return true
  }

  const knownState = deps.sessionStateByRuntimeIdRef.current.get(sessionId)

  if (record?.operation === 'model' && typeof record.model === 'string') {
    const knownModelRev = knownState?.modelRevision

    if (knownModelRev !== undefined && revision <= knownModelRev) {
      if (revision === knownModelRev) {
        recordRedundantModelCommit(ctx, sessionId, knownState, record, revision)
      }

      return true
    }

    applyCommittedModelUpdate(ctx, sessionId, knownState, record, revision)

    return true
  }

  // Before the check for a known revision: a session.info can bring this revision first, and that cuts no messages.
  dropRewoundMessages(ctx, sessionId, revision, record)

  if (knownState?.revision !== undefined && revision <= knownState.revision) {
    return true
  }

  if (record?.operation === 'reasoning' && typeof record.effort === 'string') {
    const pickKey = modelPickKey(sessionId, event.connectionId, event.profile, ctx.fromActiveSource())
    noteHeldConfirmedPolicy(pickKey, revision, { reasoningEffort: record.effort, reasoningEffortWire: '' })
  }

  deps.updateSessionState(sessionId, state => {
    const nextRev = monotonicRevision(state.revision, revision)

    return nextRev === state.revision ? state : { ...state, revision: nextRev }
  })

  return true
}

// Config belongs to one agent (connection, profile), and session.info also
// arrives for background sessions. Only an active-session event from the
// currently active gateway may reconcile, under the agent it names. Requiring
// the renderer's source tag prevents an event queued before a profile swap
// from being attributed to the newly active agent.
function reconcileSessionInfoApprovalMode({
  event,
  fromActiveSource,
  isActiveEvent,
  payload,
  sessionId
}: GatewayEventContext): void {
  if (isActiveEvent && typeof payload?.approval_mode === 'string' && event.profile && fromActiveSource()) {
    reconcileApprovalModeForOwner(
      sessionInfoApprovalOwner(sessionId, event.connectionId, event.profile),
      payload.approval_mode
    )
  }
}

function confirmCommittedCatalog(
  ctx: GatewayEventContext,
  record: Record<string, unknown>,
  revision: number,
  knownState: ClientSessionState | undefined
) {
  // Canonical model commits have no status. A running-only heartbeat cannot
  // attest to a route, and a deferred receipt is not the commit.
  if (
    (record.status !== undefined && record.status !== 'applied') ||
    !Number.isSafeInteger(revision) ||
    revision < (knownState?.revision ?? 0) ||
    !record.provider ||
    record.session_id !== ctx.sessionId
  ) {
    return false
  }
  return confirmQueuedCatalog(ctx)
}

function refreshSessionCatalog(ctx: GatewayEventContext, holdModel: boolean, invalidateModelOptions: boolean) {
  const { deps: { queryClient, activeGatewayProfile }, explicitSid, sessionId, event } = ctx
  // A turn-end report can name the queued target while model.options still
  // serves the previous agent. Only a matching live report confirms it, even
  // when the session slice already shows the new model and has no delta.
  if (!holdModel && ctx.payload?.running === true && confirmQueuedCatalog(ctx)) {
    return
  }
  if (invalidateModelOptions) {
    void queryClient.invalidateQueries({
      queryKey:
        explicitSid && sessionId
          ? modelOptionsQueryKey(event.profile || activeGatewayProfile, sessionId)
          : ['model-options']
    })
  }
}

function confirmQueuedCatalog({ deps, event, explicitSid, payload, sessionId }: GatewayEventContext) {
  if (!sessionId || explicitSid !== sessionId || !payload) {
    return false
  }
  const queryKey = modelOptionsQueryKey(event.profile || deps.activeGatewayProfile, sessionId, event.connectionId)
  const filters = { queryKey, exact: true }
  const query = deps.queryClient.getQueryCache?.().find(filters)
  if (!releaseCatalogPick(query, payload.model, payload.provider, payload.revision)) {
    return false
  }
  void deps.queryClient.invalidateQueries(filters)
  return true
}

export function handleSessionInfoEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, explicitSid, isActiveEvent, occurredAt, fromActiveSource } = ctx

  const {
    activeSessionIdRef,
    hydrateFromStoredSession,
    lastCwdInfoSessionRef,
    scheduleSessionsRefresh,
    sessionStateByRuntimeIdRef,
    updateSessionState
  } = deps

  if (event.type === 'session.info') {
    // A rebuilt runtime (mid-conversation model/provider switch) speaks under
    // a NEW session_id. Before scoping anything by isActiveEvent, check
    // whether this event is the rebuilt runtime announcing itself for the
    // conversation already on screen — if so, re-bind the pane so every
    // subsequent isActiveEvent gate keeps matching (#93942 scenario B).
    const rebound = maybeRebindPaneToRebuiltRuntime(ctx)

    reconcileSessionInfoPendingSubmissions(ctx)

    // Apply session-scoped fields when the event targets the active
    // session, OR when it's a global broadcast and we have no session.
    const apply = (explicitSid ? isActiveEvent : !activeSessionIdRef.current) || rebound
    const runningChanged = typeof payload?.running === 'boolean'
    const knownState = sessionId ? sessionStateByRuntimeIdRef.current.get(sessionId) : undefined

    const { hasStatePatch, holdModel, invalidateModelOptions, staleRevision, statePatch } =
      resolveSessionInfoModelPatch(ctx, knownState)

    reconcileSessionInfoApprovalMode(ctx)

    if (apply) {
      // Do not call setCurrentModel / setCurrentProvider here. Composer
      // model/provider is sticky UI state (localStorage + manual picks).
      // Periodic session.info heartbeats often carry the profile default
      // (or a stale session model) and would silently revert the dropdown.
      // Active-session model/provider still flows through the session state
      // cache via updateSessionState → syncRuntimeMetadataToView below.

      // cwd and branch together name the workspace, so both need the event to
      // be the selected conversation's. A background Kanban worker's update
      // otherwise repointed the composer's branch at its PR worktree while
      // the default chat stayed selected (#92888).
      const describesSelectedWorkspace = sessionInfoDescribesSelectedSession(
        payload?.stored_session_id,
        isActiveEvent || rebound
      )

      if (typeof payload?.cwd === 'string' && describesSelectedWorkspace) {
        // The active session's agent can relocate itself (new repo/worktree
        // via the terminal). When the SAME active session's cwd actually
        // moves, follow it — refresh the project tree + scope so the sidebar
        // tracks the live thread. A fresh selection (different session id)
        // is a switch, not a move, so it refreshes data without yanking scope.
        const cwdMoved = payload.cwd !== $currentCwd.get()
        const sameSession = !!sessionId && sessionId === lastCwdInfoSessionRef.current

        lastCwdInfoSessionRef.current = sessionId
        setCurrentCwdTransient(payload.cwd)

        // The backend just confirmed the selected conversation's real
        // workspace, so it owns the path we wrote. Without the claim the
        // marker keeps naming whoever held it before — including the
        // released state a detached resume leaves behind — and the primary
        // workspace-derived surfaces stay hidden against a folder the
        // backend has confirmed (#71254).
        setWorkspaceCwdOwner($selectedStoredSessionId.get())

        if (cwdMoved && sameSession) {
          void followActiveSessionCwd(payload.cwd)
        }
      }

      if (typeof payload?.branch === 'string' && describesSelectedWorkspace) {
        setCurrentBranch(payload.branch)
      }

      reconcileSessionInfoPreferences(payload, { holdModel, staleRevision })
    }

    if (sessionId && (hasStatePatch || payload?.usage)) {
      updateSessionState(
        sessionId,
        state => {
          const nextState = hasStatePatch ? applySessionInfoStatePatch(state, statePatch) : state

          if (!payload?.usage) {
            return nextState
          }

          const previousUsage = nextState.usage

          return {
            ...nextState,
            usage: {
              ...mergeUsage({ ...previousUsage }, payload.usage),
              calls: payload.usage.calls ?? previousUsage?.calls ?? 0,
              // session.info is authoritative: omission means unavailable, not
              // "reuse the previous runtime's compression count".
              compressions: payload.usage.compressions,
              input: payload.usage.input ?? previousUsage?.input ?? 0,
              output: payload.usage.output ?? previousUsage?.output ?? 0,
              total: payload.usage.total ?? previousUsage?.total ?? 0
            }
          }
        },
        payload?.stored_session_id || undefined
      )
    }

    // The running→busy transition must reach EVERY session, not just the
    // active one. The `apply` gate above correctly scopes view-only side
    // effects (setCurrentCwd, etc.) to the focused chat,
    // but the per-session busy state is what drives the sidebar working
    // indicator — a background session's turn start/finish must update
    // its dot without the user opening it. updateSessionState only
    // mutates the per-runtime cache entry, and syncSessionStateToView
    // guards the view publish to the active session, so this is safe.
    // A completed turn's end-of-turn report, delivered after the next turn's
    // message.start (ClientSessionState.turnEndReportsOwed): it says nothing about
    // the turn now live, so it neither ends that turn's compaction phase, nor
    // clears its prompts, nor settles it.
    if (runningEdge(ctx, knownState, runningChanged) && sessionId) {
      // Like every other turn-end edge, drain throttled text before settling:
      // a delta still waiting on the flush floor would otherwise land after
      // the settle cleared streamId and seed a fresh pending bubble. Only a
      // live turn owns that text; with no live turn and no open stream the
      // queued bytes are orphans of a superseded attempt, which the next
      // turn boundary drops (#119543).
      if (!payload!.running && (knownState?.turnLive || knownState?.streamId)) {
        deps.flushQueuedDeltas(sessionId)
      }

      // Reconnect can miss the structured `compacted` edge. A gateway-authored
      // running=false is a terminal fact; a running heartbeat is intentionally
      // not used as a timeout-like guess, so genuine compaction stays visible.
      if (!payload!.running) {
        reconcileSessionCompacting(sessionId, 'terminal')
      }

      // The agent loop's finally block emits running=false even when a
      // reconnect gap or provider crash swallowed message.complete — and
      // message.complete is where the turn-end prompt clear lives. An
      // approval left parked by that miss re-mounts the floating "needs
      // approval" bar on a session whose turn is already finished, so treat
      // the end of a turn we knew was live as an authoritative clear edge
      // too (#86577). Bystander sessions keep their prompts: the clear is
      // scoped to this sessionId.
      if (!payload!.running && (knownState?.busy || knownState?.awaitingResponse)) {
        clearAllPrompts(sessionId, 'turn-end')
        // Same wipe class as the turn-end clears (#83319): a reconnect can
        // replay a pre-clarify snapshot with running=false while the server
        // bridge is still parked on the open clarify request — keep the card
        // while that request is live; clear it when it truly settled.
        clearSettledClarifyRequest(sessionId)
      }

      // Set when THIS event releases a confirmed live turn whose terminal
      // message never arrived. The updater is invoked exactly once,
      // synchronously, by updateSessionState.
      let recoveredIncompleteTurn = false
      // Set when THIS event ends a confirmed live turn, whether or not its
      // terminal message arrived. Drives the sidebar refresh; the hydrate
      // below stays gated on recoveredIncompleteTurn.
      let endedLiveTurn = false

      const nextState = updateSessionState(
        sessionId,
        prior => {
          const busy = Boolean(payload!.running)
          const state = payTurnEndReport(prior, busy)

          if (state.busy === busy && (busy || !state.awaitingResponse)) {
            return state
          }

          if (busy) {
            // Don't re-arm busy from a stale session.info if the user
            // just clicked Stop (interrupted=true). The backend's
            // cooperative interrupt may not have propagated yet, so
            // running is still true in the heartbeat. The turn's
            // finally block will emit running=false to clear busy.
            if (state.interrupted) {
              return state
            }

            // Prefer the gateway-reported turn_started_at so the timer
            // survives session switches and session.info heartbeats.
            const gatewayTurnStartedAt =
              typeof payload!.turn_started_at === 'number' && payload!.turn_started_at > 0
                ? payload!.turn_started_at * 1000
                : null

            return {
              ...state,
              busy,
              // running=true from the backend is turn-live proof, same as
              // message.start (e.g. resuming an already-running session
              // that never replays its start event).
              turnLive: true,
              turnStartedAt: state.turnStartedAt ?? gatewayTurnStartedAt ?? Date.now()
            }
          }

          // The turn has not started backend-side yet. submit arms
          // busy/awaitingResponse optimistically, so a running=false
          // heartbeat that lands in the gap before the turn spins up is a
          // pre-start report, not a finished turn — settling on it would
          // drop the spinner and re-open the send guard mid-flight.
          // turnLive is stamped only once the backend reports the turn
          // live (message.start, the running=true edge, or a resumed
          // in-flight turn) and is cleared by every settle, so false
          // here is exactly "no turn has been reported running yet".
          // (turnStartedAt can't discriminate — it is optimistically
          // seeded at submit so the visible timer starts at Enter.)
          //
          // BOUNDED (#86795): an armed turn that never goes live — a
          // restore/edit whose rewind was refused after the optimistic
          // arm, a submit response lost to a gateway bounce, a terminal
          // error event that never arrived — would otherwise hold this
          // gate forever. busy then latches until app restart:
          // isTargetSessionBusy refuses every send, the composer queues
          // each message, and the queue drain (gated on busy→false) never
          // fires. turnStartedAt is seeded at the optimistic arm, so its
          // age bounds the hold; past the grace window (or with no clock
          // at all) the gateway's running=false is authoritative and the
          // settle below releases the session.
          const armedAt = state.turnStartedAt

          const withinPreStartGrace =
            typeof armedAt === 'number' && Date.now() - armedAt < PRE_TURN_LIVE_SETTLE_GRACE_MS

          // The owner stamps its claimed execution on the event params, not the payload.
          const authoritative =
            typeof event.authority_epoch === 'number' && typeof event.execution_generation === 'number'

          if (
            !authoritative &&
            state.awaitingResponse &&
            !state.sawAssistantPayload &&
            !state.turnLive &&
            withinPreStartGrace
          ) {
            return state
          }

          // Past that gate the turn DID start and the backend now reports it
          // finished. When message.complete never fires (gateway crash
          // mid-stream, provider error, reconnect gap), this is the only
          // event that can release the session. Bailing here instead left
          // awaitingResponse/busy latched until app restart (#46517): the
          // per-session busy flag is authoritative for isTargetSessionBusy,
          // so submitPrompt and the slash dispatcher silently returned false
          // and the session accepted no further input.
          //
          // The terminal message.complete can also just be reordered behind
          // this heartbeat (#119569). The bubble still settles here, but a
          // stream bubble that kept streamed output is remembered so the late
          // frame settles onto it instead of appending a duplicate. That
          // turn's output is on screen, so it skips the stored-history
          // hydrate too: fired now, it can race the gateway commit and drop
          // the just-delivered reply from view until reload.
          const messages = finalizeInterruptedMessages(state.messages, state.streamId, occurredAt)

          const heartbeatSettledStreamId =
            state.streamId && messages.some(message => message.id === state.streamId) ? state.streamId : null

          endedLiveTurn = state.turnLive
          recoveredIncompleteTurn = state.turnLive && !heartbeatSettledStreamId

          return {
            ...state,
            awaitingResponse: false,
            busy,
            // The turn is over but its streaming bubble may still say
            // pending — running=false from the agent loop's finally block
            // is the ONLY settle signal when message.complete never
            // arrives (turn crash, reconnect gap). Left pending, that
            // bubble shows a thinking indicator forever, stranded
            // mid-transcript once the next user message lands after it.
            // finalizeInterruptedMessages un-pends kept text and drops
            // empty placeholders; on the normal path message.complete
            // already settled everything and this is a no-op.
            heartbeatSettledStreamId,
            messages,
            pendingBranchGroup: null,
            streamId: null,
            turnStartedAt: null,
            turnLive: false
          }
        },
        payload?.stored_session_id || undefined
      )

      noteIdleSessionInfoSettled(sessionId, event, payload, nextState?.busy)

      if (endedLiveTurn) {
        // Stays unscoped, like the settle above: a background session's
        // sidebar row has to drop its working dot without the user opening
        // it. This fires on the recovery edge only — once turnLive is false
        // the `state.busy === busy` guard above short-circuits every later
        // heartbeat — so it costs one coalesced refresh per ended turn,
        // not one per tick.
        scheduleSessionsRefresh()
        void refreshBackgroundProcesses(sessionId)
        // The transcript catch-up IS scoped, and skipped when a streamed
        // bubble survived the settle (its late complete owns it, see above).
        // The stream died, but the turn itself may have completed and been
        // persisted, so refetch stored history for the session actually on
        // screen; a background session reads its history when the user opens
        // it, and hydrating every one of them here would fan a REST call out
        // per idle session.
        if (recoveredIncompleteTurn && isActiveEvent) {
          void hydrateFromStoredSession(3, nextState.storedSessionId, sessionId)
        }
      }
    }

    if (payload?.usage && (!explicitSid || isActiveEvent)) {
      const usage = payload.usage
      setCurrentUsage(current => ({
        ...mergeUsage(current, usage),
        compressions: usage.compressions
      }))
    }

    requestDesktopOnboardingForCredentialWarning(payload?.credential_warning)

    if (apply) {
      reportInstallMethodWarning(payload?.install_warning)
      // Config refetch is only meaningful for the foreground context —
      // everything refreshHermesConfig applies is either active-session
      // guarded or a composer/global pref. Background sessions' heartbeats
      // used to trigger it too (two REST calls each, every turn).
      ctx.scheduleConfigRefresh()
    }

    refreshSessionCatalog(ctx, holdModel, invalidateModelOptions)

    return true
  }

  if (event.type === 'session.usage') {
    // Live usage tick emitted while a turn is mid-flight (see tui_gateway
    // _start_usage_ticker) so the status-bar context window tracks growth
    // during the turn instead of only jumping at message.complete.
    const usage = usageFromTick(payload)

    if (usage && sessionId) {
      // Per-session twin first: a focused secondary tile reads this cache,
      // while the primary-only global mirrors the active session.
      updateSessionState(sessionId, state => ({
        ...state,
        usage: mergeUsage({ calls: 0, input: 0, output: 0, total: 0, ...state.usage }, usage)
      }))

      if (isActiveEvent) {
        setCurrentUsage(current => mergeUsage(current, usage))
      }
    }

    return true
  }

  if (event.type === 'session.title') {
    // Live auto-title push (titler runs async, after the turn's refresh).
    const storedId = typeof payload?.session_id === 'string' ? payload.session_id : ''
    const nextTitle = typeof payload?.title === 'string' ? payload.title.trim() : ''

    if (storedId && nextTitle) {
      // Lineage-aware across every slice — the same conversation can render
      // from any of its ids (#123337); bare recents patching left project
      // rows stale.
      applySessionTitle(storedId, nextTitle)
    }

    return true
  }

  return false
}
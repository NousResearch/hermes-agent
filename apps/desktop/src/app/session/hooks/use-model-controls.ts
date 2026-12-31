import type { ModelOptionsResult } from '@hermes/shared'
import { type QueryClient, type QueryKey } from '@tanstack/react-query'
import { useCallback, useEffect, useRef } from 'react'

import type { ModelSelection } from '@/app/shell/model-menu-panel'
import { getGlobalModelInfo, type ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { isBusySessionModelSwitch } from '@/lib/gateway-rpc'
import { surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import {
  customDefaultSupersedesPick,
  findCatalogProvider,
  markCatalogPending,
  moaPickRemoved,
  modelOptionsQueryKey,
  queueCatalogPick,
  requestModelOptions,
  setupScope,
  withoutRouteUsage
} from '@/lib/model-options'
import { notifyModelSwitchError } from '@/lib/model-switch-error'
import { isTimeoutError } from '@/lib/with-timeout'
import {
  clearPendingConfirmCommit,
  type DeferredModelPick,
  notePendingConfirmCommit,
  noteQueuedLaunchPick,
  trackPendingModelPick
} from '@/store/composer-queued-pick'
import { setComposerReasoningEffort } from '@/store/composer-reasoning-effort'
import { composerSpeed } from '@/store/composer-speed'
import { activeGatewayConnectionId } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { openChatPickScope } from '@/store/open-chat-pick-scope'
import { pickedProviderRemoved } from '@/store/picked-provider-removed'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $currentModel,
  $currentProvider,
  $currentReasoningEffortWire,
  $freshDraftKey,
  getComposerSelectionGeneration,
  getComposerSelectionScope,
  getCurrentModelSource,
  getNewChatModelSelection,
  noteComposerSelectionIntent,
  releaseComposerModelSelection,
  saveComposerModelSelection,
  setCurrentFastMode,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentModelTransient,
  setCurrentProvider,
  setCurrentProviderTransient,
  setCurrentReasoningEffort,
  setCurrentReasoningEffortWire,
  setCurrentServiceTier
} from '@/store/session'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, knownOwnerForSession, sessionTileDelegate } from '@/store/session-states'
import { trackChange } from '@/store/unanswered-changes'

import {
  type AuthoritativeModelState,
  type AuthoritativePolicySnapshot,
  beginModelPick,
  bumpModelPickEpoch,
  clearReconciledPickRoute,
  hasPendingModelPick,
  isPickSuperseded,
  modelPickKey,
  type ModelPickSettlement,
  type ModelPickSnapshot,
  noteReconciledPickRoute,
  retireModelPickEpoch,
  settleModelPick
} from './model-pick-ledger'
import { monotonicRevision } from './use-message-stream/utils'

interface ModelControlsOptions {
  /** A pick is that chat's alone, even in the main pane: never saved as the model new chats start with,
   *  and never left to the gateway to keep as the profile default. */
  chatOnly?: boolean
  cacheOwnerConnectionId?: string
  /** Desktop route alias for provider setup; cacheProfile may be a backend target. */
  setupProfile?: string
  cacheProfile?: string
  queryClient: QueryClient
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
}

interface ModelSwitchResponse {
  confirm_message?: string
  confirm_required?: boolean
  deferred?: boolean
  model?: string
  provider?: string
  revision?: number
  value?: string
}

function readLiveAuthoritative(liveSessionId: null | string): AuthoritativeModelState | undefined {
  const liveState = liveSessionId ? $sessionStates.get()[liveSessionId] : undefined

  if (!liveState || typeof liveState.modelRevision !== 'number') {
    return undefined
  }

  return {
    model: liveState.model,
    provider: liveState.provider,
    reasoningEffortWire: liveState.reasoningEffortWire,
    revision: liveState.modelRevision
  }
}

function isRpcTimeoutError(err: unknown): boolean {
  if (isTimeoutError(err)) {
    return true
  }

  const message = err instanceof Error ? err.message : typeof err === 'string' ? err : ''

  return /timed?\s*out/i.test(message)
}

function livePolicyMatches(
  state: { fast: boolean; reasoningEffort: string; serviceTier?: string },
  policy: AuthoritativePolicySnapshot | undefined
): boolean {
  if (!policy) {
    return true
  }

  return (
    (policy.fast === undefined || policy.fast === state.fast) &&
    (policy.reasoningEffort === undefined || policy.reasoningEffort === state.reasoningEffort) &&
    (policy.serviceTier === undefined || policy.serviceTier === state.serviceTier)
  )
}

function livePolicyPatch(policy: AuthoritativePolicySnapshot | undefined) {
  if (!policy) {
    return {}
  }

  return {
    ...(policy.fast !== undefined ? { fast: policy.fast } : {}),
    ...(policy.reasoningEffort !== undefined
      ? { reasoningEffort: policy.reasoningEffort, reasoningEffortPending: false }
      : {}),
    ...(policy.serviceTier !== undefined ? { serviceTier: policy.serviceTier } : {})
  }
}

function paintLiveSessionState(
  liveSessionId: null | string,
  next: {
    model: string
    policy?: AuthoritativePolicySnapshot
    provider: string
    reasoningEffortWire?: string
    revision?: number
  }
): void {
  if (!liveSessionId) {
    return
  }

  sessionTileDelegate()?.updateSession(liveSessionId, state => {
    const routeChanged = state.model !== next.model || state.provider !== next.provider

    const wire =
      next.policy?.reasoningEffortWire ?? next.reasoningEffortWire ?? (routeChanged ? '' : state.reasoningEffortWire)

    const revision = monotonicRevision(state.revision, next.revision)
    const modelRevision = monotonicRevision(state.modelRevision, next.revision)

    if (
      !routeChanged &&
      state.reasoningEffortWire === wire &&
      state.revision === revision &&
      state.modelRevision === modelRevision &&
      livePolicyMatches(state, next.policy)
    ) {
      return state
    }

    return {
      ...state,
      model: next.model,
      provider: next.provider,
      reasoningEffortWire: wire,
      ...livePolicyPatch(next.policy),
      ...(revision !== undefined ? { revision } : {}),
      ...(modelRevision !== undefined ? { modelRevision } : {})
    }
  })
}

/** Who signs in again after a refused pick: a tile's given agent, else the one that owns the chat. The window's
 *  only stands in for a chat nobody is known to own. */
function pickSetupScope(
  liveSessionId: null | string,
  setupProfile: string | undefined,
  ambient: { connectionId?: string; profile: string }
): ProfileScope {
  const known = setupProfile ? undefined : knownOwnerForSession(liveSessionId)

  return isSessionOwnerRoute(known)
    ? { connectionId: known.connectionId, profile: known.profile }
    : setupScope({ ...ambient, profile: setupProfile ?? known ?? ambient.profile })
}

function isConfirmedRouteTimeout(confirmedSameRoute: boolean, err: unknown): boolean {
  return confirmedSameRoute && isRpcTimeoutError(err)
}

function pickOutcome<T extends boolean | DeferredModelPick>(
  outcome: T,
  awaitOutcome?: boolean,
  superseded?: boolean
): boolean | T {
  return awaitOutcome && superseded ? false : outcome
}

function applyRollbackPolicyGlobals(policy: AuthoritativePolicySnapshot | undefined): void {
  if (!policy) {
    return
  }

  if (policy.reasoningEffort !== undefined) {
    setCurrentReasoningEffort(policy.reasoningEffort)
  }

  if (policy.reasoningEffortWire !== undefined) {
    setCurrentReasoningEffortWire(policy.reasoningEffortWire)
  }

  if (policy.fast !== undefined) {
    setCurrentFastMode(policy.fast)
  }

  if (policy.serviceTier !== undefined) {
    setCurrentServiceTier(policy.serviceTier)
  }
}

function confirmsPick(settlement: ModelPickSettlement): boolean {
  return settlement.kind === 'reconcile' ||
    (settlement.kind === 'keep' && (settlement.confirmed === true || settlement.superseded === false))
}

function receiptFromSwitchResult(selection: ModelSelection, result: ModelSwitchResponse | undefined) {
  if (!result) {
    return undefined
  }

  return {
    model: result.model || result.value || selection.model,
    provider: result.provider || selection.provider,
    ...(!result.deferred && typeof result.revision === 'number' ? { revision: result.revision } : {})
  }
}

const isManualComposerPick = (): boolean => Boolean($currentModel.get()) && getCurrentModelSource() === 'manual'

// A manual pick is sticky, with two narrow reseeding exceptions:
// - the virtual `moa` provider once no preset is enabled (#90244),
// - a bare provider slug migrated to `custom:<key>` in config.yaml (#81922).
function classifyComposerModelRefresh(force: boolean): 'check_moa' | 'fetch' | 'skip' {
  if (force || !isManualComposerPick()) {
    return 'fetch'
  }

  const provider = ($currentProvider.get() || '').trim()

  if (provider.toLowerCase() === 'moa') {
    return 'check_moa'
  }

  return provider !== '' && !provider.includes(':') ? 'fetch' : 'skip'
}

function shouldDiscardModelRefresh(opts: {
  epochChanged: boolean
  force: boolean
  reseedStaleMoa: boolean
  resultProvider: string
  selectionGeneration: number
  selectionScope: null | string
}): boolean {
  if (
    opts.epochChanged ||
    $activeSessionId.get() ||
    getComposerSelectionGeneration() !== opts.selectionGeneration ||
    getComposerSelectionScope() !== opts.selectionScope
  ) {
    return true
  }

  return (
    isManualComposerPick() &&
    !opts.force &&
    !opts.reseedStaleMoa &&
    !customDefaultSupersedesPick($currentProvider.get(), opts.resultProvider)
  )
}

/**
 * Store a pick for a chat that does not exist yet. A pick the backend flags (a tier that trains on
 * user data) is stored only after the confirm an existing chat's switch shows; until then Send keeps
 * the previous pick. An older backend lists no warnings and behaves as before. A newer pick, another
 * chat (also another new one) or a sent message moves the composer on, and a late answer then changes
 * nothing.
 */
function storeDraftPick(
  queryClient: QueryClient,
  catalogKey: QueryKey,
  selection: { model: string; provider: string },
  failureMessage: string,
  draftRuntimeId: null | string,
  storePick: () => void
): boolean | Promise<boolean> {
  const providers = queryClient.getQueryData<ModelOptionsResult>(catalogKey)?.providers ?? []
  const warning = findCatalogProvider(providers, selection.provider)?.selection_warnings?.[selection.model]

  if (!warning) {
    storePick()

    return true
  }

  const scope = getComposerSelectionScope()
  const generation = getComposerSelectionGeneration()
  const draftKey = $freshDraftKey.get()

  return surfaceModelSwitchConfirm({
    confirmMessage: warning,
    failureMessage,
    isStale: () =>
      getComposerSelectionScope() !== scope ||
      getComposerSelectionGeneration() !== generation ||
      $freshDraftKey.get() !== draftKey ||
      $activeSessionId.get() !== draftRuntimeId,
    model: selection.model,
    requestConfirmed: async () => {
      storePick()

      return undefined
    }
  })
}

/** The chat a pick is for, whether the main pane shows it, and whether the pick is also the composer's own
 *  (what new chats start with). */
function pickTarget(selection: ModelSelection, chatOnly: boolean) {
  const primaryRuntimeId = $activeSessionId.get()
  const liveSessionId = 'sessionId' in selection ? (selection.sessionId ?? null) : primaryRuntimeId
  const inPrimary = !liveSessionId || liveSessionId === primaryRuntimeId

  return { inPrimary, liveSessionId, touchesPrimary: inPrimary && !chatOnly }
}

/** Lets go of the new-chat pick when its provider was removed. False when the user picked, opened a chat or
 *  switched agent while the machine was asked: this refresh is out of date. */
async function checkComposerPickProvider(profile: string, current: () => boolean): Promise<boolean> {
  const generation = getComposerSelectionGeneration()
  const scope = getComposerSelectionScope()
  // What the draft here will send: another window may have saved a different pick since.
  const pick = getNewChatModelSelection()
  // Without a connection id the machine is not known, and another one's answer must not drop this one's pick.
  const connectionId = activeGatewayConnectionId()
  const removed = connectionId !== null && (await pickedProviderRemoved({ connectionId, profile }, pick))

  const unchanged =
    current() &&
    !$activeSessionId.get() &&
    getComposerSelectionGeneration() === generation &&
    getComposerSelectionScope() === scope

  if (removed && unchanged) {
    releaseComposerModelSelection(pick, scope)
  }

  return unchanged
}

export function useModelControls({
  cacheOwnerConnectionId,
  cacheProfile,
  chatOnly = false,
  setupProfile,
  queryClient,
  requestGateway
}: ModelControlsOptions) {
  const { t } = useI18n()
  const copy = t.desktop
  const profileRefreshEpochRef = useRef(0)
  const pickLifetime = useRef<AbortController | null>(null)

  useEffect(() => () => {
    pickLifetime.current?.abort()
    pickLifetime.current = null
  }, [])

  // All callbacks here read reactive session state from the store (.get())
  // rather than capturing it as a prop. The actions bag in wiring.tsx mutates
  // in place to keep a stable identity, so memoized surfaces capture these
  // callbacks once and never re-evaluate — a captured prop would be stale
  // forever. The store read is always current.
  const updateModelOptionsCache = useCallback(
    (
      sessionId: null | string,
      provider: string,
      model: string,
      includeGlobal: boolean,
      profile = cacheProfile || $activeGatewayProfile.get(),
      ownerConnectionId = cacheOwnerConnectionId
    ) => {
      const patch = (prev: ModelOptionsResult | undefined) => {
        // Selection state can update before the catalog query has resolved.
        // Keep that optimistic cache structurally complete; the composer
        // interprets a response without `providers` as an empty catalog.
        const providers = prev?.providers?.length
          ? withoutRouteUsage(prev.providers)
          : provider && model
            ? [{ models: [model], name: provider, slug: provider }]
            : []

        return { ...prev, provider, model, providers, serving_fallback: undefined }
      }

      queryClient.setQueryData<ModelOptionsResult>(modelOptionsQueryKey(profile, sessionId, ownerConnectionId), patch)

      if (includeGlobal) {
        queryClient.setQueryData<ModelOptionsResult>(modelOptionsQueryKey(profile, null, ownerConnectionId), patch)
      }
    },
    [cacheOwnerConnectionId, cacheProfile, queryClient]
  )

  // Settings → Model writes the profile default, which the backend applies to
  // new sessions only. Keep a live session's renderer state and session-scoped
  // model-options cache authoritative instead of briefly painting the saved
  // default as if the active agent had switched. Marking the composer as
  // default-derived still lets the next fresh draft reseed from profile config.
  const applySavedMainModel = useCallback(
    (provider: string, model: string) => {
      const liveSessionId = $activeSessionId.get()

      noteComposerSelectionIntent()
      setCurrentModelSource('default')

      if (!liveSessionId) {
        setCurrentProvider(provider)
        setCurrentModel(model)
      }

      // A null session id is the profile-global model-options key. Never patch
      // the live session key here: only config.set --session may change it.
      updateModelOptionsCache(null, provider, model, false)
    },
    [updateModelOptionsCache]
  )

  // Seed the composer's model state from the profile default. `force` reseeds
  // for a profile swap (the new profile has its own default); otherwise this
  // only fills an EMPTY selection so a user's pick (plain UI state in
  // $currentModel) survives the lifecycle refreshes that fire on boot / fresh
  // draft / session events. A live session owns the footer, so skip entirely.
  // Two provably-stale manual picks are the exception and reseed from the
  // profile default: the virtual `moa` provider (#90244) and a bare provider
  // slug the default has migrated to its `custom:<key>` form (#81922).
  const refreshCurrentModel = useCallback(
    async (force = false, invalidateInFlight = force) => {
      // Every scope change opens a new intent epoch so older in-flight responses
      // from a previous profile/owner stand down even when force is false.
      if (invalidateInFlight) {
        profileRefreshEpochRef.current += 1
      }

      const profileRefreshEpoch = profileRefreshEpochRef.current
      const profile = $activeGatewayProfile.get()

      try {
        if ($activeSessionId.get()) {
          return
        }

        const isCurrent = () => profileRefreshEpochRef.current === profileRefreshEpoch

        if (!force && isManualComposerPick() && !(await checkComposerPickProvider(profile, isCurrent))) {
          return
        }

        const refreshMode = classifyComposerModelRefresh(force)

        if (refreshMode === 'skip') {
          return
        }

        // Snapshot the selection generation and owner scope before awaiting so a
        // picker click or owner switch that lands in flight wins over this default.
        const selectionGeneration = getComposerSelectionGeneration()
        const selectionScope = getComposerSelectionScope()

        // Judge the moa pick against the catalog: peek the picker's own cache
        // first and only fetch (deduped with the in-flight UI query) when it is
        // empty, so the pill reseeds even before the chat view mounts its query.
        // A catalog that fails to load keeps the pick — absence of data is not
        // absence of the preset.
        let reseedStaleMoa = false

        if (refreshMode === 'check_moa') {
          const catalogProfile = cacheProfile || profile
          const catalogKey = modelOptionsQueryKey(catalogProfile, null, cacheOwnerConnectionId)

          const catalog =
            queryClient.getQueryData<ModelOptionsResult>(catalogKey) ??
            (await queryClient.fetchQuery({
              queryKey: catalogKey,
              queryFn: (): Promise<ModelOptionsResult> =>
                requestModelOptions({ profile: catalogProfile, request: requestGateway })
            }))

          if (profileRefreshEpochRef.current !== profileRefreshEpoch) {
            return
          }

          reseedStaleMoa = moaPickRemoved(catalog, 'moa', $currentModel.get())

          if (!reseedStaleMoa) {
            return
          }
        }

        const result = await getGlobalModelInfo(profile)

        if (
          shouldDiscardModelRefresh({
            epochChanged: profileRefreshEpochRef.current !== profileRefreshEpoch,
            force,
            reseedStaleMoa,
            resultProvider: result.provider ?? '',
            selectionGeneration,
            selectionScope
          })
        ) {
          return
        }

        if (typeof result.model === 'string') {
          setCurrentModel(result.model)
        }

        if (typeof result.provider === 'string') {
          setCurrentProvider(result.provider)
        }

        if (typeof result.model === 'string' || typeof result.provider === 'string') {
          setCurrentModelSource('default')
        }
      } catch {
        // The delayed session.info event still updates this once the agent is ready.
      }
    },
    [cacheOwnerConnectionId, cacheProfile, queryClient, requestGateway]
  )

  // Drop a sticky composer pick so new chats follow Settings → Model again,
  // without making the user re-apply the default they already have (#107410).
  const followDefaultModel = useCallback(() => {
    noteComposerSelectionIntent()
    setCurrentModelSource('default')
    // Effort and speed too: a saved pick would otherwise outlive this with no way back to Settings.
    setComposerReasoningEffort('')
    composerSpeed.set('')
    void refreshCurrentModel()
  }, [refreshCurrentModel])

  // A deferred reply closes the picker, but consumers must wait for its
  // committed route before remembering the pick. `false` means NOT applied — either pending
  // confirmation (warning with Confirm action already shown, pill rolled back)
  // or a real failure (error toast). Callers must NOT treat `false` as a
  // generic failure: for `pending` the gateway intentionally returned
  // `confirm_required` and no error should be surfaced. With
  // `selection.awaitOutcome` the answer waits for that dialog instead.
  // The composer model is plain UI state: with no live session it's just
  // stored (and shipped on the next session.create); with one it's scoped to
  // that session via config.set. It NEVER writes the profile default — that
  // lives in Settings → Model — so picking a model here can't silently mutate
  // global config.
  //
  // `selection.sessionId` targets a specific surface (tile). When omitted, the
  // primary `$activeSessionId` is used (overlay / legacy callers). A tile
  // switch must not touch the primary globals — and must not be blocked by a
  // busy primary turn.
  const selectModel = useCallback(
    async (selection: ModelSelection): Promise<boolean | DeferredModelPick> => {
      const { inPrimary, liveSessionId, touchesPrimary } = pickTarget(selection, chatOnly)
      const windowScope = getComposerSelectionScope()
      // The chat's agent, read once: the answer can come back after the user has moved on.
      const composerScope = openChatPickScope(windowScope)

      const readSnapshot = (): ModelPickSnapshot => {
        // The slice is the rollback baseline, not the composer globals: the pill
        // renders `view.$model`, which is slice-first for a live session, so a
        // snapshot taken from the globals would paint a model the gateway never
        // accepted back into the pill when a switch is rejected. The globals stay
        // as the fallback for a session that has no slice yet (cold resume).
        const liveState = liveSessionId ? $sessionStates.get()[liveSessionId] : undefined

        return {
          model: liveState ? liveState.model : touchesPrimary ? $currentModel.get() : '',
          provider: liveState ? liveState.provider : touchesPrimary ? $currentProvider.get() : '',
          reasoningEffortWire: liveState
            ? (liveState.reasoningEffortWire ?? '')
            : touchesPrimary
              ? $currentReasoningEffortWire.get()
              : ''
        }
      }

      const before = readSnapshot()
      const baseRevision = liveSessionId ? $sessionStates.get()[liveSessionId]?.revision : undefined
      const liveGatewayProfile = cacheProfile || $activeGatewayProfile.get()
      const owner = pickSetupScope(liveSessionId, setupProfile, {
        connectionId: cacheOwnerConnectionId,
        profile: liveGatewayProfile
      })
      const isActiveOwner = () =>
        touchesPrimary && $activeSessionId.get() === liveSessionId && getComposerSelectionScope() === windowScope

      const saveAcceptedPick = (model: string, provider: string) => {
        if (isActiveOwner()) {
          saveComposerModelSelection(model, provider, composerScope)
        }
      }

      const paintSelection = () => {
        if (touchesPrimary) {
          setCurrentModelTransient(selection.model)
          setCurrentProviderTransient(selection.provider)
          setCurrentReasoningEffortWire('')
        }

        // Optimistic — session.info confirms; a failed pick rolls back. The wire stamp belongs to
        // the old route, so it is withdrawn until session.info re-stamps it.
        paintLiveSessionState(liveSessionId, {
          model: selection.model,
          provider: selection.provider,
          reasoningEffortWire: ''
        })
      }

      const catalog = {
        exact: true,
        queryKey: modelOptionsQueryKey(liveGatewayProfile, liveSessionId, cacheOwnerConnectionId)
      }
      const cacheSelection = (provider: string, model: string) => {
        // Cancel before painting: React Query reverts a cancelled fetch to its pre-read state.
        // Cancelling the query also detaches an RPC transport which cannot itself abort.
        void queryClient.cancelQueries(catalog)
        updateModelOptionsCache(liveSessionId, provider, model, touchesPrimary && !liveSessionId, liveGatewayProfile)
      }

      const pending = (value: boolean) => markCatalogPending(queryClient.getQueryCache().find(catalog), value)

      const restoreSnapshot = (
        snapshot: ModelPickSnapshot,
        repaintUi = true,
        revision?: number,
        policy?: AuthoritativePolicySnapshot
      ) => {
        // The composer globals are what the UI currently shows, so they are
        // only repainted while the user is still looking at this session.
        if (touchesPrimary && repaintUi) {
          setCurrentModelTransient(snapshot.model)
          setCurrentProviderTransient(snapshot.provider)
          setCurrentReasoningEffortWire(snapshot.reasoningEffortWire)
          applyRollbackPolicyGlobals(policy)
        }

        // The session's own slice and model-options cache describe that session,
        // so both must roll back even after the user navigated elsewhere.
        paintLiveSessionState(liveSessionId, {
          model: snapshot.model,
          policy,
          provider: snapshot.provider,
          reasoningEffortWire: snapshot.reasoningEffortWire,
          revision
        })
        cacheSelection(snapshot.provider, snapshot.model)
        if (!hasPendingModelPick(pickKey)) {
          // Only a live observer should refetch. Inactive sessions stay stale until remount.
          void queryClient.invalidateQueries(catalog)
        }
      }

      // No live session yet: session.create (Send, Open in split) snapshots the persisted composer
      // pick (not the runtime display) and applies it as that session's override, asking nothing.
      if (!liveSessionId) {
        bumpModelPickEpoch(modelPickKey('draft', cacheOwnerConnectionId, liveGatewayProfile))

        return storeDraftPick(
          queryClient,
          catalog.queryKey,
          selection,
          copy.modelSwitchFailed,
          $activeSessionId.get(),
          () => {
            saveComposerModelSelection(selection.model, selection.provider, composerScope)
            paintSelection()
            cacheSelection(selection.provider, selection.model)
          }
        )
      }

      paintSelection()
      cacheSelection(selection.provider, selection.model)

      // Per owner: another owner can hold a session with the same id (imports).
      const pickKey = modelPickKey(liveSessionId, cacheOwnerConnectionId, liveGatewayProfile)
      clearPendingConfirmCommit(pickKey)
      const pickToken = beginModelPick(pickKey, before, readSnapshot(), baseRevision)
      pending(true)
      const lifetime = (pickLifetime.current ??= new AbortController()).signal
      const trackPick = (revision: number | undefined) =>
        trackPendingModelPick(pickKey, liveSessionId, selection, revision, lifetime)
      const pendingPick = trackPick(baseRevision)
      const captureComposerGeneration = () =>
        touchesPrimary && pickKey === modelPickKey(liveSessionId, undefined, undefined, true)
          ? getComposerSelectionGeneration()
          : undefined
      const composerGeneration = captureComposerGeneration()

      const deferredAnswer = (pick: typeof pendingPick, token: number, generation?: number): DeferredModelPick => ({
        accepted: true,
        committed: pick.committed.then(route => {
          if (
            route && generation !== undefined &&
            getComposerSelectionScope() === windowScope && getComposerSelectionGeneration() === generation
          ) {
            saveComposerModelSelection(route.model, route.provider, composerScope)
            noteQueuedLaunchPick(liveSessionId, null, composerScope, token)
          }

          return route
        })
      })

      let superseded = false

      const handleApplied = (token: number, result?: ModelSwitchResponse) => {
        // Read before settling: the ledger forgets a session's picks with its last pending one.
        superseded = isPickSuperseded(pickKey, token)
        const receipt = receiptFromSwitchResult(selection, result)

        const settlement = settleModelPick(pickKey, token, true, {
          liveAuthoritative: readLiveAuthoritative(liveSessionId),
          receipt
        })
        // Track the ledger's confirmed route even under a newer optimistic pick.
        // A rejection restores that route, not necessarily the running one.
        if (confirmsPick(settlement)) {
          queueCatalogPick(
            queryClient.getQueryCache().find(catalog),
            result?.deferred ? selection : undefined,
            result?.revision ?? baseRevision
          )
        }
        pending(hasPendingModelPick(pickKey))

        if (settlement.kind !== 'reconcile') {
          if (confirmsPick(settlement) && !result?.deferred) {
            saveAcceptedPick(receipt?.model ?? selection.model, receipt?.provider ?? selection.provider)
          }

          if (settlement.kind === 'keep' && settlement.superseded === false) {
            noteReconciledPickRoute(
              pickKey,
              token,
              { model: selection.model, provider: selection.provider },
              { model: receipt?.model || selection.model, provider: receipt?.provider || selection.provider },
              receipt?.revision
            )

            return
          }

          retireModelPickEpoch(pickKey, token)
          clearReconciledPickRoute(pickKey, token)

          return
        }

        noteReconciledPickRoute(
          pickKey,
          token,
          { model: selection.model, provider: selection.provider },
          { model: settlement.model, provider: settlement.provider },
          settlement.revision
        )

        if (!result?.deferred) {
          saveAcceptedPick(settlement.model, settlement.provider)
        }

        paintLiveSessionState(liveSessionId, {
          model: settlement.model,
          provider: settlement.provider,
          revision: settlement.revision
        })

        if (touchesPrimary && $activeSessionId.get() === liveSessionId) {
          if ($currentModel.get() !== settlement.model) {
            setCurrentModelTransient(settlement.model)
          }

          if ($currentProvider.get() !== settlement.provider) {
            setCurrentProviderTransient(settlement.provider)
          }
        }

        cacheSelection(settlement.provider, settlement.model)
      }

      // Settle an unapplied pick: leave newer server state intact on `overtaken`,
      // or return the rollback snapshot + whether this session is still on screen.
      const handleUnapplied = (token: number, error?: unknown) => {
        const settlement = settleModelPick(pickKey, token, false, {
          liveAuthoritative: readLiveAuthoritative(liveSessionId)
        })

        pending(hasPendingModelPick(pickKey))
        if (settlement.kind === 'overtaken') {
          const auth = settlement.authoritative
          const liveState = $sessionStates.get()[liveSessionId]
          const confirmedSameRoute = auth.model === selection.model && auth.provider === selection.provider

          cacheSelection(auth.provider || liveState?.provider || '', auth.model || liveState?.model || '')

          if (auth.model && auth.provider && (liveState?.model !== auth.model || liveState?.provider !== auth.provider)) {
            paintLiveSessionState(liveSessionId, auth)

            if (isActiveOwner()) {
              setCurrentModelTransient(auth.model)
              setCurrentProviderTransient(auth.provider)
              setCurrentReasoningEffortWire(auth.reasoningEffortWire ?? '')
            }
          }

          const confirmedRoute = isConfirmedRouteTimeout(confirmedSameRoute, error)
            ? { model: auth.model, provider: auth.provider }
            : null
          if (confirmedRoute) {
            saveAcceptedPick(confirmedRoute.model, confirmedRoute.provider)
          }

          return {
            confirmedRoute,
            restored: null
          }
        }

        if (settlement.kind !== 'rollback') {
          return { confirmedRoute: null, restored: null }
        }

        clearReconciledPickRoute(pickKey, token)

        return {
          confirmedRoute: null,
          restored: {
            policy: settlement.policy,
            repaintUi: !touchesPrimary || isActiveOwner(),
            revision: settlement.revision,
            snapshot: settlement.snapshot
          }
        }
      }

      // The PRIMARY profile's main agent lets the gateway decide persistence
      // (resolve_persist_behavior): session-only by default, persisted when
      // model.persist_switch_by_default is true or when no default has ever
      // been configured (the first-ever pick, so resolve_provider never falls
      // through to a leftover OPENAI_API_KEY env var — #86414). A plain pick
      // no longer silently rewrites config.yaml (#90235); Settings → Model
      // remains the explicit "set as default" door.
      //
      // Two things stay --session, deliberately:
      //  - a SECONDARY chat tile: picking a model there must not rewrite the
      //    profile default (the cross-session-contamination guard).
      //  - MoA (mixture-of-agents) presets: a transient orchestration choice
      //    that must never become the persisted global gateway default.
      const isSessionOnlyPreset = (selection.provider || '').toLowerCase() === 'moa'
      const scope = touchesPrimary && !isSessionOnlyPreset ? '' : ' --session'

      const requestSwitch = (confirmExpensiveModel = false) => {
        const sent = requestGateway<ModelSwitchResponse>('config.set', {
          session_id: liveSessionId,
          key: 'model',
          value: `${selection.model} --provider ${selection.provider}${scope}`,
          ...(confirmExpensiveModel ? { confirm_expensive_model: true } : {})
        })

        return trackChange(chatOnly ? 'reply' : 'message-box', liveSessionId, sent)
      }

      const finishSwitch = (
        result: ModelSwitchResponse | undefined,
        token: number,
        pick: typeof pendingPick | undefined
      ): boolean | DeferredModelPick => {
        // A pick made DURING a turn is queued by the gateway and applied at the
        // next turn start (`deferred`). Re-fetching now would answer with the
        // model still running and repaint the old name over the user's choice —
        // the switch publishes session.info when it lands, and that is what
        // re-syncs every surface.
        if (!result?.deferred) {
          if (composerGeneration !== undefined) {
            noteQueuedLaunchPick(liveSessionId, null, composerScope, token)
          }

          if (!hasPendingModelPick(pickKey)) {
            void queryClient.invalidateQueries(catalog)
          }
          pick?.acknowledgeApplied()

          return true
        }

        notify({
          id: `model-pick-deferred-${liveSessionId}`,
          kind: 'info',
          message: t.shell.modelMenu.pickDeferred(selection.model)
        })
        if (!pick) {
          return true
        }

        pick.acknowledgeDeferred(result.revision, getComposerSelectionScope() === windowScope ? composerGeneration : undefined)

        return deferredAnswer(pick, token, pick.intentGeneration)
      }

      try {
        const result = await requestSwitch()

        if (result?.confirm_required) {
          pendingPick.fail()
          // A newer pick already owns the pill; asking to confirm this one
          // would only offer to undo it.
          const { restored } = handleUnapplied(pickToken)

          if (!restored) {
            return false
          }

          restoreSnapshot(restored.snapshot, restored.repaintUi, restored.revision, restored.policy)

          // The user moved on to another session: its own slice is restored
          // above, but a dialog for a pick they abandoned would only offer to
          // undo the one they are making now.
          if (!restored.repaintUi) {
            return false
          }

          let retryToken: null | number = null
          let retryPick: typeof pendingPick | undefined
          const confirmation = Promise.withResolvers<{ model: string; provider: string } | null>()
          notePendingConfirmCommit(pickKey, selection, confirmation.promise)
          // ONE shared applier for guarded switches (#95293): the same
          // confirm flow the Bots editor routes through — never fork this
          // logic per surface.
          // Only awaited on request: `selectModel` answers "was the switch applied
          // NOW", and that answer only exists once the user answers the dialog.
          void surfaceModelSwitchConfirm({
            confirmMessage: result.confirm_message,
            owner,
            failureMessage: copy.modelSwitchFailed,
            // Staleness guard — the session or model can move on while the
            // dialog is open. Answering it must not clobber the newer choice:
            // bail (with a notice) if the live state no longer matches the
            // snapshot this prompt was created for.
            isStale: () =>
              lifetime.aborted || (touchesPrimary
                ? $activeSessionId.get() !== liveSessionId ||
                  ($sessionStates.get()[liveSessionId]?.model ?? $currentModel.get()) !== restored.snapshot.model ||
                  ($sessionStates.get()[liveSessionId]?.provider ?? $currentProvider.get()) !==
                    restored.snapshot.provider
                : !liveSessionId ||
                  $sessionStates.get()[liveSessionId]?.model !== restored.snapshot.model ||
                  $sessionStates.get()[liveSessionId]?.provider !== restored.snapshot.provider),
            model: selection.model,
            // The confirmed retry is a fresh pick in the ledger: it joins whatever is still in
            // flight, becomes the confirmed selection when it applies, and settles like any pick
            // when it fails — so an older pick failing later cannot restore what it replaced.
            repaint: () => {
              const retryBefore = readSnapshot()
              const retryBaseRevision = $sessionStates.get()[liveSessionId]?.revision
              paintSelection()
              cacheSelection(selection.provider, selection.model)
              retryToken = beginModelPick(pickKey, retryBefore, readSnapshot(), retryBaseRevision)
              pending(true)
              retryPick = trackPick(retryBaseRevision)
            },
            requestConfirmed: () => requestSwitch(true),
            finish: confirmedResult => {
              if (retryToken !== null) {
                handleApplied(retryToken, confirmedResult)
              }

              const answer = finishSwitch(confirmedResult, retryToken ?? pickToken, retryPick)

              if (typeof answer === 'object' && answer.committed) {
                void answer.committed.then(confirmation.resolve)
              } else {
                confirmation.resolve({
                  model: confirmedResult?.model || confirmedResult?.value || selection.model,
                  provider: confirmedResult?.provider || selection.provider
                })
              }
            },
            rollback: err => {
              retryPick?.fail()
              if (retryToken === null) {
                return
              }

              const { confirmedRoute, restored: retryRestored } = handleUnapplied(retryToken, err)

              if (retryRestored) {
                restoreSnapshot(
                  retryRestored.snapshot,
                  retryRestored.repaintUi,
                  retryRestored.revision,
                  retryRestored.policy
                )
              }

              if (confirmedRoute) {
                confirmation.resolve(confirmedRoute)

                return 'confirmed'
              }
            }
          }).then(applied => {
            if (!applied) {
              confirmation.resolve(null)
            }
          })

          return selection.awaitOutcome
            ? confirmation.promise.then(route => Boolean(route) && !superseded)
            : false
        }

        handleApplied(pickToken, result)

        return pickOutcome(finishSwitch(result, pickToken, pendingPick), selection.awaitOutcome, superseded)
      } catch (err) {
        pendingPick.fail()
        // An OLDER gateway refuses a mid-turn switch outright (4009) instead of
        // deferring it. Don't punish the user for a backend they haven't
        // updated: keep the pick painted as the composer's selection, which is
        // what the NEXT turn runs anyway. Current gateways never take this
        // path — they answer `deferred`.
        if (isBusySessionModelSwitch(err)) {
          handleApplied(pickToken)

          return true
        }

        // An abandoned pick (a newer one was made, or the user left the chat)
        // is not the user's current choice; its failure is not worth a toast.
        const abandoned =
          isPickSuperseded(pickKey, pickToken) || (inPrimary && $activeSessionId.get() !== liveSessionId)

        const { confirmedRoute, restored } = handleUnapplied(pickToken, err)

        if (restored) {
          restoreSnapshot(restored.snapshot, restored.repaintUi, restored.revision, restored.policy)
        }

        if (!abandoned && !confirmedRoute) {
          notifyModelSwitchError(err, copy.modelSwitchFailed, owner)
        }

        return Boolean(selection.awaitOutcome) && Boolean(confirmedRoute)
      }
    },
    [
      cacheOwnerConnectionId,
      cacheProfile,
      chatOnly,
      copy,
      queryClient,
      requestGateway,
      setupProfile,
      t,
      updateModelOptionsCache
    ]
  )

  return { applySavedMainModel, followDefaultModel, refreshCurrentModel, selectModel }
}

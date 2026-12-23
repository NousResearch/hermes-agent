import { LOCAL_CONNECTION_ID, type ModelOptionsResult } from '@hermes/shared'
import { type QueryClient } from '@tanstack/react-query'
import { useCallback, useRef } from 'react'

import type { ModelSelection } from '@/app/shell/model-menu-panel'
import { getGlobalModelInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { isBusySessionModelSwitch } from '@/lib/gateway-rpc'
import { surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import {
  customDefaultSupersedesPick,
  markCatalogPending,
  moaPickRemoved,
  modelOptionsQueryKey,
  modelSetupOwner,
  queueCatalogPick,
  requestModelOptions,
  withoutRouteUsage
} from '@/lib/model-options'
import { notifyModelSwitchError } from '@/lib/model-switch-error'
import { isTimeoutError } from '@/lib/with-timeout'
import { noteQueuedLaunchPick } from '@/store/composer-queued-pick'
import { clearDraftOptionEdits } from '@/store/draft-option-edits'
import { activeGatewayConnectionId } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import {
  $activeSessionId,
  $currentModel,
  $currentProvider,
  $currentReasoningEffortWire,
  $defaultReasoningEffort,
  getComposerModelSelection,
  getComposerSelectionGeneration,
  getComposerSelectionScope,
  getCurrentModelSource,
  markComposerSelectionManual,
  releaseComposerModelSelection,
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
import { isSessionOwnerRoute, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates, runtimeSessionOwner, sessionTileDelegate } from '@/store/session-states'

import {
  type AuthoritativeModelState,
  type AuthoritativePolicySnapshot,
  beginModelPick,
  bumpModelPickEpoch,
  clearReconciledPickRoute,
  hasPendingModelPick,
  isPickSuperseded,
  modelPickKey,
  type ModelPickSnapshot,
  noteReconciledPickRoute,
  retireModelPickEpoch,
  settleModelPick
} from './model-pick-ledger'
import { monotonicRevision } from './use-message-stream/utils'

interface ModelControlsOptions {
  cacheOwnerConnectionId?: string
  /** Desktop route alias for provider setup; cacheProfile may be a backend target. */
  setupProfile?: string
  cacheProfile?: string
  queryClient: QueryClient
  refreshHermesConfig?: (force?: boolean) => Promise<void>
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
}

interface ModelSwitchResponse {
  confirm_message?: string
  confirm_required?: boolean
  deferred?: boolean
  model?: string
  provider?: string
  revision?: number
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
    modelFollowsDefault?: boolean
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
    const followsChanged =
      next.modelFollowsDefault !== undefined && Boolean(state.modelFollowsDefault) !== next.modelFollowsDefault

    const wire =
      next.policy?.reasoningEffortWire ?? next.reasoningEffortWire ?? (routeChanged ? '' : state.reasoningEffortWire)

    const revision = monotonicRevision(state.revision, next.revision)
    const modelRevision = monotonicRevision(state.modelRevision, next.revision)

    if (
      !routeChanged &&
      !followsChanged &&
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
      ...(next.modelFollowsDefault !== undefined ? { modelFollowsDefault: next.modelFollowsDefault } : {}),
      provider: next.provider,
      reasoningEffortWire: wire,
      ...livePolicyPatch(next.policy),
      ...(revision !== undefined ? { revision } : {}),
      ...(modelRevision !== undefined ? { modelRevision } : {})
    }
  })
}

function isConfirmedRouteTimeout(confirmedSameRoute: boolean, err: unknown): boolean {
  return confirmedSameRoute && isRpcTimeoutError(err)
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

function receiptFromSwitchResult(selection: ModelSelection, result: ModelSwitchResponse | undefined) {
  if (!result) {
    return undefined
  }

  return {
    model: result.model || selection.model,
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

function readCachedDefaultRoute(
  queryClient: QueryClient,
  profile: string,
  sessionId: string,
  ownerConnectionId: string | undefined,
  fallback: { model: string; provider: string }
): { model: string; provider: string } {
  const sessionCatalog = queryClient.getQueryData<ModelOptionsResult>(
    modelOptionsQueryKey(profile, sessionId, ownerConnectionId)
  )
  const globalCatalog = queryClient.getQueryData<ModelOptionsResult>(
    modelOptionsQueryKey(profile, null, ownerConnectionId)
  )

  return {
    model: sessionCatalog?.default_model || globalCatalog?.default_model || globalCatalog?.model || fallback.model,
    provider:
      sessionCatalog?.default_provider || globalCatalog?.default_provider || globalCatalog?.provider || fallback.provider
  }
}

function paintDefaultFollowRoute(
  liveSessionId: string,
  touchesPrimary: boolean,
  route: { model: string; modelFollowsDefault?: boolean; provider: string; revision?: number }
): void {
  paintLiveSessionState(liveSessionId, route)

  if (touchesPrimary && $activeSessionId.get() === liveSessionId) {
    setCurrentModelTransient(route.model)
    setCurrentProviderTransient(route.provider)
  }
}

function sessionBelongsToSavedProfile(
  owner: SessionOwnerScope,
  profile: string,
  connectionId: string | undefined
): boolean {
  if (!owner) {
    return true
  }

  const savedProfile = normalizeProfileKey(profile)
  const savedConn = (connectionId || activeGatewayConnectionId() || LOCAL_CONNECTION_ID).trim()

  if (typeof owner === 'string') {
    return savedConn === LOCAL_CONNECTION_ID && normalizeProfileKey(owner) === savedProfile
  }

  if (isSessionOwnerRoute(owner)) {
    const ownerConn = owner.connectionId.trim() || LOCAL_CONNECTION_ID
    const ownerTarget = normalizeProfileKey(owner.targetProfile ?? owner.profile)

    return ownerConn === savedConn && (ownerTarget === savedProfile || normalizeProfileKey(owner.profile) === savedProfile)
  }

  return true
}

export function useModelControls({
  cacheOwnerConnectionId,
  cacheProfile,
  setupProfile,
  queryClient,
  refreshHermesConfig,
  requestGateway
}: ModelControlsOptions) {
  const { t } = useI18n()
  const copy = t.desktop
  const profileRefreshEpochRef = useRef(0)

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

        return { ...prev, provider, model, providers }
      }

      queryClient.setQueryData<ModelOptionsResult>(modelOptionsQueryKey(profile, sessionId, ownerConnectionId), patch)

      if (includeGlobal) {
        queryClient.setQueryData<ModelOptionsResult>(modelOptionsQueryKey(profile, null, ownerConnectionId), patch)
      }
    },
    [cacheOwnerConnectionId, cacheProfile, queryClient]
  )

  // Settings → Model writes the profile default. Sessions following the default
  // adopt the new route immediately; pinned sessions keep their own model while
  // their picker's "Use default (<model>)" label refreshes to the new default.
  const applySavedMainModel = useCallback(
    (provider: string, model: string) => {
      const liveSessionId = $activeSessionId.get()
      const profile = cacheProfile || $activeGatewayProfile.get()

      setCurrentModelSource('default')

      if (!liveSessionId) {
        setCurrentProvider(provider)
        setCurrentModel(model)
      }

      updateModelOptionsCache(null, provider, model, false, profile)
      queryClient.setQueryData<ModelOptionsResult>(
        modelOptionsQueryKey(profile, null, cacheOwnerConnectionId),
        prev =>
          prev && ('default_model' in prev || 'default_provider' in prev)
            ? { ...prev, default_model: model, default_provider: provider }
            : prev
      )

      const states = $sessionStates.get()

      for (const [sid, state] of Object.entries(states)) {
        if (!sessionBelongsToSavedProfile(state.owner ?? runtimeSessionOwner(sid), profile, cacheOwnerConnectionId)) {
          continue
        }

        const key = modelOptionsQueryKey(profile, sid, cacheOwnerConnectionId)

        queryClient.setQueryData<ModelOptionsResult>(key, prev =>
          prev
            ? {
                ...prev,
                ...(state.modelFollowsDefault ? { model, provider } : {}),
                default_model: model,
                default_provider: provider
              }
            : prev
        )

        if (state.modelFollowsDefault) {
          paintDefaultFollowRoute(sid, sid === liveSessionId, { model, provider, modelFollowsDefault: true })
          void queryClient.invalidateQueries({ exact: true, queryKey: key })
        }
      }
    },
    [cacheOwnerConnectionId, cacheProfile, queryClient, updateModelOptionsCache]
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

  // Return a draft OR an open chat to following Settings → Model.
  // On a draft this drops the sticky manual pin so the next session.create
  // follows the profile default; on an open chat it sends `/model reset` so
  // the session stops pinning a model and follows future default edits too.
  const followDefaultModel = useCallback(
    async (sessionId?: null | string): Promise<boolean> => {
      const primaryRuntimeId = $activeSessionId.get()
      const liveSessionId = sessionId !== undefined ? (sessionId ?? null) : primaryRuntimeId
      const touchesPrimary = !liveSessionId || liveSessionId === primaryRuntimeId

      if (touchesPrimary) {
        setCurrentModelSource('default')
      }

      if (!liveSessionId) {
        clearDraftOptionEdits()
        setCurrentReasoningEffort($defaultReasoningEffort.get())
        setCurrentFastMode(false)
        setCurrentServiceTier('')
        await Promise.all([refreshCurrentModel(), refreshHermesConfig?.()])

        return true
      }

      const liveGatewayProfile = cacheProfile || $activeGatewayProfile.get()
      const owner = modelSetupOwner(cacheOwnerConnectionId, liveGatewayProfile, setupProfile)
      const prevState = $sessionStates.get()[liveSessionId]
      const prev = {
        follows: Boolean(prevState?.modelFollowsDefault),
        model: prevState?.model ?? (touchesPrimary ? $currentModel.get() : ''),
        provider: prevState?.provider ?? (touchesPrimary ? $currentProvider.get() : '')
      }
      const target = readCachedDefaultRoute(queryClient, liveGatewayProfile, liveSessionId, cacheOwnerConnectionId, prev)

      if (target.model) {
        paintDefaultFollowRoute(liveSessionId, touchesPrimary, { ...target, modelFollowsDefault: true })
      }

      try {
        const result = await requestGateway<ModelSwitchResponse>('config.set', {
          session_id: liveSessionId,
          key: 'model',
          value: 'reset'
        })
        const nextModel = result?.model || target.model || prev.model
        const nextProvider = result?.provider || target.provider || prev.provider
        const revision = !result?.deferred && typeof result?.revision === 'number' ? result.revision : undefined

        paintDefaultFollowRoute(liveSessionId, touchesPrimary, {
          model: nextModel,
          modelFollowsDefault: true,
          provider: nextProvider,
          revision
        })

        if (result?.deferred) {
          notify({
            id: `model-pick-deferred-${liveSessionId}`,
            kind: 'info',
            message: t.shell.modelMenu.pickDeferred(nextModel)
          })
        } else {
          const catalogKey = modelOptionsQueryKey(liveGatewayProfile, liveSessionId, cacheOwnerConnectionId)
          updateModelOptionsCache(liveSessionId, nextProvider, nextModel, false, liveGatewayProfile)
          void queryClient.invalidateQueries({ exact: true, queryKey: catalogKey })
        }

        return true
      } catch (err) {
        paintDefaultFollowRoute(liveSessionId, touchesPrimary, {
          model: prev.model,
          modelFollowsDefault: prev.follows,
          provider: prev.provider
        })
        notifyModelSwitchError(err, copy.modelSwitchFailed, owner)

        return false
      }
    },
    [
      cacheOwnerConnectionId,
      cacheProfile,
      copy.modelSwitchFailed,
      queryClient,
      refreshCurrentModel,
      refreshHermesConfig,
      requestGateway,
      setupProfile,
      t,
      updateModelOptionsCache
    ]
  )

  // Returns whether the switch was applied so callers can await it before
  // applying follow-up changes. `true` means applied (or deferred/busy-queued
  // for the next turn). `false` means NOT applied — either pending
  // confirmation (warning with Confirm action already shown, pill rolled back)
  // or a real failure (error toast). Callers must NOT treat `false` as a
  // generic failure: for `pending` the gateway intentionally returned
  // `confirm_required` and no error should be surfaced.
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
    async (selection: ModelSelection): Promise<boolean> => {
      const primaryRuntimeId = $activeSessionId.get()
      const liveSessionId = 'sessionId' in selection ? (selection.sessionId ?? null) : primaryRuntimeId
      const touchesPrimary = !liveSessionId || liveSessionId === primaryRuntimeId

      const readSnapshot = (): ModelPickSnapshot => {
        // The slice is the rollback baseline, not the composer globals: the pill
        // renders `view.$model`, which is slice-first for a live session, so a
        // snapshot taken from the globals would paint a model the gateway never
        // accepted back into the pill when a switch is rejected. The globals stay
        // as the fallback for a session that has no slice yet (cold resume);
        // `composerSelection` pins the persisted pick separately.
        const liveState = liveSessionId ? $sessionStates.get()[liveSessionId] : undefined

        return {
          composerSelection: getComposerModelSelection(),
          model: liveState ? liveState.model : touchesPrimary ? $currentModel.get() : '',
          ...(liveState ? { modelFollowsDefault: Boolean(liveState.modelFollowsDefault) } : {}),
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
      const composerScope = getComposerSelectionScope()
      const liveGatewayProfile = cacheProfile || $activeGatewayProfile.get()
      const owner = modelSetupOwner(cacheOwnerConnectionId, liveGatewayProfile, setupProfile)

      const paintSelection = () => {
        if (touchesPrimary) {
          setCurrentModel(selection.model)
          setCurrentProvider(selection.provider)
          markComposerSelectionManual()
        }

        // Optimistic — session.info confirms; a failed pick rolls back. The wire stamp belongs to
        // the old route, so it is withdrawn until session.info re-stamps it.
        paintLiveSessionState(liveSessionId, {
          model: selection.model,
          modelFollowsDefault: false,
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
          setCurrentModel(snapshot.composerSelection.model)
          setCurrentProvider(snapshot.composerSelection.provider)
          setCurrentModelSource(snapshot.composerSelection.source)
          // Restore runtime paint/stamp separately; neither is sticky launch intent.
          setCurrentModelTransient(snapshot.model)
          setCurrentProviderTransient(snapshot.provider)
          setCurrentReasoningEffortWire(snapshot.reasoningEffortWire)
          applyRollbackPolicyGlobals(policy)
        }

        // The session's own slice and model-options cache describe that session,
        // so both must roll back even after the user navigated elsewhere.
        paintLiveSessionState(liveSessionId, {
          model: snapshot.model,
          ...(snapshot.modelFollowsDefault !== undefined
            ? { modelFollowsDefault: snapshot.modelFollowsDefault }
            : {}),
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

      paintSelection()
      cacheSelection(selection.provider, selection.model)

      // No live session yet: session.create snapshots the persisted composer pick
      // (not the runtime display) and applies it as that session's override.
      if (!liveSessionId) {
        bumpModelPickEpoch(modelPickKey('draft', cacheOwnerConnectionId, liveGatewayProfile))

        return true
      }

      // Per owner: another owner can hold a session with the same id (imports).
      const pickKey = modelPickKey(liveSessionId, cacheOwnerConnectionId, liveGatewayProfile)
      const pickToken = beginModelPick(pickKey, before, readSnapshot(), baseRevision)
      pending(true)

      const handleApplied = (token: number, result?: ModelSwitchResponse) => {
        const receipt = receiptFromSwitchResult(selection, result)

        const settlement = settleModelPick(pickKey, token, true, {
          liveAuthoritative: readLiveAuthoritative(liveSessionId),
          receipt
        })
        // Track the ledger's confirmed route even under a newer optimistic pick.
        // A rejection restores that route, not necessarily the running one.
        if (
          settlement.kind === 'reconcile' ||
          (settlement.kind === 'keep' && (settlement.confirmedWhilePending || settlement.superseded === false))
        ) {
          queueCatalogPick(
            queryClient.getQueryCache().find(catalog),
            result?.deferred ? selection : undefined,
            result?.revision ?? baseRevision
          )
        }
        pending(hasPendingModelPick(pickKey))

        if (settlement.kind !== 'reconcile') {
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
      const handleUnapplied = (token: number) => {
        const settlement = settleModelPick(pickKey, token, false, {
          liveAuthoritative: readLiveAuthoritative(liveSessionId)
        })

        pending(hasPendingModelPick(pickKey))
        if (settlement.kind === 'overtaken') {
          const auth = settlement.authoritative
          const liveState = $sessionStates.get()[liveSessionId]
          const confirmedSameRoute = auth.model === selection.model && auth.provider === selection.provider

          cacheSelection(auth.provider || liveState?.provider || '', auth.model || liveState?.model || '')

          if (touchesPrimary && !confirmedSameRoute) {
            releaseComposerModelSelection(selection, composerScope)
          }

          return {
            confirmedSameRoute,
            restored: null as null | {
              policy?: AuthoritativePolicySnapshot
              repaintUi: boolean
              revision?: number
              snapshot: ModelPickSnapshot
            }
          }
        }

        if (settlement.kind !== 'rollback') {
          return { confirmedSameRoute: false, restored: null }
        }

        clearReconciledPickRoute(pickKey, token)

        const movedAway = touchesPrimary && $activeSessionId.get() !== liveSessionId

        if (movedAway) {
          releaseComposerModelSelection(selection, composerScope)
        }

        return {
          confirmedSameRoute: false,
          restored: {
            policy: settlement.policy,
            repaintUi: !movedAway,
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

      const requestSwitch = (confirmExpensiveModel = false) =>
        requestGateway<ModelSwitchResponse>('config.set', {
          session_id: liveSessionId,
          key: 'model',
          value: `${selection.model} --provider ${selection.provider}${scope}`,
          ...(confirmExpensiveModel ? { confirm_expensive_model: true } : {})
        })

      const finishSwitch = (result: ModelSwitchResponse | undefined, token: number) => {
        noteQueuedLaunchPick(liveSessionId, touchesPrimary && result?.deferred ? selection : null, composerScope, token)

        // A pick made DURING a turn is queued by the gateway and applied at the
        // next turn start (`deferred`). Re-fetching now would answer with the
        // model still running and repaint the old name over the user's choice —
        // the switch publishes session.info when it lands, and that is what
        // re-syncs every surface.
        if (!result?.deferred) {
          if (!hasPendingModelPick(pickKey)) {
            void queryClient.invalidateQueries(catalog)
          }
        } else {
          notify({
            id: `model-pick-deferred-${liveSessionId}`,
            kind: 'info',
            message: t.shell.modelMenu.pickDeferred(selection.model)
          })
        }
      }

      try {
        const result = await requestSwitch()

        if (result?.confirm_required) {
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
          // ONE shared applier for guarded switches (#95293): the same
          // confirm flow the Bots editor routes through — never fork this
          // logic per surface.
          // Not awaited: `selectModel` answers "was the switch applied NOW",
          // and that answer only exists once the user answers the dialog.
          void surfaceModelSwitchConfirm({
            confirmMessage: result.confirm_message,
            owner,
            failureMessage: copy.modelSwitchFailed,
            // Staleness guard — the session or model can move on while the
            // dialog is open. Answering it must not clobber the newer choice:
            // bail (with a notice) if the live state no longer matches the
            // snapshot this prompt was created for.
            isStale: () =>
              touchesPrimary
                ? $activeSessionId.get() !== liveSessionId ||
                  ($sessionStates.get()[liveSessionId]?.model ?? $currentModel.get()) !== restored.snapshot.model ||
                  ($sessionStates.get()[liveSessionId]?.provider ?? $currentProvider.get()) !==
                    restored.snapshot.provider
                : !liveSessionId ||
                  $sessionStates.get()[liveSessionId]?.model !== restored.snapshot.model ||
                  $sessionStates.get()[liveSessionId]?.provider !== restored.snapshot.provider,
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
            },
            requestConfirmed: () => requestSwitch(true),
            finish: confirmedResult => {
              if (retryToken !== null) {
                handleApplied(retryToken, confirmedResult)
              }

              finishSwitch(confirmedResult, retryToken ?? pickToken)
            },
            rollback: err => {
              if (retryToken === null) {
                return
              }

              const { confirmedSameRoute, restored: retryRestored } = handleUnapplied(retryToken)

              if (retryRestored) {
                restoreSnapshot(
                  retryRestored.snapshot,
                  retryRestored.repaintUi,
                  retryRestored.revision,
                  retryRestored.policy
                )
              }

              if (isConfirmedRouteTimeout(confirmedSameRoute, err)) {
                return 'confirmed'
              }
            }
          })

          return false
        }

        handleApplied(pickToken, result)
        finishSwitch(result, pickToken)

        return true
      } catch (err) {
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
          isPickSuperseded(pickKey, pickToken) || (touchesPrimary && $activeSessionId.get() !== liveSessionId)

        const { confirmedSameRoute, restored } = handleUnapplied(pickToken)

        if (restored) {
          restoreSnapshot(restored.snapshot, restored.repaintUi, restored.revision, restored.policy)
        }

        if (!abandoned && !isConfirmedRouteTimeout(confirmedSameRoute, err)) {
          notifyModelSwitchError(err, copy.modelSwitchFailed, owner)
        }

        return false
      }
    },
    [cacheOwnerConnectionId, cacheProfile, copy, queryClient, requestGateway, setupProfile, t, updateModelOptionsCache]
  )

  return { applySavedMainModel, followDefaultModel, refreshCurrentModel, selectModel }
}

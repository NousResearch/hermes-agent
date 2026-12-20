import { tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { translateNow } from '@/i18n'
import { surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import { modelOptionsQueryKey, queueCatalogPick, releaseCatalogPick } from '@/lib/model-options'
import { notifyModelSwitchError } from '@/lib/model-switch-error'
import { clearPendingModelPick, getPendingModelPick, getPendingModelPicks, releaseQueuedLaunchPick } from '@/store/composer-queued-pick'
import { activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $cronSessions,
  $currentModel,
  $currentProvider,
  $messagingSessions,
  $sessions,
  composerScopeForOwner,
  getComposerSelectionScope,
  setCurrentModelTransient,
  setCurrentProviderTransient
} from '@/store/session'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles, knownOwnerForSession, storedSessionIdForRuntimeId } from '@/store/session-states'

import { isActiveModelPickOwner, matchesCommittedModelPick, modelPickKey } from '../../model-pick-ledger'

import type { GatewayEventContext } from './types'

/**
 * A model pick made during a turn ("applies from your next message") resolves at the next turn
 * boundary. When it does not apply, the owner says so on `session.updated`:
 *  - `refused` (with a reason): show the named refusal and paint the committed model again;
 *  - `confirmation_required`: a guarded target asks, through the same dialog as an idle pick.
 * Applied picks announce themselves through session.info like any switch.
 */
/** Paint the committed selection back over a pick that did not apply. Only for the active profile's
 *  own session, and only while the composer still shows that pick (a newer pick or a navigation wins). */
function repaintCommitted(
  { deps, sessionId }: Pick<GatewayEventContext, 'deps' | 'sessionId'>,
  target: unknown,
  targetProvider: unknown,
  model: string,
  provider: string
) {
  const matches = (shownModel: unknown, shownProvider: unknown) =>
    (shownModel === target && (!targetProvider || shownProvider === targetProvider)) ||
    (typeof shownModel === 'string' && typeof shownProvider === 'string' && typeof target === 'string' &&
      matchesCommittedModelPick(
        { model: shownModel, provider: shownProvider },
        target,
        typeof targetProvider === 'string' && targetProvider ? targetProvider : shownProvider
      ))
  deps.updateSessionState(sessionId!, state =>
    matches(state.model, state.provider) ? { ...state, model, ...(provider ? { provider } : {}) } : state
  )

  if (deps.activeSessionIdRef.current === sessionId && matches($currentModel.get(), $currentProvider.get())) {
    setCurrentModelTransient(model)

    if (provider) {
      setCurrentProviderTransient(provider)
    }
  }
}

// Classic and canonical events may name opposite sides of a remote profile alias.
// Only split tiles key picks and catalogs by backend target. Primary, RPC and login use the Desktop alias.
export function pickOwner({ deps, event, sessionId, fromActiveSource }: GatewayEventContext) {
  const profile = event.profile ?? deps.activeGatewayProfile
  const tiles = $sessionTiles.get()
  const storedId = event.connectionId && sessionId ? storedSessionIdForRuntimeId(sessionId) : null
  // tileOwnerRoute also resolves rows and hints for sessions that aren't open tiles.
  const isTile = storedId !== null && tiles.some(tile => tile.storedSessionId === storedId)
  const route = isTile
    ? tileOwnerRoute(tiles, [...$sessions.get(), ...$cronSessions.get(), ...$messagingSessions.get()], storedId)
    : event.connectionId ? knownOwnerForSession(sessionId) : undefined
  const remote = isSessionOwnerRoute(route) && route.connectionId === event.connectionId &&
    (profile === route.profile || profile === route.targetProfile) ? route : undefined
  const tileRoute = isTile ? remote : undefined
  const setupProfile = remote?.profile ?? profile
  const catalogProfile = tileRoute?.targetProfile || setupProfile
  const ownSource = remote && !tileRoute ? isActiveModelPickOwner(event.connectionId, setupProfile) : fromActiveSource()
  const key = sessionId
    ? modelPickKey(sessionId, event.connectionId, catalogProfile, tileRoute?.targetProfile ? undefined : ownSource)
    : ''

  return { catalogProfile, key, ownSource, setupProfile }
}

// The queued-pick record lives with the owner whose composer saved it: another owner's event names its own.
function queuedPickScope(ownSource: boolean, event: GatewayEventContext['event'], profile: string): null | string {
  if (ownSource) {
    return getComposerSelectionScope()
  }

  return event.connectionId ? composerScopeForOwner(event.connectionId, profile) : null
}

/** Classic session.info can echo the queue before the old turn finishes. */
export function observeSessionInfoModelPick(
  key: string,
  payload: NonNullable<GatewayEventContext['payload']>,
  canConfirmRoute: boolean
): void {
  const { model, provider, model_switch_pending: queued, revision, running } = payload

  if (!model || !provider || queued || (revision !== undefined && !canConfirmRoute)) {
    return
  }

  const picks = getPendingModelPicks(key)

  if (queued === undefined && running === false) {
    for (const pick of picks) {
      pick.sawClassicTurnEnd = true
    }

    return
  }

  const applied = picks.find(pick =>
    (revision === undefined
      ? queued === false || running === undefined || pick.sawClassicTurnEnd
      : revision > (pick.baseRevision ?? -1)) &&
    matchesCommittedModelPick(pick.target, model, provider, payload)
  )
  applied?.finish({ model, provider })
}

function dropClassicModelPick(ctx: GatewayEventContext, payload: NonNullable<GatewayEventContext['payload']>): void {
  const { catalogProfile, key } = pickOwner(ctx)
  const picks = getPendingModelPicks(key)
  const { target_model: model, target_provider: provider } = payload
  const targetProvider = typeof provider === 'string' && provider ? provider : undefined
  const dropped = typeof model === 'string'
    ? picks.find(pick => matchesCommittedModelPick(pick.target, model, targetProvider ?? pick.target.provider))
    : picks.at(-1)

  if (dropped) {
    dropped.finish(null)
    releaseAndInvalidateCatalog(ctx, catalogProfile, dropped.target.model, dropped.target.provider)
  } else if (typeof model === 'string' && model) {
    // The catalog can outlive the component that tracked the pick.
    releaseAndInvalidateCatalog(ctx, catalogProfile, model, targetProvider)
  }
}

function releaseAndInvalidateCatalog(
  { deps, event, sessionId }: GatewayEventContext,
  profile: string,
  model: unknown,
  provider?: unknown
): void {
  const filters = { queryKey: modelOptionsQueryKey(profile, sessionId, event.connectionId), exact: true }
  const targetProvider = typeof provider === 'string' && provider ? provider : undefined
  releaseCatalogPick(
    deps.queryClient.getQueryCache?.().find(filters),
    model,
    targetProvider,
    undefined,
    (target, committedModel, committedProvider) => matchesCommittedModelPick(target, committedModel, committedProvider)
  )
  void deps.queryClient.invalidateQueries(filters)
}

function refuseDeferredModelPick(ctx: GatewayEventContext, update: Record<string, unknown>): void {
  const { event, sessionId } = ctx
  const { catalogProfile, key, ownSource, setupProfile } = pickOwner(ctx)
  const picks = getPendingModelPicks(key)
  const targetModel = typeof update.target_model === 'string' && update.target_model ? update.target_model : undefined
  const targetProvider =
    typeof update.target_provider === 'string' && update.target_provider ? update.target_provider : undefined
  const refused = targetModel
    ? picks.find(pick => matchesCommittedModelPick(pick.target, targetModel, targetProvider ?? pick.target.provider))
    : undefined
  const refusedModel = refused?.target.model ?? update.target_model
  const refusedProvider = refused?.target.provider ?? targetProvider

  refused?.finish(null)

  releaseQueuedLaunchPick(sessionId!, refusedModel, queuedPickScope(ownSource, event, setupProfile), refusedProvider)

  if (typeof update.model === 'string' && ownSource && (!picks.length || (refused && refused === picks[0]))) {
    repaintCommitted(ctx, refusedModel, refusedProvider, update.model, typeof update.provider === 'string' ? update.provider : '')
  }

  releaseAndInvalidateCatalog(ctx, catalogProfile, refusedModel, refusedProvider)
  const error = Object.assign(new Error(String(update.reason ?? 'refused')), { data: update })
  notifyModelSwitchError(error, translateNow('desktop.modelSwitchFailed'), { connectionId: event.connectionId, profile: setupProfile })
}

function confirmDeferredModelPick(ctx: GatewayEventContext, update: Record<string, unknown>): void {
  const { deps, event, sessionId } = ctx
  const { catalogProfile, key, ownSource, setupProfile: profile } = pickOwner(ctx)
  const pending = getPendingModelPick(key)
  const pick = (update.payload ?? {}) as { model?: string; provider?: string; reasoning?: string }
  const target = String(update.target_model ?? pick.model ?? '')
  const requestedModel = pick.model ?? target
  const requestedProvider = typeof pick.provider === 'string' && pick.provider ? pick.provider : undefined

  if (pending && !matchesCommittedModelPick(pending.target, requestedModel, requestedProvider ?? pending.target.provider)) {
    return
  }

  const targetModel = pending?.target.model ?? requestedModel
  const targetProvider = pending?.target.provider ?? requestedProvider
  const connectionId = event.connectionId ?? activeGatewayConnectionId()
  const scope = queuedPickScope(ownSource, event, profile)
  const before = { model: $currentModel.get(), provider: $currentProvider.get() }
  const invalidate = () => releaseAndInvalidateCatalog(ctx, catalogProfile, targetModel, targetProvider)
  const isStale = () => pending
    ? getPendingModelPick(key) !== pending
    : $currentModel.get() !== before.model || $currentProvider.get() !== before.provider

  void surfaceModelSwitchConfirm({
    confirmMessage: typeof update.confirm_message === 'string' ? update.confirm_message : undefined,
    failureMessage: translateNow('desktop.modelSwitchFailed'),
    isStale,
    model: target,
    owner: { connectionId, profile },
    // The resend includes the owner's token and the whole selection, including reasoning.
    requestConfirmed: () =>
      requestGatewayForAgent<{
        confirm_required?: boolean
        deferred?: boolean
        model?: string
        provider?: string
        revision?: number
        status?: string
      }>(connectionId, profile, 'session.model', { confirm: update.confirm, payload: pick, session_id: sessionId }),
    finish: result => {
      if (result?.status === 'refused') {
        pending?.finish(null)
        invalidate()

        return
      }

      if (result?.deferred) {
        if (typeof result.revision === 'number') {
          if (pending) {
            pending.baseRevision = result.revision
          }

          if (targetProvider) {
            const queryKey = modelOptionsQueryKey(catalogProfile, sessionId, event.connectionId)
            queueCatalogPick(
              deps.queryClient.getQueryCache?.().find({ queryKey, exact: true }),
              { model: targetModel, provider: targetProvider },
              result.revision
            )
          }
        }

        return
      }

      if (result?.model && result.provider) {
        pending?.finish({ model: result.model, provider: result.provider })
      }

      invalidate()
    }
  }).then(applied => {
    if (applied) {
      return
    }

    const repaint = !isStale()
    pending?.finish(null)
    releaseQueuedLaunchPick(sessionId!, targetModel, scope, targetProvider)

    if (typeof update.committed_model === 'string' && ownSource && repaint) {
      repaintCommitted(ctx, targetModel, targetProvider, update.committed_model,
        typeof update.committed_provider === 'string' ? update.committed_provider : '')
    }
    if (repaint) {
      invalidate()
    }
  })
}

function handleEffortRefusal(ctx: GatewayEventContext): boolean {
  const update = ctx.payload as Record<string, unknown> | undefined

  if ((ctx.event.type as string) !== 'session.updated' || update?.operation !== 'reasoning' || update.status !== 'refused') {
    return false
  }

  if (ctx.sessionId && ctx.fromActiveSource()) {
    notifyError(new Error(String(update.detail ?? update.reason ?? 'refused')), translateNow('settings.model.reasoning'))
  }

  return true
}

export function handleDeferredPickEvent(ctx: GatewayEventContext): boolean {
  const { event, payload, sessionId } = ctx

  if (!sessionId) {
    return handleEffortRefusal(ctx)
  }

  if (event.type === 'notification.show' && (payload?.key === 'model_switch.dropped' || payload?.id === 'model_switch.dropped')) {
    dropClassicModelPick(ctx, payload)

    return false // The status handler still shows the gateway's warning.
  }

  // Receipt broadcasts are not in the generated event map; the dispatch fence passes them through.
  const update = payload as Record<string, unknown> | undefined

  if ((event.type as string) !== 'session.updated' || !update ||
      (typeof update.session_id === 'string' && update.session_id !== sessionId)) {
    return false
  }

  if (update.operation === 'delete') {
    clearPendingModelPick(pickOwner(ctx).key)

    return false
  }

  if (update.operation !== 'model') {
    return handleEffortRefusal(ctx)
  }

  if (update.status === 'refused') {
    refuseDeferredModelPick(ctx, update)

    return true
  }

  if (update.status === 'confirmation_required' && typeof update.confirm === 'string') {
    confirmDeferredModelPick(ctx, update)

    return true
  }

  return false
}

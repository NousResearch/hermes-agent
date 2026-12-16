import { translateNow } from '@/i18n'
import { surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import { modelOptionsQueryKey, releaseCatalogPick } from '@/lib/model-options'
import { clearPendingModelPick, getPendingModelPick, getPendingModelPicks, releaseQueuedLaunchPick } from '@/store/composer-queued-pick'
import { activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $currentModel,
  $currentProvider,
  composerScopeForOwner,
  getComposerSelectionScope,
  setCurrentModelTransient,
  setCurrentProviderTransient
} from '@/store/session'

import { matchesCommittedModelPick, modelPickKey } from '../../model-pick-ledger'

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
  model: string,
  provider: string
) {
  deps.updateSessionState(sessionId!, state => ({ ...state, model, ...(provider ? { provider } : {}) }))

  if (deps.activeSessionIdRef.current === sessionId && $currentModel.get() === target) {
    setCurrentModelTransient(model)

    if (provider) {
      setCurrentProviderTransient(provider)
    }
  }
}

// The queued-pick record lives with the owner whose composer saved it: another owner's event names its own.
function queuedPickScope(ownSource: boolean, event: GatewayEventContext['event']): null | string {
  if (ownSource) {
    return getComposerSelectionScope()
  }

  return event.connectionId ? composerScopeForOwner(event.connectionId, event.profile ?? '') : null
}

/** Classic session.info can echo the queue before the old turn finishes. */
export function observeClassicModelPick(key: string, payload: NonNullable<GatewayEventContext['payload']>): void {
  const { model, provider, model_switch_pending: queued, running } = payload

  if (!model || !provider || queued) {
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
    (queued === false || running === undefined || pick.sawClassicTurnEnd) &&
    matchesCommittedModelPick(pick.target, model, provider, payload)
  )
  applied?.finish({ model, provider })
}

function dropClassicModelPick(ctx: GatewayEventContext, key: string, payload: NonNullable<GatewayEventContext['payload']>): void {
  const picks = getPendingModelPicks(key)
  const { target_model: model, target_provider: provider } = payload
  const targetProvider = typeof provider === 'string' && provider ? provider : undefined
  const dropped = typeof model === 'string'
    ? picks.find(pick => matchesCommittedModelPick(pick.target, model, targetProvider ?? pick.target.provider))
    : picks.at(-1)

  if (dropped) {
    dropped.finish(null)
    releaseAndInvalidateCatalog(ctx, dropped.target.model, dropped.target.provider)
  } else if (typeof model === 'string' && model) {
    // The catalog can outlive the component that tracked the pick.
    releaseAndInvalidateCatalog(ctx, model, targetProvider)
  }
}

function releaseAndInvalidateCatalog(
  { deps, event, sessionId }: GatewayEventContext,
  model: unknown,
  provider?: unknown
): void {
  const profile = event.profile ?? deps.activeGatewayProfile
  const filters = { queryKey: modelOptionsQueryKey(profile, sessionId, event.connectionId), exact: true }
  releaseCatalogPick(deps.queryClient.getQueryCache?.().find(filters), model, provider)
  void deps.queryClient.invalidateQueries(filters)
}

function refuseDeferredModelPick(ctx: GatewayEventContext, key: string, update: Record<string, unknown>): void {
  const { event, sessionId } = ctx
  const ownSource = ctx.fromActiveSource()
  const picks = getPendingModelPicks(key)
  const refused = picks.find(pick => pick.target.model === update.target_model &&
    (typeof update.target_provider !== 'string' || pick.target.provider === update.target_provider))

  refused?.finish(null)

  releaseQueuedLaunchPick(sessionId!, update.target_model, queuedPickScope(ownSource, event))

  if (typeof update.model === 'string' && ownSource && refused === picks[0]) {
    repaintCommitted(ctx, update.target_model, update.model, typeof update.provider === 'string' ? update.provider : '')
  }

  releaseAndInvalidateCatalog(ctx, update.target_model, update.target_provider)
  notifyError(new Error(String(update.reason ?? 'refused')), translateNow('desktop.modelSwitchFailed'))
}

function confirmDeferredModelPick(ctx: GatewayEventContext, key: string, update: Record<string, unknown>): void {
  const { deps, event, sessionId } = ctx
  const pending = getPendingModelPick(key)
  const pick = (update.payload ?? {}) as { model?: string; provider?: string; reasoning?: string }
  const target = String(update.target_model ?? pick.model ?? '')
  const requestedModel = pick.model ?? target

  if (pending && (pending.target.model !== requestedModel || (pick.provider && pending.target.provider !== pick.provider))) {
    return
  }

  const connectionId = event.connectionId ?? activeGatewayConnectionId()
  const profile = event.profile ?? deps.activeGatewayProfile
  const ownSource = ctx.fromActiveSource()
  const scope = queuedPickScope(ownSource, event)
  const before = { model: $currentModel.get(), provider: $currentProvider.get() }
  const invalidate = () => releaseAndInvalidateCatalog(ctx, requestedModel, pick.provider)
  const isStale = () => pending
    ? getPendingModelPick(key) !== pending
    : $currentModel.get() !== before.model || $currentProvider.get() !== before.provider

  void surfaceModelSwitchConfirm({
    confirmMessage: typeof update.confirm_message === 'string' ? update.confirm_message : undefined,
    failureMessage: translateNow('desktop.modelSwitchFailed'),
    isStale,
    model: target,
    // The resend includes the owner's token and the whole selection, including reasoning.
    requestConfirmed: () =>
      requestGatewayForAgent<{
        confirm_required?: boolean
        deferred?: boolean
        model?: string
        provider?: string
        status?: string
      }>(connectionId, profile, 'session.model', { confirm: update.confirm, payload: pick, session_id: sessionId }),
    finish: result => {
      if (result?.status === 'refused') {
        pending?.finish(null)
      } else if (result?.model && result.provider && !result.deferred) {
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
    releaseQueuedLaunchPick(sessionId!, requestedModel, scope)

    if (typeof update.committed_model === 'string' && ownSource && repaint) {
      repaintCommitted(ctx, requestedModel, update.committed_model,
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
    dropClassicModelPick(ctx, modelPickKey(sessionId, event.connectionId, event.profile, ctx.fromActiveSource()), payload)

    return false // The status handler still shows the gateway's warning.
  }

  // Receipt broadcasts are not in the generated event map; the dispatch fence passes them through.
  const update = payload as Record<string, unknown> | undefined

  if ((event.type as string) !== 'session.updated' || !update ||
      (typeof update.session_id === 'string' && update.session_id !== sessionId)) {
    return false
  }

  const key = modelPickKey(sessionId, event.connectionId, event.profile, ctx.fromActiveSource())

  if (update.operation === 'delete') {
    clearPendingModelPick(key)

    return false
  }

  if (update.operation !== 'model') {
    return handleEffortRefusal(ctx)
  }

  if (update.status === 'refused') {
    refuseDeferredModelPick(ctx, key, update)

    return true
  }

  if (update.status === 'confirmation_required' && typeof update.confirm === 'string') {
    confirmDeferredModelPick(ctx, key, update)

    return true
  }

  return false
}

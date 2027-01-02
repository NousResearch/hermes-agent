import { translateNow } from '@/i18n'
import { surfaceModelSwitchConfirm } from '@/lib/guarded-model-switch'
import { modelOptionsQueryKey, releaseCatalogPick } from '@/lib/model-options'
import { notifyModelSwitchError } from '@/lib/model-switch-error'
import { releaseQueuedLaunchPick } from '@/store/composer-queued-pick'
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

function handleEffortRefusal(ctx: GatewayEventContext): boolean {
  const update = ctx.payload as Record<string, unknown> | undefined

  if (
    (ctx.event.type as string) !== 'session.updated' ||
    update?.operation !== 'reasoning' ||
    update.status !== 'refused'
  ) {
    return false
  }

  if (ctx.sessionId && ctx.fromActiveSource()) {
    notifyError(
      new Error(String(update.detail ?? update.reason ?? 'refused')),
      translateNow('settings.model.reasoning')
    )
  }

  return true
}

export function handleDeferredPickEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, fromActiveSource } = ctx
  const update = payload as Record<string, unknown> | undefined

  // Receipt broadcasts are not in the generated event map; the dispatch fence passes them through.
  if ((event.type as string) !== 'session.updated' || update?.operation !== 'model' || !sessionId) {
    return handleEffortRefusal(ctx)
  }

  // Another profile's session can share this id (imports): its outcome is not this composer's.
  const ownSource = fromActiveSource()
  const profile = event.profile ?? deps.activeGatewayProfile
  const invalidate = () => {
    const filters = { queryKey: modelOptionsQueryKey(profile, sessionId, event.connectionId), exact: true }
    releaseCatalogPick(deps.queryClient.getQueryCache?.().find(filters), update.target_model)
    void deps.queryClient.invalidateQueries(filters)
  }

  const scope = queuedPickScope(ownSource, event)

  if (update.status === 'refused') {
    const model = typeof update.model === 'string' ? update.model : ''

    releaseQueuedLaunchPick(sessionId, update.target_model, scope)

    if (model && ownSource) {
      repaintCommitted(ctx, update.target_model, model, typeof update.provider === 'string' ? update.provider : '')
    }

    invalidate()
    const error = Object.assign(new Error(String(update.reason ?? 'refused')), { data: update })
    notifyModelSwitchError(error, translateNow('desktop.modelSwitchFailed'), {
      connectionId: event.connectionId,
      profile
    })

    return true
  }

  if (update.status === 'confirmation_required' && typeof update.confirm === 'string') {
    const pick = (update.payload ?? {}) as { model?: string; provider?: string; reasoning?: string }
    const connectionId = event.connectionId ?? activeGatewayConnectionId()
    const before = { model: $currentModel.get(), provider: $currentProvider.get() }
    const target = String(update.target_model ?? pick.model ?? '')
    const committed = typeof update.committed_model === 'string' ? update.committed_model : ''

    void surfaceModelSwitchConfirm({
      confirmMessage: typeof update.confirm_message === 'string' ? update.confirm_message : undefined,
      owner: { connectionId, profile },
      failureMessage: translateNow('desktop.modelSwitchFailed'),
      // A newer pick replaced this one while the dialog was open: confirming it would undo that pick.
      isStale: () => $currentModel.get() !== before.model || $currentProvider.get() !== before.provider,
      model: target,
      // The whole selection the owner asked about (its reasoning level included) with the owner's
      // token: the same canonical model mutation the TUI resends.
      requestConfirmed: () =>
        requestGatewayForAgent(connectionId, profile, 'session.model', {
          confirm: update.confirm,
          payload: pick,
          session_id: sessionId
        }),
      finish: invalidate
    }).then(applied => {
      if (!applied) {
        releaseQueuedLaunchPick(sessionId, target, scope)
      }

      // Declined, or the confirmed resend failed: the committed model is still the session's.
      if (!applied && committed && ownSource) {
        repaintCommitted(
          ctx,
          target,
          committed,
          typeof update.committed_provider === 'string' ? update.committed_provider : ''
        )
        invalidate()
      }
    })

    return true
  }

  return false
}

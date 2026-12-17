import { afterEach, describe, expect, it, vi } from 'vitest'

import { trackPendingModelPick } from '@/store/composer-queued-pick'
import { $currentModel, $currentProvider, setCurrentModelTransient, setCurrentProviderTransient } from '@/store/session'

import { modelPickKey } from '../../model-pick-ledger'

import { handleDeferredPickEvent } from './deferred-pick'
import type { GatewayEventContext } from './types'

const startManualProviderOAuth = vi.hoisted(() => vi.fn())
vi.mock('@/store/onboarding', () => ({ startManualProviderOAuth }))

const notify = vi.hoisted(() => vi.fn())
const notifyError = vi.hoisted(() => vi.fn())
const surfaceModelSwitchConfirm = vi.hoisted(() => vi.fn(async () => true))
const requestGatewayForAgent = vi.hoisted(() => vi.fn(async () => ({})))

vi.mock('@/store/notifications', async importOriginal => ({ ...(await importOriginal<object>()), notify, notifyError }))
vi.mock('@/lib/guarded-model-switch', () => ({ surfaceModelSwitchConfirm }))
vi.mock('@/store/gateway', async importOriginal => ({ ...(await importOriginal<object>()), requestGatewayForAgent }))

function context(payload: Record<string, unknown>, overrides: Record<string, unknown> = {}) {
  const states: Record<string, Record<string, unknown>> = { s: { model: 'picked', provider: 'custom' } }

  const ctx = {
    deps: {
      activeGatewayProfile: 'default',
      activeSessionIdRef: { current: 's' },
      queryClient: { invalidateQueries: vi.fn(async () => undefined) },
      updateSessionState: (sid: string, updater: (state: never) => never) => (states[sid] = updater(states[sid] as never))
    },
    event: { payload, session_id: 's', type: 'session.updated' },
    explicitSid: 's',
    fromActiveSource: () => true,
    isActiveEvent: true,
    occurredAt: 0,
    payload,
    scheduleConfigRefresh: vi.fn(),
    sessionId: 's',
    ...overrides
  } as unknown as GatewayEventContext

  return { ctx, states }
}

describe('handleDeferredPickEvent', () => {
  afterEach(() => { vi.clearAllMocks() })

  it('reports a reasoning refusal without disturbing a queued model pick until deletion', async () => {
    const target = { model: 'picked', provider: 'custom' }
    const pick = trackPendingModelPick(modelPickKey('s', undefined, undefined, true), 's', target, 1, new AbortController().signal)
    pick.acknowledgeDeferred(1)
    const { ctx, states } = context({
      operation: 'reasoning', status: 'refused', session_id: 's', reason: 'invalid_argument', detail: 'Persistent unavailable'
    })

    expect(handleDeferredPickEvent(ctx)).toBe(true)
    expect(notifyError).toHaveBeenCalledWith(expect.objectContaining({ message: 'Persistent unavailable' }), 'Reasoning')
    expect(ctx.deps.queryClient.invalidateQueries).not.toHaveBeenCalled()
    expect(states.s).toEqual(target)
    expect(pick.settled).toBe(false)
    expect(handleDeferredPickEvent(context({ operation: 'delete', session_id: 's' }).ctx)).toBe(false)
    await expect(pick.committed).resolves.toBeNull()
  })

  it('consumes unscoped and inactive reasoning refusals silently', () => {
    const refusal = { operation: 'reasoning', status: 'refused' }

    expect(handleDeferredPickEvent(context(refusal, { sessionId: null }).ctx)).toBe(true)
    expect(handleDeferredPickEvent(context(refusal, { fromActiveSource: () => false }).ctx)).toBe(true)
    expect(handleDeferredPickEvent(context({ ...refusal, operation: 'model' }, { sessionId: null }).ctx)).toBe(false)
    expect(notifyError).not.toHaveBeenCalled()
  })

  it.each(['model', 'reasoning'])('ignores a %s refusal naming a different session', operation => {
    const { ctx } = context({ operation, status: 'refused', session_id: 'other' })

    expect(handleDeferredPickEvent(ctx)).toBe(false)
    expect(notifyError).not.toHaveBeenCalled()
    expect(ctx.deps.queryClient.invalidateQueries).not.toHaveBeenCalled()
  })

  it('settles a queued OAuth refusal by requested route and reconnects the resolved provider', async () => {
    const target = { model: 'picked', provider: 'nous-portal' }
    const key = modelPickKey('s', 'remote', 'beta', true)
    const pick = trackPendingModelPick(key, 's', target, 1, new AbortController().signal)
    pick.acknowledgeDeferred(1)
    setCurrentModelTransient(target.model)
    setCurrentProviderTransient(target.provider)
    const { ctx, states } = context({
      operation: 'model', status: 'refused', reason: 'provider_reauth_required', field: 'nous',
      target_model: target.model, target_provider: target.provider, model: 'previous', provider: 'openrouter'
    }, { event: { connectionId: 'remote', profile: 'beta', type: 'session.updated' } })
    states.s = target

    expect(handleDeferredPickEvent(ctx)).toBe(true)
    await expect(pick.committed).resolves.toBeNull()
    expect(states.s).toMatchObject({ model: 'previous', provider: 'openrouter' })
    expect([$currentModel.get(), $currentProvider.get()]).toEqual(['previous', 'openrouter'])
    expect(ctx.deps.queryClient.invalidateQueries).toHaveBeenCalledOnce()
    expect(notifyError).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledOnce()
    notify.mock.lastCall?.[0].action.onClick()
    expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', { connectionId: 'remote', profile: 'beta' })
  })

  it.each(['sending', 'queued', 'restored'])('ignores a late refusal for the same model on a different provider (%s)', phase => {
    const target = { model: 'picked', provider: 'provider-b' }
    const key = modelPickKey('s', undefined, undefined, true)
    const lifetime = new AbortController()
    const first = trackPendingModelPick(key, 's', { ...target, provider: 'provider-a' }, 1, lifetime.signal)
    first.acknowledgeDeferred(1)
    const next = trackPendingModelPick(key, 's', target, 1, lifetime.signal)
    if (phase !== 'sending') {
      next.acknowledgeDeferred(1)
    }
    if (phase === 'restored') {
      lifetime.abort()
    }
    setCurrentModelTransient(target.model)
    setCurrentProviderTransient(target.provider)
    const { ctx, states } = context({
      operation: 'model', status: 'refused', target_model: target.model, target_provider: 'provider-a',
      model: 'previous', provider: 'openrouter', reason: 'provider_reauth_required', field: 'provider-a'
    })
    states.s = target
    try {
      handleDeferredPickEvent(ctx)
      expect(states.s).toEqual(target)
      expect([$currentModel.get(), $currentProvider.get()]).toEqual([target.model, target.provider])
      expect(first.settled).toBe(true)
      if (phase !== 'restored') {
        expect(next.settled).toBe(false)
      }
    } finally {
      lifetime.abort()
    }
  })

  it.each(['Revoked', undefined])('reconnects the refused provider on a deferred pick with detail %s', detail => {
    const { ctx } = context({ operation: 'model', status: 'refused', reason: 'provider_reauth_required',
      detail, field: 'nous', provider: 'openrouter' },
    { event: { connectionId: 'remote', profile: 'beta', type: 'session.updated' } })
    handleDeferredPickEvent(ctx)
    const toast = notify.mock.lastCall?.[0]
    expect(toast).toMatchObject({ message: detail ?? 'Your session expired. Reconnect to resume.', title: 'Nous Portal sign-in expired' })
    toast.action.onClick()
    expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', { connectionId: 'remote', profile: 'beta' })
  })

  it('shows the model resolution detail instead of its wire code', () => {
    handleDeferredPickEvent(context({ operation: 'model', status: 'refused', reason: 'model_resolution_failed',
      detail: 'Unknown deployment' }).ctx)
    expect(notify).toHaveBeenCalledWith({ kind: 'error', message: 'Unknown deployment', title: 'Model switch failed' })
  })

  it('shows a refused next-turn pick by name and repaints the committed model', () => {
    setCurrentModelTransient('picked')
    setCurrentProviderTransient('custom')

    const { ctx, states } = context({ model: 'frozen', operation: 'model', provider: 'openrouter',
      reason: 'model_resolution_failed', session_id: 's', status: 'refused', target_model: 'picked' })

    expect(handleDeferredPickEvent(ctx)).toBe(true)
    expect(notifyError).toHaveBeenCalledWith(expect.objectContaining({ message: 'model_resolution_failed' }), 'Model switch failed')
    expect(states.s).toMatchObject({ model: 'frozen', provider: 'openrouter' })
    expect([$currentModel.get(), $currentProvider.get()]).toEqual(['frozen', 'openrouter'])
  })

  it('asks for a guarded next-turn pick instead of dropping it', () => {
    const { ctx } = context({ confirm: 'token', confirm_message: 'Costly', operation: 'model',
      payload: { model: 'guarded', provider: 'custom' }, session_id: 's', status: 'confirmation_required', target_model: 'guarded' })

    expect(handleDeferredPickEvent(ctx)).toBe(true)
    expect(surfaceModelSwitchConfirm).toHaveBeenCalledWith(expect.objectContaining({ confirmMessage: 'Costly', model: 'guarded' }))
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('leaves other session updates to their handlers', () => {
    expect(handleDeferredPickEvent(context({ operation: 'rename', session_id: 's', title: 'x' }).ctx)).toBe(false)
    expect(handleDeferredPickEvent(context({ model: 'm', operation: 'model', revision: 3, session_id: 's' }).ctx)).toBe(false)
  })

  it('declining a guarded next-turn pick paints the committed model again', async () => {
    setCurrentModelTransient('guarded')
    setCurrentProviderTransient('custom')
    surfaceModelSwitchConfirm.mockResolvedValueOnce(false)

    const { ctx, states } = context({ committed_model: 'frozen', committed_provider: 'openrouter', confirm: 'token',
      operation: 'model', payload: { model: 'guarded', provider: 'custom' }, session_id: 's',
      status: 'confirmation_required', target_model: 'guarded' })

    states.s = { model: 'guarded', provider: 'custom' }
    expect(handleDeferredPickEvent(ctx)).toBe(true)
    await vi.waitFor(() => expect($currentModel.get()).toBe('frozen'))
    expect($currentProvider.get()).toBe('openrouter')
    expect(states.s).toMatchObject({ model: 'frozen', provider: 'openrouter' })
  })

  it('a decline never rewinds a newer pick or another session', async () => {
    setCurrentModelTransient('guarded')
    let answer: (value: boolean) => void = () => undefined
    surfaceModelSwitchConfirm.mockReturnValueOnce(new Promise<boolean>(resolve => (answer = resolve)))

    const { ctx } = context({ committed_model: 'frozen', confirm: 'token', operation: 'model',
      payload: { model: 'guarded' }, session_id: 's', status: 'confirmation_required', target_model: 'guarded' })

    handleDeferredPickEvent(ctx)
    setCurrentModelTransient('newer')
    answer(false)
    await new Promise(resolve => setTimeout(resolve, 0))
    expect($currentModel.get()).toBe('newer')
  })

  it("another profile's same-ID refusal leaves the active composer and its cache alone", () => {
    setCurrentModelTransient('picked')
    setCurrentProviderTransient('custom')

    const { ctx, states } = context({ model: 'other-profile-model', operation: 'model', provider: 'openrouter',
      reason: 'model_resolution_failed', session_id: 's', status: 'refused', target_model: 'picked' },
    { event: { payload: {}, profile: 'other', session_id: 's', type: 'session.updated' }, fromActiveSource: () => false })

    expect(handleDeferredPickEvent(ctx)).toBe(true)
    expect([$currentModel.get(), $currentProvider.get()]).toEqual(['picked', 'custom'])
    expect(states.s).toMatchObject({ model: 'picked', provider: 'custom' })
    expect((ctx.deps.queryClient.invalidateQueries as any).mock.calls[0][0].queryKey).toContain('other')
  })

  it('confirming a combined model + reasoning pick resends the whole selection with the owner token', async () => {
    surfaceModelSwitchConfirm.mockImplementationOnce((async (options: { requestConfirmed: () => Promise<unknown> }) => {
      await options.requestConfirmed()

      return true
    }) as never)

    const { ctx } = context({ confirm: 'token', operation: 'model', payload: { model: 'guarded', provider: 'custom', reasoning: 'high' },
      session_id: 's', status: 'confirmation_required', target_model: 'guarded' })

    handleDeferredPickEvent(ctx)
    await vi.waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalled())
    expect(requestGatewayForAgent).toHaveBeenCalledWith(null, 'default', 'session.model', {
      confirm: 'token', payload: { model: 'guarded', provider: 'custom', reasoning: 'high' }, session_id: 's' })
  })
})

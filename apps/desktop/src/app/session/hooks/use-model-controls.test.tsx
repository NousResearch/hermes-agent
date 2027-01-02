import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, render, renderHook, waitFor } from '@testing-library/react'
import { afterEach, assert, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import type { ClientSessionState } from '@/app/types'
import { getGlobalModelInfo } from '@/hermes'
import { modelOptionsQueryKey } from '@/lib/model-options'
import * as QueuedPicks from '@/store/composer-queued-pick'
import { getComposerReasoningEffort, setComposerReasoningEffort } from '@/store/composer-reasoning-effort'
import { composerSpeed } from '@/store/composer-speed'
import * as Gateway from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $currentModel,
  $currentProvider,
  $currentReasoningEffortWire,
  getComposerModelSelection,
  getComposerSelectionGeneration,
  getCurrentModelSource,
  getNewChatModelSelection,
  rotateFreshDraftKey,
  saveComposerModelSelection,
  setComposerSelectionOwner,
  setConnection,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider,
  setCurrentReasoningEffortWire
} from '@/store/session'
import * as SessionStates from '@/store/session-states'

import { deferred } from '../../../test/deferred'

import { modelPickKey } from './model-pick-ledger'
import { handleDeferredPickEvent } from './use-message-stream/gateway-event/deferred-pick'
import { handleSessionInfoEvent, handleSessionUpdatedEvent } from './use-message-stream/gateway-event/session-info'
import type { GatewayEventContext } from './use-message-stream/gateway-event/types'
import { useModelControls } from './use-model-controls'

const startManualProviderOAuth = vi.hoisted(() => vi.fn())
vi.mock('@/store/onboarding', () => ({
  requestDesktopOnboardingForCredentialWarning: vi.fn(),
  startManualProviderOAuth
}))

const setGlobalModel = vi.fn()
const tile = vi.hoisted(() => ({ delegate: null as unknown }))
const confirmMock = vi.fn()
const notify = vi.fn()
const notifyError = vi.fn()
const dismissNotification = vi.fn()

vi.mock('@/hermes', () => ({
  getGlobalModelInfo: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setGlobalModel: (...args: Parameters<typeof setGlobalModel>) => setGlobalModel(...args)
}))

vi.mock('@/store/session-states', async importOriginal => {
  const actual = await importOriginal<typeof SessionStates>()

  return {
    ...actual,
    sessionTileDelegate: () => tile.delegate
  }
})

vi.mock('@/i18n', async importOriginal => ({
  // Keep the real module so the applier's `translateNow` copy is the shipped
  // string — the assertions below pin the labels a user actually sees.
  ...(await importOriginal<Record<string, unknown>>()),
  useI18n: () => ({
    t: {
      desktop: {
        modelSwitchFailed: 'Model switch failed'
      },
      shell: { modelMenu: { pickDeferred: (model: string) => `${model} applies from your next message` } }
    }
  })
}))

vi.mock('@/store/confirm', () => ({
  confirm: (...args: Parameters<typeof confirmMock>) => confirmMock(...args)
}))

vi.mock('@/store/notifications', () => ({
  dismissNotification: (...args: Parameters<typeof dismissNotification>) => dismissNotification(...args),
  notify: (...args: Parameters<typeof notify>) => notify(...args),
  notifyError: (...args: Parameters<typeof notifyError>) => notifyError(...args)
}))

type Controls = ReturnType<typeof useModelControls>

function Harness({
  onReady,
  requestGateway
}: {
  onReady: (controls: Controls) => void
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
}) {
  const controls = useModelControls({
    queryClient: new QueryClient(),
    requestGateway
  })

  onReady(controls)

  return null
}

// Mirrors useSessionStateCache.updateSessionState: an updater that hands back the same state is a
// no-op, so the slice is not published again. Returns the ids of the slices it did publish.
function sliceBackedTileDelegate() {
  const published: string[] = []

  tile.delegate = {
    updateSession: (id: string, update: (state: ClientSessionState) => ClientSessionState) => {
      const states = SessionStates.$sessionStates.get()
      const next = update(states[id])

      if (next !== states[id]) {
        published.push(id)
        SessionStates.$sessionStates.set({ ...states, [id]: next })
      }

      return next
    }
  }

  return published
}

function emitModelEvent(
  queryClient: QueryClient,
  sessionId: string,
  activeSessionId: string,
  type: string,
  payload: Record<string, unknown>
) {
  const context = {
    deps: {
      activeGatewayProfile: 'default',
      activeSessionIdRef: { current: activeSessionId },
      queryClient,
      sessionStateByRuntimeIdRef: { current: new Map() },
      pendingSubmissionsRef: { current: new Map() },
      updateSessionState: vi.fn()
    },
    event: { payload, session_id: sessionId, type },
    explicitSid: sessionId,
    fromActiveSource: () => true,
    isActiveEvent: sessionId === activeSessionId,
    payload,
    scheduleConfigRefresh: vi.fn(),
    sessionId
  } as unknown as GatewayEventContext

  return handleSessionInfoEvent(context) || handleDeferredPickEvent(context) || handleSessionUpdatedEvent(context)
}

describe('useModelControls', () => {
  beforeEach(() => {
    confirmMock.mockReset()
    notifyError.mockReset()
    $activeGatewayProfile.set('default')
    $activeSessionId.set(null)
    setCurrentModel('')
    setCurrentModelSource('')
    setCurrentProvider('')
    SessionStates.$sessionStates.set({})
  })

  afterEach(() => {
    cleanup()
    QueuedPicks.clearPendingModelPicks()
    vi.restoreAllMocks()
    $activeGatewayProfile.set('default')
    $activeSessionId.set(null)
    setCurrentModel('')
    setCurrentModelSource('')
    setCurrentProvider('')
    SessionStates.$sessionStates.set({})
  })

  it('writes optimistic selections only to the owning connection cache', async () => {
    const queryClient = new QueryClient()

    const { result } = renderHook(() =>
      useModelControls({
        cacheOwnerConnectionId: 'source-a',
        cacheProfile: 'beta',
        queryClient,
        requestGateway: vi.fn()
      })
    )

    const key = modelOptionsQueryKey('beta', null, 'source-a')
    const row = { models: ['a/model'], name: 'A', slug: 'a' }

    queryClient.setQueryData(key, { providers: [{ ...row, usage: { windows: [] }, plan_usage: {} }] })
    await act(() => result.current.selectModel({ model: 'a/model', provider: 'a' }))

    expect(queryClient.getQueryData<{ providers: unknown[] }>(key)?.providers).toEqual([row])
    expect(queryClient.getQueryData(modelOptionsQueryKey('beta', null, 'source-a'))).toMatchObject({
      model: 'a/model',
      provider: 'a'
    })
    expect(queryClient.getQueryData(modelOptionsQueryKey('beta'))).toBeUndefined()
    expect(queryClient.getQueryData(modelOptionsQueryKey('beta', null, 'source-b'))).toBeUndefined()
  })

  it('keeps a live session authoritative when Settings saves a new profile default', async () => {
    const queryClient = new QueryClient()
    $activeSessionId.set('runtime-1')
    setCurrentModel('tencent/hy3:free')
    setCurrentProvider('nous')
    setCurrentModelSource('manual')
    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      model: 'tencent/hy3:free',
      provider: 'nous',
      providers: []
    })
    queryClient.setQueryData(modelOptionsQueryKey('default', 'runtime-1'), {
      model: 'tencent/hy3:free',
      provider: 'nous',
      providers: []
    })
    vi.mocked(getGlobalModelInfo).mockResolvedValue({
      model: 'poolside/laguna-xs-2.1:free',
      provider: 'nous'
    })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    result.current.applySavedMainModel('nous', 'poolside/laguna-xs-2.1:free')
    await result.current.refreshCurrentModel()

    // Settings changes the profile default, not the active session. The footer
    // and its session-scoped picker cache must keep showing the live runtime.
    expect($currentModel.get()).toBe('tencent/hy3:free')
    expect($currentProvider.get()).toBe('nous')
    expect(queryClient.getQueryData(modelOptionsQueryKey('default', 'runtime-1'))).toMatchObject({
      model: 'tencent/hy3:free',
      provider: 'nous'
    })

    // The global cache reflects the save, and the next fresh draft may reseed
    // from that default instead of preserving the old session's model.
    expect(getCurrentModelSource()).toBe('default')
    expect(queryClient.getQueryData(modelOptionsQueryKey('default'))).toMatchObject({
      model: 'poolside/laguna-xs-2.1:free',
      provider: 'nous'
    })

    $activeSessionId.set(null)
    await result.current.refreshCurrentModel()

    expect($currentModel.get()).toBe('poolside/laguna-xs-2.1:free')
    expect($currentProvider.get()).toBe('nous')
  })

  it('paints a saved profile default immediately when no session is active', () => {
    const queryClient = new QueryClient()
    setCurrentModel('tencent/hy3:free')
    setCurrentProvider('nous')
    setCurrentModelSource('manual')

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    result.current.applySavedMainModel('nous', 'poolside/laguna-xs-2.1:free')

    expect($currentModel.get()).toBe('poolside/laguna-xs-2.1:free')
    expect($currentProvider.get()).toBe('nous')
    expect(getCurrentModelSource()).toBe('default')
    expect(queryClient.getQueryData(modelOptionsQueryKey('default'))).toEqual({
      model: 'poolside/laguna-xs-2.1:free',
      provider: 'nous',
      providers: [
        {
          models: ['poolside/laguna-xs-2.1:free'],
          name: 'nous',
          slug: 'nous'
        }
      ]
    })
  })

  it('preserves a populated model catalog when painting a saved profile default', () => {
    const queryClient = new QueryClient()
    const providers = [{ models: ['tencent/hy3:free'], name: 'Nous', slug: 'nous' }]

    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      model: 'tencent/hy3:free',
      provider: 'nous',
      providers
    })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    result.current.applySavedMainModel('nous', 'poolside/laguna-xs-2.1:free')

    expect(queryClient.getQueryData(modelOptionsQueryKey('default'))).toEqual({
      model: 'poolside/laguna-xs-2.1:free',
      provider: 'nous',
      providers
    })
  })

  it('sends an active primary-session picker change without a scope flag so the gateway decides persistence', async () => {
    $activeSessionId.set('session-1')
    const requestGateway = vi.fn(async () => ({ key: 'model', value: 'claude-sonnet-4.6' }) as never)
    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(
      controls.selectModel({
        model: 'claude-sonnet-4.6',
        provider: 'anthropic'
      })
    ).resolves.toBe(true)

    // No hardcoded --global (#90235): resolve_persist_behavior on the gateway
    // owns the policy — session-only unless model.persist_switch_by_default
    // is set or no default has ever been configured (#86414's first pick).
    expect(requestGateway).toHaveBeenCalledWith('config.set', {
      session_id: 'session-1',
      key: 'model',
      value: 'claude-sonnet-4.6 --provider anthropic'
    })
    expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  })

  it('keeps a mid-turn pick painted and skips the refetch that would repaint the old model', async () => {
    // The gateway queues a switch made during a turn and applies it at the next
    // turn start. Invalidating now would answer with the still-running model
    // and overwrite the user's choice in the pill.
    $activeSessionId.set('session-1')
    const requestGateway = vi.fn(async () => ({ deferred: true, key: 'model', value: 'grok-4.5' }) as never)
    const invalidate = vi.spyOn(QueryClient.prototype, 'invalidateQueries')
    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(controls.selectModel({ model: 'grok-4.5', provider: 'xai' })).resolves.toMatchObject({
      accepted: true,
      committed: expect.any(Promise)
    })

    expect($currentModel.get()).toBe('grok-4.5')
    expect($currentProvider.get()).toBe('xai')
    expect(invalidate).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ message: 'grok-4.5 applies from your next message' }))
  })

  it('offers sign-in for the agent of the main chat, not the one the window is on', async () => {
    $activeSessionId.set('session-1')
    const known = vi
      .spyOn(SessionStates, 'knownOwnerForSession')
      .mockReturnValue({ connectionId: 'studio', profile: 'research' })
    const reason = 'provider_reauth_required'
    const error = Object.assign(new Error(reason), { data: { field: 'nous', reason } })

    const { result } = renderHook(() =>
      useModelControls({
        cacheOwnerConnectionId: 'local',
        cacheProfile: 'default',
        queryClient: new QueryClient(),
        requestGateway: vi.fn().mockRejectedValue(error)
      })
    )

    await expect(result.current.selectModel({ model: 'hermes', provider: 'nous' })).resolves.toBe(false)
    notify.mock.lastCall?.[0].action.onClick()
    expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', { connectionId: 'studio', profile: 'research' })
    known.mockRestore()
  })

  it.each([
    'commit', 'confirm', 'classic', 'classic alias', 'refuse', 'drop', 'decline',
    'supersede', 'overtake', 'older commit', 'secondary session', 'delete', 'reset', 'unmount',
    'rejected newer pick', 'late drop', 'legacy vendor prefix', 'legacy stripped vendor prefix'
  ] as const)(
    'settles a deferred live model pick on %s',
    async outcome => {
      const sessionId = 'deferred-session'
      const previous = { model: 'previous', provider: 'openrouter' }
      const routes = {
        'classic alias': ['gpt-5.5', 'openai/gpt-5.5', 'openrouter'],
        'legacy vendor prefix': ['gpt-5.5', 'openai/gpt-5.5', 'openrouter'],
        'legacy stripped vendor prefix': ['OpenAI/GPT-5.4', 'gpt-5.4', 'openrouter']
      }
      const [requested, wireModel, provider] = routes[outcome as keyof typeof routes] ??
        ['claude-opus-5-5', 'anthropic/claude-opus-5.5', 'nous']
      const selection = { model: requested, provider }
      const canonical = { model: wireModel, provider }
      const queryClient = new QueryClient()
      const ack = Promise.withResolvers<unknown>()
      const receipt = { deferred: true, ...selection, revision: 1 }
      const requestGateway = vi.fn(async () => (outcome === 'older commit' ? await ack.promise : receipt) as never)
      const confirmed = vi.spyOn(Gateway, 'requestGatewayForAgent').mockResolvedValue({ ...canonical, status: 'applied' })
      const activeSessionId = outcome === 'secondary session' ? 'primary-session' : sessionId
      $activeSessionId.set(activeSessionId)
      saveComposerModelSelection(previous.model, previous.provider)
      const { result, unmount } = renderHook(() => useModelControls({ queryClient, requestGateway }))
      const answering = result.current.selectModel({ ...selection, sessionId })

      const emit = (type: string, payload: Record<string, unknown>) =>
        emitModelEvent(queryClient, sessionId, activeSessionId, type, payload)

      if (outcome === 'older commit') {
        emit('session.updated', { model: 'older', provider: 'nous', operation: 'model', revision: 2 })
        ack.resolve({ ...receipt, revision: 2 })
      }

      const answer = await answering
      expect(answer).toMatchObject({ accepted: true, committed: expect.any(Promise) })
      const committed = typeof answer === 'object' ? answer.committed! : Promise.resolve(null)
      expect(getComposerModelSelection()).toMatchObject(previous)

      const stillPending = vi.fn()
      void committed.then(stillPending)
      emit('session.info', { ...selection, model_switch_pending: true })
      await Promise.resolve()
      expect(stillPending).not.toHaveBeenCalled()
      expect(getComposerModelSelection()).toMatchObject(previous)

      const commit = () => emit('session.updated', {
        ...canonical, operation: 'model', revision: 3,
        target_model: selection.model, target_provider: selection.provider
      })
      const chooseConfirmation = (accepted: boolean) => {
        confirmMock.mockResolvedValueOnce(accepted)
        emit('session.updated', {
          confirm: 'owner-token', operation: 'model', payload: selection, status: 'confirmation_required',
          target_model: canonical.model, target_provider: canonical.provider
        })
      }
      const settle = {
        commit,
        confirm: () => chooseConfirmation(true),
        classic: () => emit('session.info', { ...canonical, model_switch_pending: false }),
        'classic alias': () => emit('session.info', {
          ...canonical, model_switch_pending: false, target_model: selection.model, target_provider: selection.provider
        }),
        'legacy vendor prefix': () => emit('session.info', canonical),
        'legacy stripped vendor prefix': () => emit('session.info', canonical),
        refuse: () => emit('session.updated', {
          ...previous, operation: 'model', status: 'refused', target_model: selection.model
        }),
        drop: () => emit('notification.show', { key: 'model_switch.dropped' }),
        'late drop': () => {
          emit('notification.show', { key: 'model_switch.dropped', target_model: 'older', target_provider: provider })
          commit()
        },
        decline: () => chooseConfirmation(false),
        supersede: () => {
          requestGateway.mockResolvedValueOnce({ model: 'newer', provider: 'nous' } as never)

          return result.current.selectModel({ model: 'newer', provider: 'nous' })
        },
        'rejected newer pick': async () => {
          emit('session.info', { ...selection, running: false, model_switch_pending: true })
          requestGateway.mockRejectedValueOnce(new Error('400: unknown model'))
          await expect(result.current.selectModel({ model: 'refused', provider })).resolves.toBe(false)
          emit('session.info', { ...canonical, model_switch_pending: false })
        },
        overtake: () => emit('session.updated', { model: 'external', provider: 'nous', operation: 'model', revision: 3 }),
        'older commit': commit,
        'secondary session': commit,
        delete: () => SessionStates.dropSessionState(sessionId),
        reset: SessionStates.clearAllSessionStates,
        unmount: async () => {
          unmount()
          await Promise.resolve()
          expect(stillPending).not.toHaveBeenCalled()
          expect(getComposerModelSelection()).toMatchObject(previous)
          commit()
        }
      }

      await settle[outcome]()
      const applied = [
        'commit', 'confirm', 'classic', 'classic alias', 'older commit', 'secondary session', 'unmount',
        'rejected newer pick', 'late drop', 'legacy vendor prefix', 'legacy stripped vendor prefix'
      ].includes(outcome)
      await vi.waitFor(() => expect(stillPending).toHaveBeenCalledWith(applied ? canonical : null), { timeout: 500 })
      expect(getComposerModelSelection()).toMatchObject(
        outcome === 'supersede' ? { model: 'newer', provider: 'nous' } :
          applied && outcome !== 'secondary session' ? canonical : previous
      )

      if (outcome === 'confirm') {
        expect(confirmed).toHaveBeenCalledWith(null, 'default', 'session.model', {
          confirm: 'owner-token', payload: selection, session_id: sessionId
        })
      }
    }
  )

  it.each(['fails first', 'fails later', 'is declined'])(
    'adopts the earlier deferred pick when an overlapping replacement %s',
    async outcome => {
      const sessionId = 'overlapping-picks'
      const first = { model: 'first', provider: 'nous' }
      const second = { model: 'second', provider: 'nous' }
      const earlier = deferred<unknown>()
      const later = deferred<unknown>()
      const queryClient = new QueryClient()
      const requestGateway = vi.fn().mockReturnValueOnce(earlier.promise).mockReturnValueOnce(later.promise)
      $activeSessionId.set(sessionId)
      saveComposerModelSelection('previous', 'openrouter')
      const { result } = renderHook(() => useModelControls({ queryClient, requestGateway }))
      const a = result.current.selectModel(first)
      const b = result.current.selectModel(second)
      if (outcome === 'fails first') {
        later.reject(new Error('rejected'))
        await expect(b).resolves.toBe(false)
      }
      earlier.resolve({ deferred: true, revision: 1 })
      const answer = await a
      if (outcome === 'is declined') {
        confirmMock.mockResolvedValueOnce(false)
        later.resolve({ confirm_required: true })
        await expect(b).resolves.toBe(false)
        const key = modelPickKey(sessionId, undefined, undefined)
        await expect(QueuedPicks.consumePendingConfirmCommit(key, second)).resolves.toBeNull()
      } else if (outcome === 'fails later') {
        later.reject(new Error('rejected'))
        await expect(b).resolves.toBe(false)
      }
      expect(getComposerModelSelection()?.model).toBe('previous')
      emitModelEvent(queryClient, sessionId, sessionId, 'session.updated', { ...first, operation: 'model', revision: 2 })
      await expect(typeof answer === 'object' && answer.committed).resolves.toEqual(first)
      expect(getComposerModelSelection()).toMatchObject(first)
    }
  )

  it.each([false, true])(
    'adopts the second of two overlapping deferred picks unless the user follows the default (%s)',
    async followDefault => {
      const sessionId = 'overlapping-deferred'
      const first = { model: 'first', provider: 'nous' }
      const second = { model: 'second', provider: 'nous' }
      const earlier = deferred<unknown>()
      const later = deferred<unknown>()
      const queryClient = new QueryClient()
      const requestGateway = vi.fn().mockReturnValueOnce(earlier.promise).mockReturnValueOnce(later.promise)
      $activeSessionId.set(sessionId)
      saveComposerModelSelection('previous', 'openrouter')
      const { result } = renderHook(() => useModelControls({ queryClient, requestGateway }))
      const a = result.current.selectModel(first)
      const b = result.current.selectModel(second)

      earlier.resolve({ deferred: true, revision: 1 })
      const firstAnswer = await a
      if (followDefault) {
        result.current.followDefaultModel()
      }
      const beforeCommit = getComposerModelSelection()
      later.resolve({ deferred: true, revision: 1 })
      const secondAnswer = await b
      await expect(typeof firstAnswer === 'object' && firstAnswer.committed).resolves.toBeNull()
      expect(getComposerModelSelection()).toEqual(beforeCommit)
      emitModelEvent(queryClient, sessionId, sessionId, 'session.updated', { ...second, operation: 'model', revision: 2 })
      await expect(typeof secondAnswer === 'object' && secondAnswer.committed).resolves.toEqual(second)
      expect(getComposerModelSelection()).toEqual(followDefault ? beforeCommit : { ...second, source: 'manual' })
    }
  )

  it('cancels an in-flight pick when unmounted before the deferred receipt', async () => {
    $activeSessionId.set('in-flight')
    const receipt = deferred<{ deferred: boolean }>()
    const requestGateway = vi.fn().mockReturnValue(receipt.promise)
    const { result, unmount } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))
    const answering = result.current.selectModel({ model: 'picked', provider: 'nous' })

    unmount()
    receipt.resolve({ deferred: true })
    const answer = await answering
    assert(typeof answer === 'object')
    await expect(answer.committed).resolves.toBeNull()
  })

  it('rejects a deferred receipt overtaken by a newer commit without advancing composer intent', async () => {
    const sessionId = 'overtaken'
    $activeSessionId.set(sessionId)
    const queryClient = new QueryClient()
    const receipt = deferred<{ deferred: boolean; revision: number }>()
    const requestGateway = vi.fn().mockReturnValue(receipt.promise)
    const { result } = renderHook(() => useModelControls({ queryClient, requestGateway }))
    const answering = result.current.selectModel({ model: 'picked', provider: 'nous' })
    const pick = QueuedPicks.getPendingModelPick(modelPickKey(sessionId, undefined, undefined))!
    const acknowledge = vi.spyOn(pick, 'acknowledgeDeferred')

    emitModelEvent(queryClient, sessionId, sessionId, 'session.updated', {
      model: 'external', provider: 'nous', operation: 'model', revision: 3
    })
    const generation = getComposerSelectionGeneration()
    receipt.resolve({ deferred: true, revision: 2 })
    const answer = await answering
    assert(typeof answer === 'object')
    await expect(answer.committed).resolves.toBeNull()
    expect(acknowledge).toHaveReturnedWith(false)
    expect(getComposerSelectionGeneration()).toBe(generation)
  })

  it.each(['applied', 'declined', 'refused', 'retry failed', 'immediate'] as const)(
    'hands off the guarded model pick when confirmation is %s',
    async outcome => {
      const previous = { model: 'previous', provider: 'openrouter' }
      const selection = { model: 'claude-opus-5-5', provider: 'nous' }
      const canonical = { model: 'anthropic/claude-opus-5.5', provider: 'nous' }
      const sessionId = 'guarded-handoff'
      const answer = Promise.withResolvers<boolean>()
      const queryClient = new QueryClient()
      const requestGateway = vi.fn()
        .mockResolvedValueOnce({ confirm_required: true })
        .mockResolvedValueOnce(outcome === 'immediate' ? canonical : { ...selection, deferred: true })
      if (outcome === 'retry failed') {
        requestGateway.mockReset().mockResolvedValueOnce({ confirm_required: true })
          .mockRejectedValueOnce(new Error('model unavailable'))
      }
      confirmMock.mockReturnValueOnce(answer.promise)
      $activeSessionId.set(sessionId)
      saveComposerModelSelection(previous.model, previous.provider)
      const { result } = renderHook(() => useModelControls({ queryClient, requestGateway }))

      await expect(result.current.selectModel(selection)).resolves.toBe(false)
      const key = modelPickKey(sessionId, undefined, undefined)
      const committed = QueuedPicks.consumePendingConfirmCommit?.(key, selection)
      expect(committed).toBeInstanceOf(Promise)
      expect(QueuedPicks.consumePendingConfirmCommit?.(key, selection)).toBeUndefined()

      answer.resolve(outcome !== 'declined')
      if (outcome === 'applied' || outcome === 'refused') {
        await waitFor(() => expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'info' })))
        expect(getComposerModelSelection()).toMatchObject(previous)
        const payload = outcome === 'applied'
          ? { ...canonical, target_model: selection.model, target_provider: selection.provider, model_switch_pending: false }
          : { ...previous, operation: 'model', status: 'refused', target_model: selection.model }
        emitModelEvent(queryClient, sessionId, sessionId, outcome === 'applied' ? 'session.info' : 'session.updated', payload)
      }

      const applied = outcome === 'applied' || outcome === 'immediate'
      await expect(committed).resolves.toEqual(applied ? canonical : null)
      expect(getComposerModelSelection()).toMatchObject(applied ? canonical : previous)
    }
  )

  it.each(['immediate', 'confirmed'] as const)('offers sign-in on the original owner after an %s OAuth refusal', async phase => {
    notify.mockClear()
    startManualProviderOAuth.mockClear()
    setCurrentModel('previous')
    setCurrentProvider('openrouter')
    const previous = getComposerModelSelection()
    $activeSessionId.set('session-1')
    const detail = 'Session for test@gmail.com expired. Reconnect to resume.'
    const reason = 'provider_reauth_required'
    const error = Object.assign(new Error(reason), { data: { detail, field: 'google-ai-ultra', reason } })
    const requestGateway = vi.fn().mockRejectedValue(error)
    if (phase === 'confirmed') {
      confirmMock.mockResolvedValueOnce(true)
      requestGateway.mockResolvedValueOnce({ confirm_required: true })
    }
    const { result } = renderHook(() => useModelControls({
      cacheOwnerConnectionId: 'machine-b',
      cacheProfile: 'target',
      setupProfile: 'beta',
      queryClient: new QueryClient(),
      requestGateway
    }))
    const selection = { model: 'gemini', provider: 'alias' }
    await expect(result.current.selectModel(selection)).resolves.toBe(false)
    if (phase === 'confirmed') {
      const key = modelPickKey('session-1', 'machine-b', 'target')
      await expect(QueuedPicks.consumePendingConfirmCommit(key, selection)).resolves.toBeNull()
    }
    expect([$currentModel.get(), $currentProvider.get()]).toEqual(['previous', 'openrouter'])
    expect(getComposerModelSelection()).toEqual(previous)
    expect(notifyError).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledOnce()
    const toast = notify.mock.lastCall?.[0]
    expect(toast).toMatchObject({ action: { label: 'Sign in again' }, message: detail, title: 'Google AI Ultra plan sign-in expired' })
    toast.action.onClick()
    expect(startManualProviderOAuth).toHaveBeenCalledWith('google-ai-ultra', { connectionId: 'machine-b', profile: 'beta' })
  })

  it.each(['throw', 'receipt'])('rolls back a deferred confirmation OAuth refusal once (%s)', async mode => {
    const sessionId = 'deferred-confirm'
    const selection = { model: 'guarded', provider: 'nous' }
    const previous = { model: 'previous', provider: 'openrouter' }
    const refusal = { status: 'refused', reason: 'provider_reauth_required', field: 'nous' }
    const retry = vi.spyOn(Gateway, 'requestGatewayForAgent')
    if (mode === 'throw') {
      retry.mockRejectedValueOnce(Object.assign(new Error(refusal.reason), { data: refusal }))
    } else {
      retry.mockResolvedValueOnce(refusal)
    }
    $activeSessionId.set(sessionId)
    saveComposerModelSelection(previous.model, previous.provider)
    confirmMock.mockResolvedValueOnce(true)
    const queryClient = new QueryClient()
    const { result } = renderHook(() => useModelControls({
      queryClient, requestGateway: vi.fn().mockResolvedValue({ deferred: true })
    }))
    const answer = await result.current.selectModel(selection)
    notify.mockClear()
    emitModelEvent(queryClient, sessionId, sessionId, 'session.updated', {
      operation: 'model', status: 'confirmation_required', payload: selection, confirm: 'token',
      committed_model: previous.model, committed_provider: previous.provider
    })
    await expect(typeof answer === 'object' && answer.committed).resolves.toBeNull()
    expect([$currentModel.get(), $currentProvider.get()]).toEqual([previous.model, previous.provider])
    expect(getComposerModelSelection()).toMatchObject(previous)
    expect(notifyError).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledOnce()
    notify.mock.lastCall?.[0].action.onClick()
    expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', { connectionId: null, profile: 'default' })
  })

  it('names the owner refusal of a pick in the failure toast', async () => {
    $activeSessionId.set('session-1')
    setCurrentModel('old')
    setCurrentProvider('xai')
    const refusal = Object.assign(new Error('model_resolution_failed'), { data: { reason: 'model_resolution_failed' } })
    const requestGateway = vi.fn(async () => { throw refusal })
    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(controls.selectModel({ model: 'nope', provider: 'xai' })).resolves.toBe(false)
    expect(notifyError).toHaveBeenCalledWith(refusal, 'Model switch failed')
    expect($currentModel.get()).toBe('old')
  })

  it('asks in a dialog before retrying a guarded model switch, then applies the confirmed one', async () => {
    $activeSessionId.set('session-1')
    setCurrentModel('gpt-5.6-sol')
    setCurrentProvider('openai-codex')

    const requestGateway = vi
      .fn()
      .mockResolvedValueOnce({
        confirm_message: 'This contributor model trains on your data.',
        confirm_required: true,
        key: 'model',
        value: 'muse-spark-1.2-contributor'
      })
      .mockResolvedValueOnce({ key: 'model', scope: 'global', value: 'muse-spark-1.2-contributor' })

    // Hold the answer open: nothing may be applied or resent until the user
    // actually answers the dialog.
    const answer = deferred<boolean>()

    confirmMock.mockReturnValueOnce(answer.promise)

    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(controls.selectModel({ model: 'muse-spark-1.2-contributor', provider: 'opencode-go' })).resolves.toBe(
      false
    )

    expect($currentModel.get()).toBe('gpt-5.6-sol')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(requestGateway).toHaveBeenCalledTimes(1)
    expect(confirmMock).toHaveBeenCalledWith(
      expect.objectContaining({
        description: 'This contributor model trains on your data.',
        destructive: true
      })
    )

    await act(async () => {
      answer.resolve(true)
    })

    await waitFor(() => expect(requestGateway).toHaveBeenCalledTimes(2))
    expect(requestGateway).toHaveBeenLastCalledWith('config.set', {
      confirm_expensive_model: true,
      key: 'model',
      session_id: 'session-1',
      value: 'muse-spark-1.2-contributor --provider opencode-go'
    })
    expect($currentModel.get()).toBe('muse-spark-1.2-contributor')
    expect($currentProvider.get()).toBe('opencode-go')
  })

  it('keeps the current model when the guarded switch is declined (#112458)', async () => {
    $activeSessionId.set('session-1')
    setCurrentModel('gpt-5.6-sol')
    setCurrentProvider('openai-codex')

    const requestGateway = vi.fn().mockResolvedValueOnce({
      confirm_message: 'This contributor model trains on your data.',
      confirm_required: true,
      key: 'model',
      value: 'muse-spark-1.2-contributor'
    })

    confirmMock.mockResolvedValueOnce(false)

    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(controls.selectModel({ model: 'muse-spark-1.2-contributor', provider: 'opencode-go' })).resolves.toBe(
      false
    )

    // Declining is free and silent: no resend, no error toast, the pick is gone.
    await act(async () => {})
    expect(confirmMock).toHaveBeenCalledTimes(1)
    expect(requestGateway).toHaveBeenCalledTimes(1)
    expect($currentModel.get()).toBe('gpt-5.6-sol')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('keeps the pick when an OLDER gateway refuses a mid-turn switch', async () => {
    // Pre-deferral backends answer 4009 instead of parking the pick. Rolling
    // back would bounce the pill to the old model and toast an error at a user
    // who did nothing wrong; the pick still applies to the next turn.
    $activeSessionId.set('session-1')
    setCurrentModel('fable-5')
    setCurrentProvider('nous')

    const requestGateway = vi.fn(async () => {
      throw new Error('session busy — /interrupt the current turn before switching models')
    })

    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(controls.selectModel({ model: 'grok-4.5', provider: 'xai' })).resolves.toBe(true)

    expect($currentModel.get()).toBe('grok-4.5')
    expect($currentProvider.get()).toBe('xai')
    expect(getComposerModelSelection()).toMatchObject({ model: 'grok-4.5', provider: 'xai' })
    expect(notifyError).not.toHaveBeenCalled()
  })

  it.each(['no such model', '400: Unknown model: session busy before switching models'])(
    'still rolls back and reports a real switch failure (%s)',
    async message => {
      $activeSessionId.set('session-1')
      setCurrentModel('fable-5')
      setCurrentProvider('nous')
      setCurrentReasoningEffortWire('max')

      const requestGateway = vi.fn(async () => {
        throw new Error(message)
      })

      let controls!: Controls

      render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

      await expect(controls.selectModel({ model: 'bogus', provider: 'xai' })).resolves.toBe(false)

      expect($currentModel.get()).toBe('fable-5')
      expect($currentProvider.get()).toBe('nous')
      // The old route's clamp is true again once the switch is undone.
      expect($currentReasoningEffortWire.get()).toBe('max')
      expect(notifyError).toHaveBeenCalled()
    }
  )

  it('session-scopes MoA preset selections so they cannot persist as the global gateway default', async () => {
    $activeSessionId.set('session-1')
    const requestGateway = vi.fn(async () => ({ key: 'model', value: 'BeastMode' }) as never)
    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(
      controls.selectModel({
        model: 'BeastMode',
        provider: 'moa'
      })
    ).resolves.toBe(true)

    expect(requestGateway).toHaveBeenCalledWith('config.set', {
      session_id: 'session-1',
      key: 'model',
      value: 'BeastMode --provider moa --session'
    })
  })

  describe('draft model confirmation', () => {
    const pick = { model: 'training-tier', provider: 'relay' }
    const previous = { model: 'standard', provider: 'relay' }
    const warning = 'Training on your data.'

    function draft(warnings?: Record<string, string>) {
      setCurrentModel(previous.model)
      setCurrentProvider(previous.provider)
      setCurrentModelSource('manual')
      const queryClient = new QueryClient()
      const key = modelOptionsQueryKey('default')
      queryClient.setQueryData(key, {
        ...previous,
        providers: [{ slug: 'relay', models: [pick.model, previous.model, 'newer'], selection_warnings: warnings }]
      })
      const { result } = renderHook(() => useModelControls({ queryClient, requestGateway: vi.fn() }))

      return { select: result.current.selectModel, cached: () => queryClient.getQueryData(key) }
    }

    it.each([false, true])('keeps the previous draft until answered (accept: %s)', async accepted => {
      const { select, cached } = draft({ [pick.model]: warning })
      const answer = deferred<boolean>()
      confirmMock.mockReturnValueOnce(answer.promise)
      const pending = select(pick)

      expect(confirmMock).toHaveBeenCalledWith(expect.objectContaining({ description: warning }))
      expect(getNewChatModelSelection()).toMatchObject(previous)
      expect(getComposerModelSelection()).toMatchObject(previous)
      answer.resolve(accepted)
      await expect(pending).resolves.toBe(accepted)
      const expected = accepted ? pick : previous
      expect($currentModel.get()).toBe(expected.model)
      expect(getComposerModelSelection()).toMatchObject(expected)
      expect(getNewChatModelSelection()).toMatchObject(expected)
      expect(cached()).toMatchObject(expected)
    })

    it('does not replace a newer unguarded draft pick with a late confirmation', async () => {
      const { select } = draft({ [pick.model]: warning })
      const answer = deferred<boolean>()
      confirmMock.mockReturnValueOnce(answer.promise)
      const pending = select(pick)
      await expect(select({ ...pick, model: 'newer' })).resolves.toBe(true)
      expect(confirmMock).toHaveBeenCalledTimes(1)
      answer.resolve(true)
      await expect(pending).resolves.toBe(false)
      expect(getNewChatModelSelection().model).toBe('newer')
      expect($currentModel.get()).toBe('newer')
    })

    it('drops a late confirmation once another new chat was started', async () => {
      const { select } = draft({ [pick.model]: warning })
      const answer = deferred<boolean>()
      confirmMock.mockReturnValueOnce(answer.promise)
      const pending = select(pick)
      rotateFreshDraftKey()
      answer.resolve(true)
      await expect(pending).resolves.toBe(false)
      expect(getNewChatModelSelection()).toMatchObject(previous)
      expect($currentModel.get()).toBe(previous.model)
    })

    it('stores a listed pick immediately on an older backend without policy hints', async () => {
      const { select } = draft()
      notifyError.mockClear()
      const pending = select(pick)
      expect($currentModel.get()).toBe(pick.model)
      await expect(pending).resolves.toBe(true)
      expect(confirmMock).not.toHaveBeenCalled()
      expect(notifyError).not.toHaveBeenCalled()
    })

    it('stores a pick the list does not flag without asking', async () => {
      const { select } = draft({ [pick.model]: warning })
      await expect(select({ ...pick, model: 'newer' })).resolves.toBe(true)
      expect(confirmMock).not.toHaveBeenCalled()
      expect(getNewChatModelSelection().model).toBe('newer')
    })
  })

  it('stores a no-session pick as UI state with no gateway or global write', async () => {
    const requestGateway = vi.fn()
    let controls!: Controls

    render(<Harness onReady={value => (controls = value)} requestGateway={requestGateway} />)

    await expect(
      controls.selectModel({
        model: 'claude-sonnet-4.6',
        provider: 'anthropic'
      })
    ).resolves.toBe(true)

    // The pick is plain UI state; session.create ships it later. Nothing touches
    // the gateway or the profile default here.
    expect($currentModel.get()).toBe('claude-sonnet-4.6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('manual')
    expect(requestGateway).not.toHaveBeenCalled()
    expect(setGlobalModel).not.toHaveBeenCalled()
  })

  it('updates only the active profile new-chat cache', async () => {
    const queryClient = new QueryClient()
    $activeGatewayProfile.set('compass')

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    await result.current.selectModel({ model: 'qwen3.6:35b-65k', provider: 'custom:local-ollama' })

    expect(queryClient.getQueryData(modelOptionsQueryKey('compass'))).toMatchObject({
      model: 'qwen3.6:35b-65k',
      provider: 'custom:local-ollama'
    })
    expect(queryClient.getQueryData(modelOptionsQueryKey('default'))).toBeUndefined()
  })

  it('seeds an empty composer model from global but never clobbers a pick', async () => {
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-5.5', provider: 'openai-codex' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient: new QueryClient(),
        requestGateway: vi.fn()
      })
    )

    // Empty → seeds the default.
    await result.current.refreshCurrentModel()
    expect($currentModel.get()).toBe('openai/gpt-5.5')

    // A user pick must survive the lifecycle refreshes that fire on boot / fresh
    // draft / session events.
    setCurrentModel('anthropic/claude-sonnet-4.6')
    setCurrentModelSource('manual')
    setCurrentProvider('anthropic')
    await result.current.refreshCurrentModel()
    expect($currentModel.get()).toBe('anthropic/claude-sonnet-4.6')

    // A profile swap forces a reseed to the new profile's default.
    await result.current.refreshCurrentModel(true)
    expect($currentModel.get()).toBe('openai/gpt-5.5')
  })

  it('reads a forced profile reseed from that concrete profile', async () => {
    $activeGatewayProfile.set('fred-work')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'local/model', provider: 'custom:local' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient: new QueryClient(),
        requestGateway: vi.fn()
      })
    )

    await result.current.refreshCurrentModel(true)

    expect(getGlobalModelInfo).toHaveBeenCalledWith('fred-work')
    expect($currentProvider.get()).toBe('custom:local')
  })

  it('drops a sticky manual pick back to the Settings default on request (#107410)', async () => {
    // Picks are kept per owner; without one, setting them does nothing.
    setComposerSelectionOwner('local', 'default')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'deepseek-v4-flash', provider: 'custom:relay' })
    setCurrentModel('claude-sonnet-4-6')
    setCurrentProvider('anthropic')
    setCurrentModelSource('manual')
    setComposerReasoningEffort('high')
    composerSpeed.set('ultrafast')
    expect([getComposerReasoningEffort(), composerSpeed.get()]).toEqual(['high', 'ultrafast'])

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: vi.fn() }))

    result.current.followDefaultModel()
    expect([getComposerReasoningEffort(), composerSpeed.get()]).toEqual(['', ''])

    await waitFor(() => expect($currentModel.get()).toBe('deepseek-v4-flash'))
    expect($currentProvider.get()).toBe('custom:relay')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('keeps a sticky manual pick even when its provider row does not list the model', async () => {
    // Rows are hints: a custom endpoint serves ids the picker row lacks. The
    // pick is the user's selection and must not be reseeded to the default.
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'deepseek-v4-flash-0731', provider: 'custom:hyper' })

    const queryClient = new QueryClient()
    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      providers: [
        { aliases: ['custom:hyper', 'hyper'], models: ['deepseek-v4-flash-0731'], name: 'Hyper', slug: 'hyper' }
      ]
    })

    setCurrentModel('deepseek-v4.1-flash')
    setCurrentProvider('custom:hyper')
    setCurrentModelSource('manual')

    const { result } = renderHook(() => useModelControls({ queryClient, requestGateway: vi.fn() }))

    await result.current.refreshCurrentModel()

    expect($currentModel.get()).toBe('deepseek-v4.1-flash')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('does not let a stale forced profile refresh overwrite a newer picker choice', async () => {
    const profileDefault = deferred<Awaited<ReturnType<typeof getGlobalModelInfo>>>()
    vi.mocked(getGlobalModelInfo).mockReturnValueOnce(profileDefault.promise)

    const { result } = renderHook(() =>
      useModelControls({
        queryClient: new QueryClient(),
        requestGateway: vi.fn()
      })
    )

    const pendingRefresh = result.current.refreshCurrentModel(true)
    expect(getGlobalModelInfo).toHaveBeenCalled()

    await expect(
      result.current.selectModel({
        model: 'claude-sonnet-4.6',
        provider: 'anthropic'
      })
    ).resolves.toBe(true)

    profileDefault.resolve({ model: 'gpt-5.5', provider: 'openai-codex' })
    await pendingRefresh

    expect($currentModel.get()).toBe('claude-sonnet-4.6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('drops a model refresh if its composer owner changed before the reply', async () => {
    const previous = deferred<Awaited<ReturnType<typeof getGlobalModelInfo>>>()
    vi.mocked(getGlobalModelInfo).mockReturnValueOnce(previous.promise)
    setComposerSelectionOwner('studio', 'previous')

    try {
      const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: vi.fn() }))
      const pending = result.current.refreshCurrentModel(true)

      setComposerSelectionOwner('studio', 'project')
      setCurrentModel('project-model')
      setCurrentProvider('project-provider')
      previous.resolve({ model: 'previous-model', provider: 'previous-provider' })
      await pending

      expect($currentModel.get()).toBe('project-model')
      expect($currentProvider.get()).toBe('project-provider')
    } finally {
      setConnection({ mode: 'local', baseUrl: '' } as never)
    }
  })

  it('does not let an older profile refresh overwrite a newer profile', async () => {
    const profileB = deferred<Awaited<ReturnType<typeof getGlobalModelInfo>>>()
    const profileC = deferred<Awaited<ReturnType<typeof getGlobalModelInfo>>>()
    vi.mocked(getGlobalModelInfo).mockReturnValueOnce(profileB.promise).mockReturnValueOnce(profileC.promise)

    const { result } = renderHook(() =>
      useModelControls({
        queryClient: new QueryClient(),
        requestGateway: vi.fn()
      })
    )

    const refreshB = result.current.refreshCurrentModel(true)
    const refreshC = result.current.refreshCurrentModel(true)

    profileC.resolve({ model: 'profile-c-model', provider: 'profile-c-provider' })
    await refreshC
    profileB.resolve({ model: 'profile-b-model', provider: 'profile-b-provider' })
    await refreshB

    expect($currentModel.get()).toBe('profile-c-model')
    expect($currentProvider.get()).toBe('profile-c-provider')
  })

  it('refreshes legacy/default-derived composer state from the profile default', async () => {
    setCurrentModel('openai/gpt-5.5')
    setCurrentProvider('nous')
    setCurrentModelSource('')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'gpt-5.5', provider: 'openai-codex' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient: new QueryClient(),
        requestGateway: vi.fn()
      })
    )

    expect(getCurrentModelSource()).toBe('')

    await result.current.refreshCurrentModel()

    expect(getGlobalModelInfo).toHaveBeenCalled()
    expect($currentModel.get()).toBe('gpt-5.5')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('keeps an active-A focused-B selection cache and request on B', async () => {
    const queryClient = new QueryClient()
    const invalidateQueries = vi.spyOn(queryClient, 'invalidateQueries')
    $activeGatewayProfile.set('profile-a')
    $activeSessionId.set('runtime-a')
    setCurrentModel('primary/model')
    setCurrentProvider('openai')
    const requestGateway = vi.fn(async () => ({ key: 'model', value: 'tile-model' }) as never)

    const { result } = renderHook(() =>
      useModelControls({
        cacheOwnerConnectionId: 'connection-b',
        cacheProfile: 'profile-b',
        queryClient,
        requestGateway
      })
    )

    await expect(
      result.current.selectModel({
        model: 'tile-model',
        provider: 'anthropic',
        sessionId: 'runtime-b'
      })
    ).resolves.toBe(true)

    expect(requestGateway).toHaveBeenCalledWith('config.set', {
      session_id: 'runtime-b',
      key: 'model',
      value: 'tile-model --provider anthropic --session'
    })
    // Primary footer untouched — the busy primary must not absorb a tile pick.
    expect($currentModel.get()).toBe('primary/model')
    expect($currentProvider.get()).toBe('openai')
    expect(queryClient.getQueryData(modelOptionsQueryKey('profile-b', 'runtime-b', 'connection-b'))).toMatchObject({
      model: 'tile-model',
      provider: 'anthropic'
    })
    expect(queryClient.getQueryData(modelOptionsQueryKey('profile-a', 'runtime-b'))).toBeUndefined()
    expect(queryClient.getQueryData(modelOptionsQueryKey('profile-b', 'runtime-b', 'connection-a'))).toBeUndefined()
    expect(invalidateQueries).toHaveBeenCalledWith({
      exact: true,
      queryKey: modelOptionsQueryKey('profile-b', 'runtime-b', 'connection-b')
    })
  })

  it("withdraws the old route's wire stamp when a tile switches model", async () => {
    let tileState: Record<string, unknown> = {
      model: 'gpt-6.1-sol',
      provider: 'openai-codex',
      reasoningEffortWire: 'max'
    }

    tile.delegate = {
      updateSession: (_id: string, update: (state: Record<string, unknown>) => Record<string, unknown>) => {
        tileState = update(tileState)
      }
    }
    $activeSessionId.set('runtime-a')
    const requestGateway = vi.fn(async () => ({ key: 'model', value: 'gpt-6.1-luna' }) as never)
    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      await result.current.selectModel({ model: 'gpt-6.1-luna', provider: 'openai-codex', sessionId: 'runtime-b' })
    } finally {
      tile.delegate = null
    }

    // Until session.info re-stamps it, the tile pill must not present the old route's clamp.
    expect(tileState).toMatchObject({ model: 'gpt-6.1-luna', reasoningEffortWire: '' })
  })

  it("leaves a tile's slice alone when the pick re-selects the model it already runs", async () => {
    const running = { model: 'gpt-6.1-luna', provider: 'openai-codex', reasoningEffortWire: '' }
    $activeSessionId.set('runtime-a')
    SessionStates.$sessionStates.set({ 'runtime-b': running } as never)
    const published = sliceBackedTileDelegate()
    const requestGateway = vi.fn(async () => ({ key: 'model', value: running.model }) as never)
    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      await expect(
        result.current.selectModel({ model: running.model, provider: running.provider, sessionId: 'runtime-b' })
      ).resolves.toBe(true)
    } finally {
      tile.delegate = null
    }

    expect(published).toEqual([])
    expect(SessionStates.$sessionStates.get()['runtime-b']).toBe(running)
  })

  it("leaves a tile's slice alone when a failed pick rolls back onto what session.info already restored", async () => {
    const running = { model: 'gpt-6.1-sol', provider: 'openai-codex', reasoningEffortWire: 'max' }
    $activeSessionId.set('runtime-a')
    SessionStates.$sessionStates.set({ 'runtime-b': running } as never)
    const published = sliceBackedTileDelegate()

    const requestGateway = vi.fn(async () => {
      // A session.info heartbeat lands while config.set is in flight and repaints what the tile runs.
      SessionStates.$sessionStates.set({ ...SessionStates.$sessionStates.get(), 'runtime-b': running } as never)
      throw new Error('no such model')
    })

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      await expect(
        result.current.selectModel({ model: 'gpt-6.1-luna', provider: 'openai-codex', sessionId: 'runtime-b' })
      ).resolves.toBe(false)
    } finally {
      tile.delegate = null
    }

    // Only the optimistic paint is published; the rollback has nothing left to change.
    expect(published).toEqual(['runtime-b'])
    expect(SessionStates.$sessionStates.get()['runtime-b']).toBe(running)
  })

  it('restores the live pill and composer from the live session when a model switch fails', async () => {
    const runtimeId = 'runtime-live'
    const liveSelection = { model: 'live-model', provider: 'live-provider', reasoningEffortWire: 'high' }
    $activeSessionId.set(runtimeId)
    SessionStates.$sessionStates.set({ [runtimeId]: liveSelection } as never)
    setCurrentModel('stale-draft-model')
    setCurrentProvider('stale-draft-provider')
    setCurrentReasoningEffortWire('low')
    tile.delegate = {
      updateSession: (id: string, update: (state: ClientSessionState) => ClientSessionState) => {
        const states = SessionStates.$sessionStates.get()
        const updated = update(states[id])
        SessionStates.$sessionStates.set({ ...states, [id]: updated })

        return updated
      }
    }

    const requestGateway = vi.fn(async () => {
      throw new Error('no such model')
    })

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      expect(PRIMARY_SESSION_VIEW.$model.get()).toBe('live-model')
      await expect(result.current.selectModel({ model: 'unavailable-model', provider: 'unavailable-provider' })).resolves.toBe(
        false
      )

      expect(requestGateway).toHaveBeenCalledWith('config.set', {
        session_id: runtimeId,
        key: 'model',
        value: 'unavailable-model --provider unavailable-provider'
      })
      expect({
        model: PRIMARY_SESSION_VIEW.$model.get(),
        provider: PRIMARY_SESSION_VIEW.$provider.get(),
        reasoningEffortWire: PRIMARY_SESSION_VIEW.$reasoningEffortWire.get()
      }).toEqual(liveSelection)
      expect({
        model: $currentModel.get(),
        provider: $currentProvider.get(),
        reasoningEffortWire: $currentReasoningEffortWire.get()
      }).toEqual(liveSelection)
    } finally {
      tile.delegate = null
    }
  })

  it('restores the live pill and composer from the live session when a CONFIRMED guarded switch fails', async () => {
    const runtimeId = 'runtime-live'
    const liveSelection = { model: 'live-model', provider: 'live-provider', reasoningEffortWire: 'high' }
    $activeSessionId.set(runtimeId)
    SessionStates.$sessionStates.set({ [runtimeId]: liveSelection } as never)
    setCurrentModel('stale-draft-model')
    setCurrentProvider('stale-draft-provider')
    setCurrentReasoningEffortWire('low')
    tile.delegate = {
      updateSession: (id: string, update: (state: ClientSessionState) => ClientSessionState) => {
        const states = SessionStates.$sessionStates.get()
        const updated = update(states[id])
        SessionStates.$sessionStates.set({ ...states, [id]: updated })

        return updated
      }
    }

    // First answer asks for confirmation; the confirmed resend is then refused.
    const requestGateway = vi
      .fn()
      .mockResolvedValueOnce({
        confirm_message: 'This contributor model trains on your data.',
        confirm_required: true,
        key: 'model',
        value: 'muse-spark-1.2-contributor'
      })
      .mockRejectedValueOnce(new Error('no such model'))

    confirmMock.mockResolvedValueOnce(true)
    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      await expect(
        result.current.selectModel({ model: 'muse-spark-1.2-contributor', provider: 'opencode-go' })
      ).resolves.toBe(false)

      // The confirmed retry repaints optimistically, then fails: the rollback
      // baseline for that retry is the LIVE slice, never the stale draft globals.
      await waitFor(() => expect(requestGateway).toHaveBeenCalledTimes(2))
      expect(requestGateway).toHaveBeenLastCalledWith('config.set', {
        confirm_expensive_model: true,
        key: 'model',
        session_id: runtimeId,
        value: 'muse-spark-1.2-contributor --provider opencode-go'
      })
      await waitFor(() =>
        expect({
          model: PRIMARY_SESSION_VIEW.$model.get(),
          provider: PRIMARY_SESSION_VIEW.$provider.get(),
          reasoningEffortWire: PRIMARY_SESSION_VIEW.$reasoningEffortWire.get()
        }).toEqual(liveSelection)
      )
      expect({
        model: $currentModel.get(),
        provider: $currentProvider.get(),
        reasoningEffortWire: $currentReasoningEffortWire.get()
      }).toEqual(liveSelection)
    } finally {
      tile.delegate = null
    }
  })

  it('does not repaint a stale slice over the session the user switched to while the pick was in flight', async () => {
    // The pick is made on runtime-live, then the user activates runtime-next
    // while `config.set` is still pending. runtime-next may already be running
    // its own model, so the failed pick's rollback must leave its slice alone.
    const runtimeId = 'runtime-live'
    $activeSessionId.set(runtimeId)
    SessionStates.$sessionStates.set({
      [runtimeId]: { model: 'live-model', provider: 'live-provider', reasoningEffortWire: 'high' },
      'runtime-next': { model: 'next-model', provider: 'next-provider', reasoningEffortWire: 'max' }
    } as never)
    setCurrentModel('live-model')
    setCurrentProvider('live-provider')
    tile.delegate = {
      updateSession: (id: string, update: (state: ClientSessionState) => ClientSessionState) => {
        const states = SessionStates.$sessionStates.get()
        const updated = update(states[id])
        SessionStates.$sessionStates.set({ ...states, [id]: updated })

        return updated
      }
    }
    const switchAttempt = deferred()

    const requestGateway = vi.fn((_method: string, _params?: Record<string, unknown>) =>
      switchAttempt.promise.then(() => ({}) as never)
    )

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      const picking = result.current.selectModel({ model: 'pending-model', provider: 'pending-provider' })

      $activeSessionId.set('runtime-next')
      await act(async () => {
        switchAttempt.reject(new Error('no such model'))
      })

      await expect(picking).resolves.toBe(false)

      expect(SessionStates.$sessionStates.get()['runtime-next']).toMatchObject({
        model: 'next-model',
        provider: 'next-provider',
        reasoningEffortWire: 'max'
      })
      expect(SessionStates.$sessionStates.get()[runtimeId]).toMatchObject({
        model: 'live-model',
        provider: 'live-provider',
        reasoningEffortWire: 'high'
      })
    } finally {
      tile.delegate = null
    }
  })

  it('shows no wire stamp on the pill when the live slice carries none, even if the draft globals do', async () => {
    // The wire stamp belongs to the route the session is actually running. A
    // slice with no stamp must not inherit the stale draft's stamp while the
    // pick is in flight or after it fails.
    const runtimeId = 'runtime-live'
    const liveSelection = { model: 'live-model', provider: 'live-provider', reasoningEffortWire: '' }
    $activeSessionId.set(runtimeId)
    SessionStates.$sessionStates.set({ [runtimeId]: liveSelection } as never)
    setCurrentModel('live-model')
    setCurrentProvider('live-provider')
    setCurrentReasoningEffortWire('max')
    tile.delegate = {
      updateSession: (id: string, update: (state: ClientSessionState) => ClientSessionState) => {
        const states = SessionStates.$sessionStates.get()
        const updated = update(states[id])
        SessionStates.$sessionStates.set({ ...states, [id]: updated })

        return updated
      }
    }

    const requestGateway = vi.fn(async () => {
      throw new Error('no such model')
    })

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway }))

    try {
      await expect(result.current.selectModel({ model: 'unavailable-model', provider: 'unavailable-provider' })).resolves.toBe(
        false
      )

      expect(PRIMARY_SESSION_VIEW.$reasoningEffortWire.get()).toBe('')
      expect(SessionStates.$sessionStates.get()[runtimeId].reasoningEffortWire).toBe('')
    } finally {
      tile.delegate = null
    }
  })

  it('rolls a failed focused-B selection back only in B cache', async () => {
    const queryClient = new QueryClient()
    const ownerBKey = modelOptionsQueryKey('profile-b', 'runtime-b', 'connection-b')
    const ambientAKey = modelOptionsQueryKey('profile-a', 'runtime-b', 'connection-a')
    queryClient.setQueryData(ownerBKey, { model: 'old-b', provider: 'provider-b', providers: [] })
    queryClient.setQueryData(ambientAKey, { model: 'model-a', provider: 'provider-a', providers: [] })
    $activeGatewayProfile.set('profile-a')
    $activeSessionId.set('runtime-a')
    SessionStates.$sessionStates.set({
      'runtime-b': { model: 'old-b', provider: 'provider-b' }
    } as never)

    const requestGateway = vi.fn(async () => {
      throw new Error('no such model')
    })

    const { result } = renderHook(() =>
      useModelControls({
        cacheOwnerConnectionId: 'connection-b',
        cacheProfile: 'profile-b',
        queryClient,
        requestGateway
      })
    )

    await expect(result.current.selectModel({ model: 'bogus', provider: 'xai', sessionId: 'runtime-b' })).resolves.toBe(
      false
    )

    expect(queryClient.getQueryData(ownerBKey)).toMatchObject({ model: 'old-b', provider: 'provider-b' })
    expect(queryClient.getQueryData(ambientAKey)).toMatchObject({ model: 'model-a', provider: 'provider-a' })
    expect(notifyError).toHaveBeenCalled()
  })

  // ── Stale MoA pick (#90244) ───────────────────────────────────────────────
  // The composer pill kept reading `Model · moa: default` after every MoA
  // preset was disabled: a manual pick is sticky by design, but the virtual
  // `moa` provider's catalog row disappears entirely once no preset is
  // enabled — that one absence is authoritative, so the pick reseeds from
  // the profile default instead of persisting forever.
  it('reseeds a manual moa pick when the catalog no longer carries it (#90244)', async () => {
    const queryClient = new QueryClient()
    setCurrentModel('default')
    setCurrentProvider('moa')
    setCurrentModelSource('manual')
    // Populated catalog without a moa row: every preset disabled.
    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      model: 'openai/gpt-5.5',
      provider: 'openai',
      providers: [{ models: ['gpt-5.5'], name: 'OpenAI', slug: 'openai' }]
    })
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-5.5', provider: 'openai' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    await act(() => result.current.refreshCurrentModel())

    expect($currentModel.get()).toBe('openai/gpt-5.5')
    expect($currentProvider.get()).toBe('openai')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('keeps a manual moa pick while the catalog still offers the preset', async () => {
    const queryClient = new QueryClient()
    setCurrentModel('balanced')
    setCurrentProvider('moa')
    setCurrentModelSource('manual')
    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      model: 'openai/gpt-5.5',
      provider: 'openai',
      providers: [{ models: ['default', 'balanced'], name: 'Mixture of Agents', slug: 'moa' }]
    })
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-5.5', provider: 'openai' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    await act(() => result.current.refreshCurrentModel())

    expect($currentModel.get()).toBe('balanced')
    expect($currentProvider.get()).toBe('moa')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('keeps a manual moa pick when the catalog has not loaded yet', async () => {
    const queryClient = new QueryClient()
    setCurrentModel('default')
    setCurrentProvider('moa')
    setCurrentModelSource('manual')
    // Empty cache AND a catalog dispatcher that fails: absence of data must
    // never read as "the preset was removed".
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-5.5', provider: 'openai' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn(() => Promise.reject(new Error('gateway unavailable')))
      })
    )

    await act(() => result.current.refreshCurrentModel())

    expect($currentModel.get()).toBe('default')
    expect($currentProvider.get()).toBe('moa')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('never reseeds an ordinary manual pick the catalog lacks (custom slug)', async () => {
    const queryClient = new QueryClient()
    setCurrentModel('my-own-slug')
    setCurrentProvider('custom')
    setCurrentModelSource('manual')
    queryClient.setQueryData(modelOptionsQueryKey('default'), {
      model: 'openai/gpt-5.5',
      provider: 'openai',
      providers: [{ models: ['gpt-5.5'], name: 'OpenAI', slug: 'openai' }]
    })
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-5.5', provider: 'openai' })

    const { result } = renderHook(() =>
      useModelControls({
        queryClient,
        requestGateway: vi.fn()
      })
    )

    await act(() => result.current.refreshCurrentModel())

    // d595e636c83: a picked id is never rewritten to a catalog neighbour —
    // the moa exception must not leak into the general design.
    expect($currentModel.get()).toBe('my-own-slug')
    expect($currentProvider.get()).toBe('custom')
    expect(getCurrentModelSource()).toBe('manual')
  })

  // ── Stale native pick superseded by a custom default (#81922) ─────────────
  // `nvidia` -> `custom:nvidia` in config.yaml: the bare slug is the
  // pre-migration spelling of the SAME endpoint (#87035 aliases the two for one
  // catalog row), but shipping it builds the NATIVE provider and silently drops
  // the custom entry's `extra_body` (e.g. `thinking: {type: adaptive}`). The
  // bare slug must yield to the configured default.
  it('reseeds a sticky manual pick the profile default migrated to its custom-provider form (#81922)', async () => {
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'z-ai/glm-5.2', provider: 'custom:nvidia' })
    setCurrentModel('z-ai/glm-5.2')
    setCurrentProvider('nvidia')
    setCurrentModelSource('manual')

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: vi.fn() }))

    await act(() => result.current.refreshCurrentModel())

    expect($currentProvider.get()).toBe('custom:nvidia')
    expect($currentModel.get()).toBe('z-ai/glm-5.2')
    // 'default' means the next session.create omits the override entirely, so
    // the gateway resolves config.yaml's custom entry (with its extra_body).
    expect(getCurrentModelSource()).toBe('default')
  })

  it('keeps a manual pick of a different provider while the default is a custom entry', async () => {
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'z-ai/glm-5.2', provider: 'custom:nvidia' })
    setCurrentModel('claude-sonnet-4-6')
    setCurrentProvider('anthropic')
    setCurrentModelSource('manual')

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: vi.fn() }))

    await act(() => result.current.refreshCurrentModel())

    expect($currentModel.get()).toBe('claude-sonnet-4-6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('keeps a manual custom:* pick without consulting the profile default', async () => {
    setCurrentModel('deepseek-v4-flash')
    setCurrentProvider('custom:relay')
    setCurrentModelSource('manual')
    // getGlobalModelInfo is a shared module mock; count only this test's calls.
    vi.mocked(getGlobalModelInfo).mockClear()

    const { result } = renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: vi.fn() }))

    await act(() => result.current.refreshCurrentModel())

    expect($currentModel.get()).toBe('deepseek-v4-flash')
    expect($currentProvider.get()).toBe('custom:relay')
    expect(getCurrentModelSource()).toBe('manual')
    // A provider-class pick can never be shadowed by a custom:<key> default, so
    // the sticky path must not pay for a /api/model/info round trip.
    expect(getGlobalModelInfo).not.toHaveBeenCalled()
  })
})

// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/hermes', async orig => ({
  ...(await orig<object>()),
  getGlobalModelInfo: vi.fn().mockResolvedValue({ model: 'model-alpha', provider: 'custom' }),
  getHermesConfig: vi.fn(),
  getHermesConfigDefaults: vi.fn().mockResolvedValue({})
}))

vi.mock('@/store/config-issues-warning', () => ({
  warnIfConfigIssues: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/app/right-sidebar/files/use-project-tree', () => ({
  resetProjectTreeState: vi.fn()
}))

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

vi.mock('@/store/profile', async orig => ({
  ...(await orig<object>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined),
  refreshActiveProfile: vi.fn().mockResolvedValue(undefined),
  resolveNewChatOwnerRoute: vi.fn(() => null)
}))

import { useGatewayScopeRefresh } from '@/app/contrib/wiring-effects'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { useHermesConfig } from '@/app/session/hooks/use-hermes-config'
import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { desktopSessionCreateParams } from '@/app/session/hooks/use-session-actions/session-create-request'
import { useModelMenuController } from '@/app/shell/use-model-menu-controller'
import { getHermesConfig } from '@/hermes'
import { resetBinding, setBinding } from '@/store/keybinds'
import { $modelPresets, setModelPreset } from '@/store/model-presets'
import {
  $activeSessionId,
  $connection,
  $currentFastMode,
  $currentModel,
  $currentReasoningEffort,
  $currentServiceTier,
  $defaultReasoningEffort,
  getCurrentModelSource,
  rotateFreshDraftKey,
  setCurrentFastMode,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider,
  setCurrentReasoningEffort,
  setCurrentServiceTier,
  setDefaultReasoningEffort
} from '@/store/session'

import { deferred } from '../../../test/deferred'

const defaultConfig = { agent: { reasoning_effort: 'medium', service_tier: 'normal' } } as Awaited<
  ReturnType<typeof getHermesConfig>
>

const activeRow = { isActive: true, model: 'model-alpha', provider: 'custom' }

function mountDraft() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const requestGateway = vi.fn(async () => ({ model: 'model-alpha', provider: 'custom', providers: [] }))
  const activeSessionIdRef = { current: null as null | string }
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const config = renderHook(() => useHermesConfig({ activeSessionIdRef }))
  const controls = renderHook(
    () =>
      useModelControls({
        queryClient: client,
        refreshHermesConfig: config.result.current.refreshHermesConfig,
        requestGateway: requestGateway as never
      }),
    { wrapper }
  )
  const menu = renderHook(
    () =>
      useModelMenuController({
        onFollowDefaultModel: controls.result.current.followDefaultModel,
        onSelectModel: controls.result.current.selectModel,
        requestGateway: requestGateway as never
      }),
    { wrapper }
  )

  return { activeSessionIdRef, client, config, controls, menu, requestGateway }
}

describe('Use default draft effort and speed across config refreshes', () => {
  beforeEach(() => {
    rotateFreshDraftKey()
    $activeSessionId.set(null)
    setCurrentModel('model-alpha')
    setCurrentProvider('custom')
    setCurrentModelSource('default')
    setDefaultReasoningEffort('medium')
    setCurrentReasoningEffort('medium')
    setCurrentFastMode(false)
    setCurrentServiceTier('normal')
    $modelPresets.set({})
    setBinding('composer.reasoningUp', ['alt+.'])
    vi.mocked(getHermesConfig).mockResolvedValue(defaultConfig)
  })

  afterEach(() => {
    cleanup()
    rotateFreshDraftKey()
    resetBinding('composer.reasoningUp')
    $activeSessionId.set(null)
    $connection.set(null)
    setCurrentModel('')
    setCurrentProvider('')
    setCurrentModelSource('')
    setDefaultReasoningEffort('')
    setCurrentReasoningEffort('')
    setCurrentFastMode(false)
    setCurrentServiceTier('')
    $modelPresets.set({})
    vi.clearAllMocks()
  })

  it('keeps draft effort and speed edits across a later config refresh and ships them on session.create without pinning the model', async () => {
    const { client, config, menu } = mountDraft()

    try {
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
        menu.result.current.controller.setOptions({ fast: true, serviceTier: 'priority' }, activeRow)
      })

      expect($currentReasoningEffort.get()).toBe('low')
      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')
      expect(getCurrentModelSource()).toBe('default')

      await act(async () => {
        await config.result.current.refreshHermesConfig()
      })

      expect($currentReasoningEffort.get()).toBe('low')
      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')
      expect(getCurrentModelSource()).toBe('default')

      const createParams = await desktopSessionCreateParams('')

      expect(createParams).toMatchObject({
        fast: true,
        follow_model: true,
        reasoning_effort: 'low'
      })
      expect(createParams).not.toHaveProperty('model')
      expect(createParams).not.toHaveProperty('provider')
    } finally {
      client.clear()
    }
  })

  it('lets a draft effort edit win over an in-flight config refresh without marking the model manual', async () => {
    const { client, config, menu } = mountDraft()

    try {
      const pending = deferred<Awaited<ReturnType<typeof getHermesConfig>>>()
      vi.mocked(getHermesConfig).mockReturnValueOnce(pending.promise)

      let refresh!: Promise<void>
      act(() => {
        refresh = config.result.current.refreshHermesConfig()
      })

      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })

      pending.resolve(defaultConfig)
      await act(async () => {
        await refresh
      })

      expect($currentReasoningEffort.get()).toBe('low')
      expect($defaultReasoningEffort.get()).toBe('medium')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('protects an effort edit made via keyboard shortcut in a Use default draft across a config refresh', async () => {
    const requestGateway = vi.fn(async () => ({}))
    const keybinds = renderHook(
      () =>
        useKeybinds({
          archiveSelectedSession: () => undefined,
          openNewSessionTab: () => undefined,
          requestGateway: requestGateway as never,
          startFreshSession: () => undefined,
          toggleCommandCenter: () => undefined,
          toggleSelectedPin: () => undefined
        }),
      { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
    )
    const config = renderHook(() => useHermesConfig({ activeSessionIdRef: { current: null } }))

    act(() => {
      window.dispatchEvent(
        new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: 'Period', altKey: true, key: '.' })
      )
    })

    expect($currentReasoningEffort.get()).toBe('high')
    expect(getCurrentModelSource()).toBe('default')

    await act(async () => {
      await config.result.current.refreshHermesConfig()
    })

    expect($currentReasoningEffort.get()).toBe('high')
    expect(getCurrentModelSource()).toBe('default')

    const createParams = await desktopSessionCreateParams('')
    expect(createParams).toMatchObject({ follow_model: true, reasoning_effort: 'high' })
    expect(createParams).not.toHaveProperty('model')

    keybinds.unmount()
  })

  it('ends protection when the draft creates a session so the next new chat starts at the configured default', async () => {
    const { activeSessionIdRef, client, config, menu } = mountDraft()

    try {
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
        menu.result.current.controller.setOptions({ fast: true, serviceTier: 'priority' }, activeRow)
      })

      // Draft sends and becomes a live session.
      act(() => {
        activeSessionIdRef.current = 'rt-created'
        $activeSessionId.set('rt-created')
      })

      // User opens a fresh new chat.
      act(() => {
        rotateFreshDraftKey()
        activeSessionIdRef.current = null
        $activeSessionId.set(null)
      })

      await act(async () => {
        await config.result.current.refreshHermesConfig()
      })

      expect($currentReasoningEffort.get()).toBe('medium')
      expect($currentFastMode.get()).toBe(false)
      expect($currentServiceTier.get()).toBe('normal')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('ends protection when rotating to a new draft without creating a session', async () => {
    const { client, config, menu } = mountDraft()

    try {
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })

      act(() => {
        rotateFreshDraftKey()
      })

      await act(async () => {
        await config.result.current.refreshHermesConfig()
      })

      expect($currentReasoningEffort.get()).toBe('medium')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('lets an unedited Use default draft follow config refreshes for effort and speed', async () => {
    const { client, config } = mountDraft()

    try {
      vi.mocked(getHermesConfig).mockResolvedValueOnce({
        agent: { reasoning_effort: 'high', service_tier: 'priority' }
      } as Awaited<ReturnType<typeof getHermesConfig>>)

      await act(async () => {
        await config.result.current.refreshHermesConfig()
      })

      expect($currentReasoningEffort.get()).toBe('high')
      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('keeps a speed-only edit in a Use default draft across a config refresh without marking manual', async () => {
    const { client, config, menu } = mountDraft()

    try {
      act(() => {
        menu.result.current.controller.setOptions({ fast: true, serviceTier: 'priority' }, activeRow)
      })

      vi.mocked(getHermesConfig).mockResolvedValueOnce(defaultConfig)

      await act(async () => {
        await config.result.current.refreshHermesConfig()
      })

      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('lets an in-flight forced config refresh stand down for a newer draft edit while still reseeding when unraced', async () => {
    const { client, config, menu } = mountDraft()

    try {
      const pending = deferred<Awaited<ReturnType<typeof getHermesConfig>>>()
      vi.mocked(getHermesConfig).mockReturnValueOnce(pending.promise)

      let forcedRefresh!: Promise<void>
      act(() => {
        forcedRefresh = config.result.current.refreshHermesConfig(true)
      })

      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })

      pending.resolve({
        agent: { reasoning_effort: 'high', service_tier: 'priority' }
      } as Awaited<ReturnType<typeof getHermesConfig>>)
      await act(async () => {
        await forcedRefresh
      })

      expect($currentReasoningEffort.get()).toBe('low')
      expect($currentFastMode.get()).toBe(false)
      expect(getCurrentModelSource()).toBe('default')

      // A later non-raced forced refresh (e.g. profile switch) reseeds both and clears draft protection.
      vi.mocked(getHermesConfig).mockResolvedValueOnce(defaultConfig)
      await act(async () => {
        await config.result.current.refreshHermesConfig(true)
      })
      expect($currentReasoningEffort.get()).toBe('medium')
      expect($currentFastMode.get()).toBe(false)
    } finally {
      client.clear()
    }
  })

  it('keeps a draft effort edit across a reconnect to the same gateway', async () => {
    const { client, config, controls, menu } = mountDraft()
    const scopeHook = renderHook(
      ({ connId, profile }: { connId: string; profile: string }) =>
        useGatewayScopeRefresh(
          connId,
          profile,
          controls.result.current.refreshCurrentModel,
          config.result.current.refreshHermesConfig
        ),
      { initialProps: { connId: 'local', profile: 'default' } }
    )

    try {
      act(() => {
        $connection.set({
          baseUrl: 'http://127.0.0.1:19471',
          connectionId: 'local',
          mode: 'canonical',
          token: 't1',
          wsUrl: 'ws://127.0.0.1:19471/ws'
        } as never)
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })

      expect($currentReasoningEffort.get()).toBe('low')

      // Reconnect publishes a new connection descriptor for the same gateway and runs a non-forced config refresh.
      act(() => {
        $connection.set({
          baseUrl: 'http://127.0.0.1:19471',
          connectionId: 'local',
          mode: 'canonical',
          token: 't2',
          wsUrl: 'ws://127.0.0.1:19471/ws'
        } as never)
      })
      scopeHook.rerender({ connId: 'local', profile: 'default' })

      await act(async () => {
        await config.result.current.refreshHermesConfig(false)
      })

      expect($currentReasoningEffort.get()).toBe('low')
      expect(getCurrentModelSource()).toBe('default')

      const createParams = await desktopSessionCreateParams('')
      expect(createParams).toMatchObject({ follow_model: true, reasoning_effort: 'low' })
      expect(createParams).not.toHaveProperty('model')
    } finally {
      scopeHook.unmount()
      client.clear()
    }
  })

  it('applies the new default when switching to another gateway or profile', async () => {
    const { client, config, controls, menu } = mountDraft()
    const scopeHook = renderHook(
      ({ connId, profile }: { connId: string; profile: string }) =>
        useGatewayScopeRefresh(
          connId,
          profile,
          controls.result.current.refreshCurrentModel,
          config.result.current.refreshHermesConfig
        ),
      { initialProps: { connId: 'local', profile: 'default' } }
    )

    try {
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })
      expect($currentReasoningEffort.get()).toBe('low')

      // Switch to another gateway connection.
      vi.mocked(getHermesConfig).mockResolvedValueOnce({
        agent: { reasoning_effort: 'high', service_tier: 'priority' }
      } as Awaited<ReturnType<typeof getHermesConfig>>)

      await act(async () => {
        $connection.set({
          baseUrl: 'http://127.0.0.1:19481',
          connectionId: 'remote-1',
          mode: 'canonical',
          token: 't-remote',
          wsUrl: 'ws://127.0.0.1:19481/ws'
        } as never)
        scopeHook.rerender({ connId: 'remote-1', profile: 'default' })
        await Promise.resolve()
        await Promise.resolve()
      })

      expect($currentReasoningEffort.get()).toBe('high')
      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')

      // Edit effort again, then switch to another profile on the same gateway.
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })
      expect($currentReasoningEffort.get()).toBe('low')

      vi.mocked(getHermesConfig).mockResolvedValueOnce({
        agent: { reasoning_effort: 'xhigh', service_tier: 'normal' }
      } as Awaited<ReturnType<typeof getHermesConfig>>)

      await act(async () => {
        scopeHook.rerender({ connId: 'remote-1', profile: 'work' })
        await Promise.resolve()
        await Promise.resolve()
      })

      expect($currentReasoningEffort.get()).toBe('xhigh')
      expect($currentFastMode.get()).toBe(false)
      expect($currentServiceTier.get()).toBe('normal')
    } finally {
      scopeHook.unmount()
      client.clear()
    }
  })

  it('restores default effort and speed immediately on Use default without a manual config refresh, even if sent before refresh finishes', async () => {
    const { client, menu } = mountDraft()

    try {
      // Pick model-beta with a remembered high effort and priority speed.
      await act(async () => {
        setModelPreset('custom', 'model-beta', { effort: 'high', fast: true, serviceTier: 'priority' })
        const pickToken = menu.result.current.controller.beginSelect?.()
        const applied = await menu.result.current.controller.select('model-beta', 'custom', pickToken)
        expect(applied).toBe(true)
        menu.result.current.controller.applyPreset(
          { effort: 'high', fast: true, serviceTier: 'priority' },
          { model: 'model-beta', provider: 'custom' },
          pickToken
        )
      })

      expect($currentModel.get()).toBe('model-beta')
      expect($currentReasoningEffort.get()).toBe('high')
      expect($currentFastMode.get()).toBe(true)
      expect(getCurrentModelSource()).toBe('manual')

      // Hold the background config refresh open to simulate clicking Send immediately after Use default.
      const pendingConfig = deferred<Awaited<ReturnType<typeof getHermesConfig>>>()
      vi.mocked(getHermesConfig).mockReturnValueOnce(pendingConfig.promise)

      let selectPromise!: Promise<boolean | void> | void
      act(() => {
        selectPromise = menu.result.current.controller.defaultOption!.select()
      })

      // Sending immediately (before refreshHermesConfig resolves) must already ship the default effort and normal speed.
      expect(getCurrentModelSource()).toBe('default')
      expect($currentReasoningEffort.get()).toBe('medium')
      expect($currentFastMode.get()).toBe(false)
      const immediateCreate = await desktopSessionCreateParams('')
      expect(immediateCreate).toMatchObject({
        fast: false,
        follow_model: true,
        reasoning_effort: 'medium'
      })
      expect(immediateCreate).not.toHaveProperty('model')
      expect(immediateCreate).not.toHaveProperty('provider')

      // When refreshHermesConfig finishes, any updated configured default effort/speed applies too.
      await act(async () => {
        pendingConfig.resolve({
          agent: { reasoning_effort: 'low', service_tier: 'priority' }
        } as Awaited<ReturnType<typeof getHermesConfig>>)
        await selectPromise
      })

      expect(getHermesConfig).toHaveBeenCalledTimes(1)
      expect($currentModel.get()).toBe('model-alpha')
      expect($currentReasoningEffort.get()).toBe('low')
      expect($currentFastMode.get()).toBe(true)
      expect($currentServiceTier.get()).toBe('priority')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })

  it('clears an explicit draft effort edit and restores default effort when Use default is chosen', async () => {
    const { client, menu } = mountDraft()

    try {
      act(() => {
        menu.result.current.controller.setOptions({ effort: 'low' }, activeRow)
      })
      expect($currentReasoningEffort.get()).toBe('low')

      await act(async () => {
        await menu.result.current.controller.defaultOption!.select()
      })

      expect($currentReasoningEffort.get()).toBe('medium')
      expect(getCurrentModelSource()).toBe('default')
    } finally {
      client.clear()
    }
  })
})

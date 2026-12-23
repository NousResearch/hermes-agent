// @vitest-environment jsdom
import { QueryClient } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type * as HermesApi from '@/hermes'
import { getGlobalModelInfo } from '@/hermes'
import type * as ProfileStore from '@/store/profile'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $currentModel,
  $currentProvider,
  getCurrentModelSource,
  setComposerSelectionOwner,
  setConnection,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider
} from '@/store/session'

import { useModelControls } from '../session/hooks/use-model-controls'

import { useGatewayScopeRefresh } from './wiring-effects'

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesApi>()

  return {
    ...actual,
    getGlobalModelInfo: vi.fn()
  }
})

vi.mock('@/store/profile', async importOriginal => {
  const actual = await importOriginal<typeof ProfileStore>()

  return {
    ...actual,
    refreshActiveProfile: vi.fn().mockResolvedValue(undefined)
  }
})

vi.mock('@/store/config-issues-warning', () => ({
  warnIfConfigIssues: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('../right-sidebar/files/use-project-tree', () => ({
  resetProjectTreeState: vi.fn()
}))

describe('useGatewayScopeRefresh model pick preservation', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $activeSessionId.set(null)
    $activeGatewayProfile.set('default')
    // Reset composer selection scope back to bare legacy local scope ('').
    setConnection({
      baseUrl: 'http://127.0.0.1:9119',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as HermesConnection)
    setCurrentModel('')
    setCurrentProvider('')
    setCurrentModelSource('')
    vi.mocked(getGlobalModelInfo).mockReset()
  })

  afterEach(() => {
    vi.clearAllMocks()
  })

  it('preserves a saved manual model pick when cold boot resolves the initial connection id (null -> local)', async () => {
    // User previously selected openai-codex::gpt-6.3-astra while Settings default is nous::openai/gpt-6.3-astra.
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-6.3-astra', provider: 'nous' })

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: null as null | string, profile: 'default' } }
    )

    // Cold boot resolves connectionId null -> 'local' on the same profile.
    await act(async () => {
      rerender({ connId: 'local', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })

    // Must NOT overwrite the saved openai-codex manual pick with the Nous config default.
    expect($currentModel.get()).toBe('gpt-6.3-astra')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('preserves each owner manual pick across per-owner registry scope switches, and seeds owners without one', async () => {
    setComposerSelectionOwner('local', 'default')
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')

    vi.mocked(getGlobalModelInfo).mockImplementation(async profile =>
      profile === 'work'
        ? { model: 'claude-sonnet-4-6', provider: 'anthropic' }
        : { model: 'openai/gpt-6.3-astra', provider: 'nous' }
    )

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'local' as null | string, profile: 'default' } }
    )

    // Switch to 'work' (no saved manual pick) -> seeds 'work' default from config.
    $activeGatewayProfile.set('work')
    setComposerSelectionOwner('local', 'work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
      await Promise.resolve()
    })
    expect($currentModel.get()).toBe('claude-sonnet-4-6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('default')

    // Switch back to 'default' -> restores its saved openai-codex manual pick instead of clobbering with Nous.
    $activeGatewayProfile.set('default')
    setComposerSelectionOwner('local', 'default')
    await act(async () => {
      rerender({ connId: 'local', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })
    expect($currentModel.get()).toBe('gpt-6.3-astra')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('still force-reseeds when switching profiles on the legacy shared bare composer scope', async () => {
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'claude-sonnet-4-6', provider: 'anthropic' })

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'local' as null | string, profile: 'default' } }
    )

    // Legacy shared bare scope ('') switching profiles default -> work must reseed work's default.
    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('claude-sonnet-4-6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('preserves a saved manual model pick when cold boot lands on a remembered non-default local profile (null/default -> local/work)', async () => {
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'claude-sonnet-4-6', provider: 'anthropic' })

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: null as null | string, profile: 'default' } }
    )

    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('gpt-6.3-astra')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('preserves local bare-scope manual pick when returning from a remote/registry scope back to bare-scope local', async () => {
    // Local bare scope '' holds the user's manual pick.
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'openai/gpt-6.3-astra', provider: 'nous' })

    // Start on a remote registry-scoped connection.
    setComposerSelectionOwner('remote-1', 'default')

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'remote-1' as null | string, profile: 'default' } }
    )

    // Return to bare-scope local primary (e.g. Settings softSwitch).
    setConnection({
      baseUrl: 'http://127.0.0.1:9119',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as HermesConnection)
    await act(async () => {
      rerender({ connId: 'local', profile: 'default' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('gpt-6.3-astra')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('manual')
  })

  it('force-reseeds on same-connection profile swap from registry local/default into bare-scope local/work', async () => {
    // Stale manual pick left in shared bare scope '' from an earlier local profile.
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockResolvedValue({ model: 'claude-sonnet-4-6', provider: 'anthropic' })

    // Active route is local/default under registry scope (.registry.local.default).
    setComposerSelectionOwner('local', 'default')

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'local' as null | string, profile: 'default' } }
    )

    // Switching to named local profile 'work' via legacy profile door sets bare scope '' on same connection 'local'.
    setConnection({
      baseUrl: 'http://127.0.0.1:9119',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as HermesConnection)
    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('claude-sonnet-4-6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('force-reseeds when returning from a remote connection to a different bare-scope local profile', async () => {
    // Local bare scope '' holds default profile's manual pick.
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    vi.mocked(getGlobalModelInfo).mockImplementation(async profile =>
      profile === 'work'
        ? { model: 'claude-sonnet-4-6', provider: 'anthropic' }
        : { model: 'openai/gpt-6.3-astra', provider: 'nous' }
    )

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'local' as null | string, profile: 'default' } }
    )

    // Move to remote-1/work (same profile name as destination, different owner).
    setComposerSelectionOwner('remote-1', 'work')
    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'remote-1', profile: 'work' })
      await Promise.resolve()
    })

    // Return to bare-scope local/work via profile-only route: bare scope was owned by 'default', so 'work' must reseed.
    setConnection({
      baseUrl: 'http://127.0.0.1:9119',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as HermesConnection)
    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('claude-sonnet-4-6')
    expect($currentProvider.get()).toBe('anthropic')
    expect(getCurrentModelSource()).toBe('default')
  })

  it('discards slow in-flight forced model refresh from an earlier profile after A -> B -> A scope return', async () => {
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')

    let resolveWork!: (value: { model: string; provider: string }) => void
    const slowWorkPromise = new Promise<{ model: string; provider: string }>(resolve => {
      resolveWork = resolve
    })
    vi.mocked(getGlobalModelInfo).mockImplementation(async profile =>
      profile === 'work' ? slowWorkPromise : { model: 'openai/gpt-6.3-astra', provider: 'nous' }
    )

    const queryClient = new QueryClient()
    const refreshHermesConfig = vi.fn().mockResolvedValue(undefined)

    const { rerender } = renderHook(
      ({ connId, profile }: { connId: null | string; profile: string }) => {
        const { refreshCurrentModel } = useModelControls({ queryClient, requestGateway: vi.fn() })
        useGatewayScopeRefresh(connId, profile, refreshCurrentModel, refreshHermesConfig)
      },
      { initialProps: { connId: 'local' as null | string, profile: 'default' } }
    )

    // 1) local/default -> local/work starts slow forced model refresh for 'work'.
    $activeGatewayProfile.set('work')
    await act(async () => {
      rerender({ connId: 'local', profile: 'work' })
      await Promise.resolve()
    })

    // 2) Switch to remote-1/default, then back to bare local/default (unforced return) before work finishes.
    setComposerSelectionOwner('remote-1', 'default')
    $activeGatewayProfile.set('default')
    await act(async () => {
      rerender({ connId: 'remote-1', profile: 'default' })
      await Promise.resolve()
    })

    // Restore local bare scope manual pick and return to local/default (force=false, invalidateInFlight=true).
    setConnection({
      baseUrl: 'http://127.0.0.1:9119',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as HermesConnection)
    setCurrentModel('gpt-6.3-astra')
    setCurrentProvider('openai-codex')
    setCurrentModelSource('manual')
    $activeGatewayProfile.set('default')
    await act(async () => {
      rerender({ connId: 'local', profile: 'default' })
      await Promise.resolve()
    })

    // 3) Slow forced response for 'work' arrives late: epoch was invalidated, so it must be discarded.
    await act(async () => {
      resolveWork({ model: 'work-default', provider: 'anthropic' })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($currentModel.get()).toBe('gpt-6.3-astra')
    expect($currentProvider.get()).toBe('openai-codex')
    expect(getCurrentModelSource()).toBe('manual')
  })
})

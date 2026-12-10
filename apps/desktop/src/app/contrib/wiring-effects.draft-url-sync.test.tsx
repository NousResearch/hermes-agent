import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useCallback, useRef, useState } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { NEW_CHAT_ROUTE } from '@/app/routes'
import { useRouteResume } from '@/app/session/hooks/use-route-resume'
import { clearProfilePick, profilePickedInWindow } from '@/store/default-profile'
import { $committedDraftOwner, _resetDraftUrlSyncForTests } from '@/store/draft-url-sync'
import type * as GatewayStore from '@/store/gateway'
import { $gateway } from '@/store/gateway'
import type * as NotificationsStore from '@/store/notifications'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'
import { deferred } from '@/test/deferred'

const ensureGatewayForAgent = vi.hoisted(() => vi.fn())
const ensureGatewayForProfile = vi.hoisted(() => vi.fn())
const activeConnection = vi.hoisted(() => ({ current: 'local' }))
const activeProfile = vi.hoisted(() => ({ current: 'default' }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => activeConnection.current,
  activeGatewayProfileKey: () => activeProfile.current,
  ensureGatewayForAgent: (...args: unknown[]) => ensureGatewayForAgent(...args),
  ensureGatewayForProfile: (...args: unknown[]) => ensureGatewayForProfile(...args)
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof NotificationsStore>()),
  notifyError: vi.fn()
}))

import {
  $activeGatewayProfile,
  $gatewaySwapTarget,
  $newChatProfile,
  newSessionInAgent,
  newSessionInProfile,
  resolveNewChatOwnerRoute,
  selectProfile
} from '@/store/profile'
import { $profileSwitchFailure } from '@/store/profile-switch-state'

import { useBrowserDraftUrlSync, useFreshSessionRequest } from './wiring-effects'

interface HarnessHandle {
  location: () => { pathname: string; search: string }
  navigate: (to: string) => void
  selectSession: (id: null | string) => void
}

function Harness({ onReady }: { onReady: (handle: HarnessHandle) => void }) {
  const location = useLocation()
  const navigate = useNavigate()
  const [selected, setSelected] = useState<null | string>(null)

  const startFreshSessionDraft = useCallback(
    (options: { preserveProfileSwitch: true; preserveRoute?: boolean }) => {
      if (!options.preserveRoute) {
        void navigate(NEW_CHAT_ROUTE)
      }

      setSelected(null)
      setSelectedStoredSessionId(null)
      setActiveSessionId(null)
    },
    [navigate]
  )

  useFreshSessionRequest(startFreshSessionDraft)
  useBrowserDraftUrlSync(navigate, location.pathname, selected, null)

  onReady({
    location: () => ({ pathname: location.pathname, search: location.search }),
    navigate: to => void navigate(to),
    selectSession: id => {
      setSelected(id)
      setSelectedStoredSessionId(id)
    }
  })

  return null
}

function mount(initialUrl: string): HarnessHandle {
  window.history.replaceState(null, '', initialUrl)
  let current: HarnessHandle | null = null

  render(
    <HashRouter>
      <Harness
        onReady={handle => {
          current = handle
        }}
      />
    </HashRouter>
  )

  if (!current) {
    throw new Error('Harness did not mount')
  }

  return {
    location: () => current!.location(),
    navigate: to => current!.navigate(to),
    selectSession: id => current!.selectSession(id)
  }
}

function RouteAndDraftSyncHarness({ gatewayState }: { gatewayState: string }) {
  const location = useLocation()
  const navigate = useNavigate()
  const activeSessionIdRef = useRef<null | string>(null)
  const creatingSessionRef = useRef(false)
  const selectedStoredSessionIdRef = useRef<null | string>(null)
  const runtimeIdByStoredSessionIdRef = useRef(new Map<string, string>())
  const [freshDraftReady, setFreshDraftReady] = useState(true)

  const startFreshSessionDraft = useCallback(
    (options: boolean | { preserveProfileSwitch?: boolean; preserveRoute?: boolean }) => {
      const opts = typeof options === 'boolean' ? {} : options

      if (!opts.preserveRoute) {
        void navigate(NEW_CHAT_ROUTE, { replace: true })
      }

      setSelectedStoredSessionId(null)
      setActiveSessionId(null)
      setFreshDraftReady(true)
    },
    [navigate]
  )

  useFreshSessionRequest(startFreshSessionDraft)
  // useBrowserDraftUrlSync runs before useRouteResume in the same React commit.
  useBrowserDraftUrlSync(navigate, location.pathname, null, null)
  useRouteResume({
    activeSessionId: null,
    activeSessionIdRef,
    creatingSessionRef,
    currentView: 'chat',
    freshDraftReady,
    gatewayState,
    locationPathname: location.pathname,
    locationSearch: location.search,
    resumeFailedSessionId: null,
    resumeExhaustedSessionId: null,
    resumeSession: async () => undefined,
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef,
    sessionResumeRequest: null,
    startFreshSessionDraft
  })

  return null
}

beforeEach(() => {
  _resetDraftUrlSyncForTests()
  clearProfilePick()
  $gateway.set(null)
  activeConnection.current = 'local'
  activeProfile.current = 'default'
  $activeGatewayProfile.set('default')
  ensureGatewayForAgent.mockReset().mockImplementation(
    async (connectionId: string, profile: string, options?: { signal?: AbortSignal }) => {
      if (options?.signal?.aborted) {
        return false
      }

      activeConnection.current = connectionId
      activeProfile.current = profile

      return true
    }
  )
  ensureGatewayForProfile.mockReset().mockImplementation(async (profile: string) => {
    activeConnection.current = 'local'
    activeProfile.current = profile
  })
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  setSelectedStoredSessionId(null)
  setActiveSessionId(null)
})

afterEach(async () => {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
  cleanup()
  _resetDraftUrlSyncForTests()
  clearProfilePick()
  $gateway.set(null)
  delete window.document.documentElement.dataset.hermesDesktopHost
  window.history.replaceState(null, '', '/#/')
})

describe('useBrowserDraftUrlSync', () => {
  it('updates ?profile= for local picks and #/?connection=...&profile=... for remote picks', async () => {
    const handle = mount('/?profile=home#/session-1')
    act(() => handle.selectSession('session-1'))

    act(() => {
      newSessionInAgent({ connectionId: 'local', profile: 'hermes-contributor' })
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=hermes-contributor'))
    expect(window.location.hash).toBe('#/')

    act(() => {
      newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })

    await waitFor(() => expect(window.location.hash).toBe('#/?connection=hosted-services&profile=Reviewer'))
    expect(window.location.search).toBe('')
    expect(handle.location()).toEqual({ pathname: '/', search: '?connection=hosted-services&profile=Reviewer' })

    act(() => {
      newSessionInAgent({ connectionId: 'local', profile: 'default' })
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=default'))
    expect(window.location.hash).toBe('#/')
    expect(handle.location()).toEqual({ pathname: '/', search: '' })
  })

  it('also updates ?profile= when picking via newSessionInProfile', async () => {
    mount('/?profile=default#/')

    act(() => {
      newSessionInProfile('work')
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=work'))
    expect(window.location.hash).toBe('#/')
  })

  it('keeps a saved-chat link opened while a remote or local draft pick finishes', async () => {
    mount('/?profile=home#/')

    const remoteDial = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => remoteDial.promise)
    act(() => newSessionInAgent({ connectionId: 'hosted', profile: 'reviewer' }))
    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())

    await act(async () => {
      window.location.hash = '#/saved-chat'
      remoteDial.resolve(true)
    })

    expect(window.location.hash).toBe('#/saved-chat')
    expect(window.location.search).toBe('?profile=home')

    cleanup()
    _resetDraftUrlSyncForTests()
    mount('/?profile=home#/')

    const localDial = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => localDial.promise)
    act(() => newSessionInAgent({ connectionId: 'local', profile: 'work' }))
    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(2))

    await act(async () => {
      window.location.hash = '#/saved-chat'
      localDial.resolve(true)
    })

    expect(window.location.hash).toBe('#/saved-chat')
    expect(window.location.search).toBe('?profile=home')
  })

  it('does not update the URL on failed activation or superseded picks', async () => {
    mount('/?profile=home#/')

    ensureGatewayForAgent.mockResolvedValueOnce(false)
    act(() => {
      newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(window.location.search).toBe('?profile=home')
    expect(window.location.hash).toBe('#/')

    const first = deferred<boolean>()
    const second = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => first.promise).mockImplementationOnce(() => second.promise)

    act(() => {
      newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })
    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(2))
    act(() => {
      newSessionInAgent({ connectionId: 'local', profile: 'hermes-contributor' })
    })
    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(3))

    await act(async () => {
      first.resolve(true)
      await Promise.resolve()
    })

    expect(window.location.search).toBe('?profile=home')
    expect(window.location.hash).toBe('#/')

    await act(async () => {
      second.resolve(true)
      await Promise.resolve()
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=hermes-contributor'))
    expect(window.location.hash).toBe('#/')
  })

  it('does not hijack the URL if the user navigates to Settings or opens a session while dialing', async () => {
    const handle = mount('/?profile=home#/')

    const dial = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => dial.promise)

    act(() => {
      newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })

    act(() => {
      handle.navigate('/settings')
    })

    await act(async () => {
      dial.resolve(true)
      await Promise.resolve()
    })

    expect(window.location.hash).toBe('#/settings')
    expect(window.location.search).toBe('?profile=home')
  })

  it('leaves the URL untouched on native Electron', async () => {
    delete window.document.documentElement.dataset.hermesDesktopHost
    mount('/?profile=home#/')

    act(() => {
      newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(window.location.search).toBe('?profile=home')
    expect(window.location.hash).toBe('#/')
  })

  it('preserves both the remote draft hash and Send owner when an agent or profile pick fails to activate', async () => {
    mount('/#/?connection=hosted-services&profile=Reviewer')

    ensureGatewayForAgent.mockResolvedValueOnce(false)
    act(() => {
      newSessionInAgent({ connectionId: 'offline-host', profile: 'ops' })
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=hosted-services&profile=Reviewer')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-services', profile: 'Reviewer' })

    ensureGatewayForAgent.mockResolvedValueOnce(false)
    ensureGatewayForProfile.mockRejectedValueOnce(new Error('offline'))
    act(() => {
      newSessionInProfile('broken-profile')
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=hosted-services&profile=Reviewer')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-services', profile: 'Reviewer' })
  })

  it('does not let gatewayBecameOpen re-adopt a preserved remote draft while a newer pick is pending, and still adopts after failure', async () => {
    // 1. Disconnected remote draft A (even after arriving via popstate) -> pick remote B -> B's socket opens before activation finishes.
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    act(() => {
      window.dispatchEvent(new PopStateEvent('popstate'))
    })

    const pickB = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(
      async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
        const ok = await pickB.promise

        if (ok && !options?.signal?.aborted) {
          activeConnection.current = connectionId
        }

        return ok
      }
    )

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'hosted-b', profile: 'beta' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())

      // Socket for B opens before B's activation promise settles -> gatewayBecameOpen fires while hash still holds A.
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      // Route resume must NOT adopt A or overwrite B's pin.
      expect(ensureGatewayForAgent).toHaveBeenCalledTimes(1)
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-b', profile: 'beta' })

      // Now B's activation completes -> URL syncs cleanly to B and Send owner remains B.
      await act(async () => {
        pickB.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(window.location.hash).toBe('#/?connection=hosted-b&profile=beta'))
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-b', profile: 'beta' })
      expect(ensureGatewayForAgent).toHaveBeenCalledTimes(1)
    } finally {
      pickB.resolve(true)
    }

    // 2. Disconnected remote draft B (drifted onto local socket) -> pick C fails -> pending pick clears -> reconnect adopts B.
    activeConnection.current = 'local'
    rerender(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    ensureGatewayForAgent.mockResolvedValueOnce(false)
    act(() => {
      newSessionInAgent({ connectionId: 'offline-c', profile: 'gamma' })
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(window.location.hash).toBe('#/?connection=hosted-b&profile=beta')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-b', profile: 'beta' })

    // Reconnect after the failed pick should cleanly re-adopt B.
    ensureGatewayForAgent.mockImplementationOnce(async (connectionId: string) => {
      activeConnection.current = connectionId

      return true
    })
    rerender(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="open" />
      </HashRouter>
    )

    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-b', 'beta', expect.anything()))

    // 3. Disconnected remote draft B -> profile-only pick (`newSessionInProfile`) -> socket opens while pending -> finishes cleanly.
    rerender(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const profilePick = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(
      async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
        const ok = await profilePick.promise

        if (ok && !options?.signal?.aborted) {
          activeConnection.current = connectionId
        }

        return ok
      }
    )

    try {
      act(() => {
        newSessionInProfile('work')
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-b', 'work', expect.anything()))

      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-b', profile: 'work' })

      await act(async () => {
        profilePick.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(window.location.hash).toBe('#/?connection=hosted-b&profile=work'))
      expect(window.location.search).toBe('')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-b', profile: 'work' })
    } finally {
      profilePick.resolve(true)
    }
  })

  it('keeps committed local ?profile= intact when a deferred remote-to-local pick commits in the same render the gateway opens', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const localPick = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(
      async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
        const ok = await localPick.promise

        if (ok && !options?.signal?.aborted) {
          activeConnection.current = connectionId
        }

        return ok
      }
    )

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'local', profile: 'work' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledWith('local', 'work', expect.anything()))

      // Local pick commits in the same commit that gatewayState transitions to open:
      // useBrowserDraftUrlSync writes /?profile=work#/ before useRouteResume runs with stale locationSearch.
      await act(async () => {
        localPick.resolve(true)

        for (let i = 0; i < 10 && !$committedDraftOwner.get(); i += 1) {
          await Promise.resolve()
        }

        expect($committedDraftOwner.get()?.route).toEqual({ connectionId: 'local', profile: 'work' })
        rerender(
          <HashRouter>
            <RouteAndDraftSyncHarness gatewayState="open" />
          </HashRouter>
        )
      })

      expect(window.location.search).toBe('?profile=work')
      expect(window.location.hash).toBe('#/')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'local', profile: 'work' })
    } finally {
      localPick.resolve(true)
    }
  })

  it('revokes a pending pick and cancels its foreground activation on Back traversal to an explicit draft while disconnected', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickB = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(
      async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
        const ok = await pickB.promise

        if (ok && !options?.signal?.aborted) {
          activeConnection.current = connectionId
        }

        return ok
      }
    )

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'hosted-b', profile: 'beta' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())

      // While B is still pending and gateway is disconnected, Back lands on explicit draft C.
      act(() => {
        window.history.replaceState(null, '', '/#/?connection=hosted-c&profile=gamma')
        window.dispatchEvent(new PopStateEvent('popstate'))
      })

      // B resolves before gateway reconnect -> must NOT overwrite C's URL, Send owner, or foreground profile.
      await act(async () => {
        pickB.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(window.location.hash).toBe('#/?connection=hosted-c&profile=gamma')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-c', profile: 'gamma' })
      expect($activeGatewayProfile.get()).toBe('default')
      expect(activeConnection.current).toBe('local')

      // Reconnect adopts C so URL, Send owner, and foreground all stay on C.
      ensureGatewayForAgent.mockImplementationOnce(async (connectionId: string) => {
        activeConnection.current = connectionId

        return true
      })
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-c', 'gamma', expect.anything()))
      expect(window.location.hash).toBe('#/?connection=hosted-c&profile=gamma')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-c', profile: 'gamma' })
      expect($activeGatewayProfile.get()).toBe('gamma')
    } finally {
      pickB.resolve(true)
    }
  })

  it('reconciles the preserved draft owner when the gateway reopened on another owner before a pending pick fails', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickB = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(async () => pickB.promise)

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'hosted-b', profile: 'beta' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())

      // Gateway reopens onto local/default while B is still pending -> G1 skips adopting A.
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )
      expect(ensureGatewayForAgent).toHaveBeenCalledTimes(1)

      // Now B fails while the gateway is already open -> URL, Send pin, AND foreground all reconcile back to A.
      ensureGatewayForAgent.mockImplementationOnce(async (connectionId: string) => {
        activeConnection.current = connectionId

        return true
      })
      await act(async () => {
        pickB.resolve(false)
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-a', 'alpha', expect.anything()))
      expect(window.location.hash).toBe('#/?connection=hosted-a&profile=alpha')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-a', profile: 'alpha' })
      await waitFor(() => expect($activeGatewayProfile.get()).toBe('alpha'))
      expect(activeConnection.current).toBe('hosted-a')
    } finally {
      pickB.resolve(false)
    }
  })

  it('keeps profile-switch Retry working when preserved-draft recovery runs after a failed pick', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickBeta = deferred<void>()
    const recoverAlpha = deferred<boolean>()
    ensureGatewayForProfile.mockImplementationOnce(async () => pickBeta.promise)

    try {
      act(() => {
        newSessionInProfile('beta')
      })
      await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledWith('beta'))

      // Gateway reopens onto local/default while beta is still pending.
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )
      expect(ensureGatewayForAgent).not.toHaveBeenCalled()

      // beta fails -> foreground reconciles back to alpha, while Retry for beta stays intact.
      let recoverySignal: AbortSignal | undefined
      ensureGatewayForAgent.mockImplementationOnce(
        async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
          recoverySignal = options?.signal
          const ok = await recoverAlpha.promise

          if (ok && !options?.signal?.aborted) {
            activeConnection.current = connectionId
          }

          return ok
        }
      )

      await act(async () => {
        pickBeta.reject(new Error('beta offline'))
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-a', 'alpha', expect.anything()))
      expect($profileSwitchFailure.get()?.profile).toBe('beta')

      // Recovery finishes -> foreground is alpha, yet Retry is still available and clickable.
      await act(async () => {
        recoverAlpha.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect($activeGatewayProfile.get()).toBe('alpha'))
      expect(activeConnection.current).toBe('hosted-a')
      expect(recoverySignal?.aborted).toBe(false)
      expect($profileSwitchFailure.get()?.profile).toBe('beta')

      // Clicking Retry re-runs beta and commits its URL when it succeeds.
      ensureGatewayForProfile.mockImplementationOnce(async (profile: string) => {
        activeConnection.current = 'local'
        activeProfile.current = profile
      })
      act(() => {
        $profileSwitchFailure.get()?.retry()
      })

      await waitFor(() => expect(window.location.search).toBe('?profile=beta'))
      expect(window.location.hash).toBe('#/')
      expect($activeGatewayProfile.get()).toBe('beta')
      expect($newChatProfile.get()).toBe('beta')
      expect(resolveNewChatOwnerRoute()).toBeNull()
      expect($profileSwitchFailure.get()).toBeNull()
      expect(profilePickedInWindow()).toBe(true)
    } finally {
      pickBeta.resolve()
      recoverAlpha.resolve(false)
    }
  })

  it('switches gateways on Retry when a failed local pick shares the same non-default profile name as the recovered remote owner', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickLocalAlpha = deferred<void>()
    ensureGatewayForProfile.mockImplementationOnce(async () => pickLocalAlpha.promise)

    try {
      act(() => {
        newSessionInProfile('alpha')
      })
      await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledWith('alpha'))

      // Gateway opens on local/default while local/alpha is pending.
      $gateway.set({ connectionState: 'open' } as ReturnType<typeof $gateway.get>)
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      // local/alpha fails -> recovery restores foreground to hosted-a/alpha (same profile name!).
      ensureGatewayForAgent.mockImplementationOnce(async (connectionId: string, profile: string) => {
        activeConnection.current = connectionId
        activeProfile.current = profile

        return true
      })

      await act(async () => {
        pickLocalAlpha.reject(new Error('local alpha offline'))
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect($activeGatewayProfile.get()).toBe('alpha'))
      expect(activeConnection.current).toBe('hosted-a')
      expect(activeProfile.current).toBe('alpha')
      expect($profileSwitchFailure.get()?.profile).toBe('alpha')
      expect(profilePickedInWindow()).toBe(false)

      // Retry local/alpha must NOT fast-path on hosted-a/alpha — it must dial local and switch activeConnection.
      ensureGatewayForProfile.mockImplementationOnce(async (profile: string) => {
        activeConnection.current = 'local'
        activeProfile.current = profile
      })
      act(() => {
        $profileSwitchFailure.get()?.retry()
      })

      await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledTimes(2))
      await waitFor(() => expect(window.location.search).toBe('?profile=alpha'))
      expect(window.location.hash).toBe('#/')
      expect(activeConnection.current).toBe('local')
      expect(activeProfile.current).toBe('alpha')
      expect($activeGatewayProfile.get()).toBe('alpha')
      expect($newChatProfile.get()).toBe('alpha')
      expect(resolveNewChatOwnerRoute()).toBeNull()
      expect($profileSwitchFailure.get()).toBeNull()
      expect(profilePickedInWindow()).toBe(true)
    } finally {
      pickLocalAlpha.resolve()
    }
  })

  it('keeps the healthy local fast path when reselecting an already-open local profile via selectProfile', async () => {
    activeConnection.current = 'local'
    activeProfile.current = 'alpha'
    $activeGatewayProfile.set('alpha')
    $gateway.set({ connectionState: 'open' } as ReturnType<typeof $gateway.get>)

    const swapTargets: Array<null | string> = []
    const stop = $gatewaySwapTarget.listen(value => {
      swapTargets.push(value)
    })

    try {
      await act(async () => {
        selectProfile('alpha')
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(ensureGatewayForProfile).not.toHaveBeenCalled()
      expect(swapTargets).toEqual([])
      expect($activeGatewayProfile.get()).toBe('alpha')
      expect(profilePickedInWindow()).toBe(true)
    } finally {
      stop()
    }
  })

  it('aborts an in-flight preserved-draft recovery dial when the user clicks Retry', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickBeta = deferred<void>()
    const recoverAlpha = deferred<boolean>()
    ensureGatewayForProfile.mockImplementationOnce(async () => pickBeta.promise)

    try {
      act(() => {
        newSessionInProfile('beta')
      })
      await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledWith('beta'))

      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      let recoverySignal: AbortSignal | undefined
      ensureGatewayForAgent.mockImplementationOnce(
        async (connectionId: string, _profile: string, options?: { signal?: AbortSignal }) => {
          recoverySignal = options?.signal
          const ok = await recoverAlpha.promise

          if (ok && !options?.signal?.aborted) {
            activeConnection.current = connectionId
          }

          return ok
        }
      )

      await act(async () => {
        pickBeta.reject(new Error('beta offline'))
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-a', 'alpha', expect.anything()))
      expect(recoverySignal?.aborted).toBe(false)
      expect($profileSwitchFailure.get()?.profile).toBe('beta')

      // Click Retry BEFORE recovery finishes -> recovery aborts immediately and beta wins.
      ensureGatewayForProfile.mockImplementationOnce(async (profile: string) => {
        activeConnection.current = 'local'
        activeProfile.current = profile
      })
      act(() => {
        $profileSwitchFailure.get()?.retry()
      })

      expect(recoverySignal?.aborted).toBe(true)

      await act(async () => {
        recoverAlpha.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      await waitFor(() => expect(window.location.search).toBe('?profile=beta'))
      expect(window.location.hash).toBe('#/')
      expect($activeGatewayProfile.get()).toBe('beta')
      expect(activeConnection.current).toBe('local')
      expect($newChatProfile.get()).toBe('beta')
      expect(resolveNewChatOwnerRoute()).toBeNull()
      expect($profileSwitchFailure.get()).toBeNull()
    } finally {
      pickBeta.resolve()
      recoverAlpha.resolve(false)
    }
  })

  it('cancels an in-flight pick on Back traversal to bare /#/ so late resolution does not overwrite /#/', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickB = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(
      async (connectionId: string, profile: string, options?: { signal?: AbortSignal }) => {
        const ok = await pickB.promise

        if (ok && !options?.signal?.aborted) {
          activeConnection.current = connectionId
          activeProfile.current = profile
        }

        return ok
      }
    )

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'hosted-b', profile: 'beta' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledWith('hosted-b', 'beta', expect.anything()))

      act(() => {
        window.history.replaceState(null, '', '/#/')
        window.dispatchEvent(new PopStateEvent('popstate'))
      })

      await act(async () => {
        pickB.resolve(true)
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(window.location.hash).toBe('#/')
      expect(window.location.search).toBe('')
      expect($activeGatewayProfile.get()).toBe('default')
      expect(activeConnection.current).toBe('local')
    } finally {
      pickB.resolve(false)
    }
  })

  it('clears pendingDraftPickIntent when an agent pick is aborted by opening a saved session', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    const { rerender } = render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="connecting" />
      </HashRouter>
    )

    const pickB = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(async () => pickB.promise)

    try {
      act(() => {
        newSessionInAgent({ connectionId: 'hosted-b', profile: 'beta' })
      })
      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledWith('hosted-b', 'beta', expect.anything()))

      // Opening a saved session aborts B's activation without advancing newChatIntent.
      await act(async () => {
        setSelectedStoredSessionId('sess-1')
        await Promise.resolve()
        await Promise.resolve()
      })

      // Returning to the preserved draft and reconnecting must still adopt hosted-a/alpha.
      setSelectedStoredSessionId(null)
      ensureGatewayForAgent.mockImplementationOnce(async (connectionId: string, profile: string) => {
        activeConnection.current = connectionId
        activeProfile.current = profile

        return true
      })
      rerender(
        <HashRouter>
          <RouteAndDraftSyncHarness gatewayState="open" />
        </HashRouter>
      )

      await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenLastCalledWith('hosted-a', 'alpha', expect.anything()))
      expect($activeGatewayProfile.get()).toBe('alpha')
    } finally {
      pickB.resolve(false)
    }
  })

  it('does not restore preserved draft owner when an aborted profile pick rejects', async () => {
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
    render(
      <HashRouter>
        <RouteAndDraftSyncHarness gatewayState="open" />
      </HashRouter>
    )

    const pickBeta = deferred<void>()
    ensureGatewayForProfile.mockImplementationOnce(async () => pickBeta.promise)

    try {
      act(() => {
        newSessionInProfile('beta')
      })
      await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledWith('beta'))

      act(() => {
        setSelectedStoredSessionId('sess-1')
      })

      await act(async () => {
        pickBeta.reject(new Error('beta offline'))
        await Promise.resolve()
        await Promise.resolve()
      })

      expect(resolveNewChatOwnerRoute()).toBeNull()
    } finally {
      pickBeta.resolve()
    }
  })
})

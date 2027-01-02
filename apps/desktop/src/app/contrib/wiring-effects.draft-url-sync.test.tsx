import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useCallback, useState } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { NEW_CHAT_ROUTE } from '@/app/routes'
import { clearProfilePick } from '@/store/default-profile'
import { _resetDraftUrlSyncForTests } from '@/store/draft-url-sync'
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
  newSessionInAgent,
  newSessionInProfile,
  resolveNewChatOwnerRoute
} from '@/store/profile'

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
      void newSessionInAgent({ connectionId: 'local', profile: 'hermes-contributor' })
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=hermes-contributor'))
    expect(window.location.hash).toBe('#/')

    act(() => {
      void newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })

    await waitFor(() => expect(window.location.hash).toBe('#/?connection=hosted-services&profile=Reviewer'))
    expect(window.location.search).toBe('')
    expect(handle.location()).toEqual({ pathname: '/', search: '?connection=hosted-services&profile=Reviewer' })

    act(() => {
      void newSessionInAgent({ connectionId: 'local', profile: 'default' })
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=default'))
    expect(window.location.hash).toBe('#/')
    expect(handle.location()).toEqual({ pathname: '/', search: '' })
  })

  it('also updates ?profile= when picking via newSessionInProfile', async () => {
    mount('/?profile=default#/')

    act(() => {
      void newSessionInProfile('work')
    })

    await waitFor(() => expect(window.location.search).toBe('?profile=work'))
    expect(window.location.hash).toBe('#/')
  })

  it('keeps a saved-chat link opened while a remote or local draft pick finishes', async () => {
    mount('/?profile=home#/')

    const remoteDial = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => remoteDial.promise)
    act(() => {
      void newSessionInAgent({ connectionId: 'hosted', profile: 'reviewer' })
    })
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
    act(() => {
      void newSessionInAgent({ connectionId: 'local', profile: 'work' })
    })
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
      void newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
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
      void newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
    })
    await waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(2))
    act(() => {
      void newSessionInAgent({ connectionId: 'local', profile: 'hermes-contributor' })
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
      void newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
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
      void newSessionInAgent({ connectionId: 'hosted-services', profile: 'Reviewer' })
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
      void newSessionInAgent({ connectionId: 'offline-host', profile: 'ops' })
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
      void newSessionInProfile('broken-profile')
    })

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=hosted-services&profile=Reviewer')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'hosted-services', profile: 'Reviewer' })
  })
})

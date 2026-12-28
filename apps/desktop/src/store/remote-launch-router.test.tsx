// @vitest-environment jsdom
import { act, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { useRef } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { routeSessionId } from '@/app/routes'
import { useRouteResume } from '@/app/session/hooks/use-route-resume'

import {
  _resetRemoteLaunchForTests,
  installRemoteLaunchBoot,
  onRemoteLaunchLiveSessions,
  type RemoteLaunchTarget
} from './remote-launch'
import { $gatewayState, $sessionResumeRequest, setSessions } from './session'

const KEY = 'hermes-desktop-remote-launch-picture-v1'
const target: RemoteLaunchTarget = {
  authMode: 'token',
  baseUrl: 'https://r.example',
  connectionId: 'conn-a',
  identityFingerprint: 'token:aaa',
  profile: 'default',
  remoteKind: 'url'
}

function seedAndSetup() {
  localStorage.setItem(
    KEY,
    JSON.stringify({
      baseUrl: target.baseUrl,
      connectionId: target.connectionId,
      identity: target.identityFingerprint,
      lastMessages: [],
      lastSessionId: 'one',
      profile: 'default',
      remoteHost: '',
      remoteKind: 'url',
      remoteProfile: '',
      sessions: [
        { id: 'one', connection_id: 'conn-a', profile: 'default' },
        { id: 'B', connection_id: 'conn-a', profile: 'default' }
      ],
      sshPort: 22,
      version: 1
    })
  )
  ;(window as unknown as Record<string, unknown>).hermesDesktop = {
    assumeFreshInstall: false,
    connections: { onChanged: () => () => {} },
    launchId: 'l1',
    localProfile: null,
    onConnectionApplied: () => () => {},
    onRemoteLogout: () => () => {},
    remoteLaunch: target
  }
  window.history.replaceState(null, '', '/#/one')
}

function Harness({
  gatewayState,
  resumeSession
}: {
  gatewayState: 'connecting' | 'open'
  resumeSession: ReturnType<typeof vi.fn>
}) {
  const location = useLocation()
  const activeRef = useRef<string | null>(null)
  const creatingRef = useRef(false)
  const runtimeMapRef = useRef(new Map<string, string>())
  const selectedRef = useRef<string | null>(null)
  const routedSessionId = routeSessionId(location.pathname)

  useRouteResume({
    activeSessionId: null,
    activeSessionIdRef: activeRef,
    creatingSessionRef: creatingRef,
    currentView: 'chat',
    freshDraftReady: false,
    gatewayState,
    locationPathname: location.pathname,
    locationSearch: location.search,
    resumeExhaustedSessionId: null,
    resumeFailedSessionId: null,
    resumeSession: resumeSession as never,
    routedSessionId,
    runtimeIdByStoredSessionIdRef: runtimeMapRef,
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: selectedRef,
    sessionResumeRequest: null,
    startFreshSessionDraft: vi.fn()
  })

  return <div data-testid="path">{location.pathname}</div>
}

describe('remote-launch abort updates HashRouter and stops useRouteResume (Ied9y)', () => {
  beforeEach(() => {
    localStorage.clear()
    _resetRemoteLaunchForTests()
  })
  afterEach(() => {
    _resetRemoteLaunchForTests()
    delete (window as unknown as Record<string, unknown>).hermesDesktop
  })

  it('updates hash and useLocation and does not resume old chat after failed launch', async () => {
    seedAndSetup()
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(true)
    const resumeSession = vi.fn()

    const { getByTestId, rerender } = render(
      <HashRouter>
        <Harness gatewayState="connecting" resumeSession={resumeSession} />
      </HashRouter>
    )
    expect(getByTestId('path').textContent).toBe('/one')

    await act(async () => {
      boot.set({ error: 'auth failed', phase: 'renderer.boot.error' })
      await Promise.resolve()
    })
    expect(window.location.hash).toBe('#/')
    expect(getByTestId('path').textContent).toBe('/')

    await act(async () => {
      rerender(
        <HashRouter>
          <Harness gatewayState="open" resumeSession={resumeSession} />
        </HashRouter>
      )
    })
    expect(resumeSession).not.toHaveBeenCalled()
  })

  it('leaves no abandoned chat one Back away after an abort and a successful retry', async () => {
    seedAndSetup()
    window.history.replaceState(null, '', '/#/settings')
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(true)
    const resumeSession = vi.fn()
    let navigate: ReturnType<typeof useNavigate>

    function Navigator() {
      navigate = useNavigate()

      return null
    }

    const view = (gatewayState: 'connecting' | 'open') => (
      <HashRouter>
        <Navigator />
        <Harness gatewayState={gatewayState} resumeSession={resumeSession} />
      </HashRouter>
    )

    const { getByTestId, rerender } = render(view('connecting'))
    await act(async () => {
      await navigate('/one')
    })
    expect(getByTestId('path').textContent).toBe('/one')
    const { idx } = window.history.state

    await act(async () => {
      boot.set({ error: 'auth failed', phase: 'renderer.boot.error' })
    })
    expect(getByTestId('path').textContent).toBe('/')
    const { idx: idxAfterAbort } = window.history.state

    await act(async () => {
      rerender(view('open'))
    })
    await act(async () => {
      const popped = new Promise(resolve => window.addEventListener('popstate', resolve, { once: true }))
      await navigate(-1)
      await popped
    })
    expect(getByTestId('path').textContent).toBe('/settings')
    expect(resumeSession).not.toHaveBeenCalled()
    // The Back/Forward buttons count entries by the router's `idx`.
    expect(idxAfterAbort).toBe(idx)
  })

  it('resets clicked provisional row B with query params and retry-after-live-list through HashRouter (Iewb7)', async () => {
    seedAndSetup()
    $gatewayState.set('connecting')
    window.history.replaceState(null, '', '/#/B?connection=conn-a&profile=default')
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(true)
    $sessionResumeRequest.set({ sessionId: 'B', seq: 9 } as never)
    setSessions([{ id: 'live' }] as never)
    onRemoteLaunchLiveSessions()
    const resumeSession = vi.fn()

    const { getByTestId, rerender } = render(
      <HashRouter>
        <Harness gatewayState="connecting" resumeSession={resumeSession} />
      </HashRouter>
    )
    expect(getByTestId('path').textContent).toBe('/B')

    await act(async () => {
      boot.set({ error: null, phase: 'renderer.boot.retry' })
      await Promise.resolve()
    })
    expect(window.location.hash).toBe('#/')
    expect(getByTestId('path').textContent).toBe('/')
    expect($sessionResumeRequest.get()).toBeNull()

    await act(async () => {
      $gatewayState.set('open')
      rerender(
        <HashRouter>
          <Harness gatewayState="open" resumeSession={resumeSession} />
        </HashRouter>
      )
    })
    expect(resumeSession).not.toHaveBeenCalled()
  })
})

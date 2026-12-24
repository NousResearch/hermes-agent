// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { act, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { useEffect, useRef } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRouteResume } from '@/app/session/hooks/use-route-resume'

import { $routeRequest } from './recovery-requests'
import { _resetRemoteLaunchForTests, installRemoteLaunchBoot, onRemoteLaunchLiveSessions, type RemoteLaunchTarget } from './remote-launch'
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
  localStorage.setItem(KEY, JSON.stringify({
    baseUrl: target.baseUrl, connectionId: target.connectionId, identity: target.identityFingerprint,
    lastMessages: [], lastSessionId: 'one', profile: 'default', remoteHost: '', remoteKind: 'url',
    remoteProfile: '', sessions: [{ id: 'one', connection_id: 'conn-a', profile: 'default' }, { id: 'B', connection_id: 'conn-a', profile: 'default' }], sshPort: 22, version: 1
  }))
  ;(window as unknown as Record<string, unknown>).hermesDesktop = {
    assumeFreshInstall: false, connections: { onChanged: () => () => {} }, launchId: 'l1',
    localProfile: null, onConnectionApplied: () => () => {}, onRemoteLogout: () => () => {}, remoteLaunch: target
  }
  window.history.replaceState(null, '', '/#/one')
}

function Harness({ gatewayState, resumeSession, withRouteRequest }: { gatewayState: 'connecting' | 'open'; resumeSession: ReturnType<typeof vi.fn>; withRouteRequest: boolean }) {
  const location = useLocation()
  const navigate = useNavigate()
  const routeRequest = useStore($routeRequest)
  const seenRef = useRef(routeRequest?.seq ?? 0)
  const activeRef = useRef<string | null>(null)
  const creatingRef = useRef(false)
  const runtimeMapRef = useRef(new Map<string, string>())
  const selectedRef = useRef<string | null>(null)
  const routedSessionId = location.pathname.length > 1 ? location.pathname.slice(1) : null

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- matches wiring.tsx one-shot request-seen sentinel
  useEffect(() => {
    if (!withRouteRequest || !routeRequest || routeRequest.seq === seenRef.current) { return }
    seenRef.current = routeRequest.seq
    void navigate(routeRequest.path, routeRequest.replace ? { replace: true } : undefined)
  }, [navigate, routeRequest, withRouteRequest])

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
  beforeEach(() => { localStorage.clear(); _resetRemoteLaunchForTests(); $routeRequest.set(null) })
  afterEach(() => { _resetRemoteLaunchForTests(); delete (window as unknown as Record<string, unknown>).hermesDesktop })

  for (const withRouteRequest of [true, false]) {
    it(`updates hash and useLocation and does not resume old chat after failed launch (withRouteRequest=${withRouteRequest})`, async () => {
      seedAndSetup()
      const boot = atom({ error: null as null | string, phase: 'init' })
      expect(installRemoteLaunchBoot(boot)).toBe(true)
      const resumeSession = vi.fn()

      const { getByTestId, rerender } = render(
        <HashRouter>
          <Harness gatewayState="connecting" resumeSession={resumeSession} withRouteRequest={withRouteRequest} />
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
            <Harness gatewayState="open" resumeSession={resumeSession} withRouteRequest={withRouteRequest} />
          </HashRouter>
        )
      })
      expect(resumeSession).not.toHaveBeenCalled()
    })
  }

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
        <Harness gatewayState="connecting" resumeSession={resumeSession} withRouteRequest />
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
          <Harness gatewayState="open" resumeSession={resumeSession} withRouteRequest />
        </HashRouter>
      )
    })
    expect(resumeSession).not.toHaveBeenCalled()
  })
})

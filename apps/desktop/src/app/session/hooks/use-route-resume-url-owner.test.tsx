import { cleanup, render } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SessionProfileRoute } from '@/store/session-request-router'

const adoptRoutedNewChatOwner = vi.hoisted(() => vi.fn((..._args: unknown[]) => undefined))
const isRoutedDraftOwnerActive = vi.hoisted(() => vi.fn((..._args: unknown[]) => false))

vi.mock('@/app/session/routed-draft-owner', () => ({
  adoptRoutedNewChatOwner: (...args: unknown[]) => adoptRoutedNewChatOwner(...args),
  isRoutedDraftOwnerActive: (...args: unknown[]) => isRoutedDraftOwnerActive(...args)
}))

import { useRouteResume } from './use-route-resume'

vi.mock('@/store/session-states', () => ({ markSelectionRestore: vi.fn() }))

interface HarnessProps {
  activeSessionId: null | string
  activeSessionIdRef: MutableRefObject<null | string>
  creatingSessionRef: MutableRefObject<boolean>
  currentView: string
  freshDraftReady: boolean
  gatewayState: string
  locationPathname: string
  locationSearch?: string
  resumeSession: (
    sessionId: string,
    focus: boolean,
    ownerRoute?: SessionProfileRoute,
    options?: { authoritativeSnapshot?: boolean }
  ) => Promise<unknown>
  routedSessionId: null | string
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>
  selectedStoredSessionId: null | string
  selectedStoredSessionIdRef: MutableRefObject<null | string>
  sessionResumeRequest?: null | {
    authoritativeSnapshot?: boolean
    ownerRoute?: SessionProfileRoute
    sequence: number
    sessionId: string
  }
  startFreshSessionDraft: (
    options:
      | boolean
      | {
          preserveProfileSwitch?: boolean
          preserveRoute?: boolean
          replaceRoute?: boolean
          rotateFreshDraftKey?: boolean
        }
  ) => unknown
}

function RouteResumeUrlHarness({ sessionResumeRequest = null, ...props }: HarnessProps) {
  useRouteResume({
    ...props,
    resumeExhaustedSessionId: null,
    resumeFailedSessionId: null,
    sessionResumeRequest
  })

  return null
}

describe('useRouteResume URL owner routing', () => {
  afterEach(() => {
    cleanup()
    adoptRoutedNewChatOwner.mockReset()
    isRoutedDraftOwnerActive.mockReset().mockReturnValue(false)
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/#/')
    vi.restoreAllMocks()
  })

  it('resumes a remote hash route owner without localStorage hints and strips stale ?profile= on Webapp', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=hermes-contributor#/remote-1?connection=dados-fly&profile=default')

    render(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/remote-1"
        locationSearch="?connection=dados-fly&profile=default"
        resumeSession={resumeSession}
        routedSessionId="remote-1"
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(resumeSession).toHaveBeenCalledWith('remote-1', true, {
      connectionId: 'dados-fly',
      profile: 'default'
    })
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/remote-1?connection=dados-fly&profile=default')
  })

  it('re-resumes when the same session id switches route owners, while ignoring unrelated query churn', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: 'runtime-1' }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: 'shared-id' }
    const runtimeMap = new Map([['shared-id', 'runtime-1']])

    const { rerender } = render(
      <RouteResumeUrlHarness
        activeSessionId="runtime-1"
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/shared-id"
        locationSearch=""
        resumeSession={resumeSession}
        routedSessionId="shared-id"
        runtimeIdByStoredSessionIdRef={{ current: runtimeMap }}
        selectedStoredSessionId="shared-id"
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(resumeSession).not.toHaveBeenCalled()

    // Unrelated query params do not trigger spurious re-resumes.
    rerender(
      <RouteResumeUrlHarness
        activeSessionId="runtime-1"
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/shared-id"
        locationSearch="?e2e-route-churn=1"
        resumeSession={resumeSession}
        routedSessionId="shared-id"
        runtimeIdByStoredSessionIdRef={{ current: runtimeMap }}
        selectedStoredSessionId="shared-id"
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )
    expect(resumeSession).not.toHaveBeenCalled()

    // Switching the same id onto a remote owner triggers a fresh resume with that owner.
    rerender(
      <RouteResumeUrlHarness
        activeSessionId="runtime-1"
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/shared-id"
        locationSearch="?connection=mini&profile=research"
        resumeSession={resumeSession}
        routedSessionId="shared-id"
        runtimeIdByStoredSessionIdRef={{ current: runtimeMap }}
        selectedStoredSessionId="shared-id"
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )
    expect(resumeSession).toHaveBeenCalledTimes(1)
    expect(resumeSession).toHaveBeenCalledWith('shared-id', true, {
      connectionId: 'mini',
      profile: 'research'
    })
  })

  it('prefers a changed URL owner over a previously handled sessionResumeRequest for the same session id', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: 'runtime-work' }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: 'shared-id' }
    const runtimeMap = new Map([['shared-id', 'runtime-work']])
    const workOwner: SessionProfileRoute = { connectionId: 'local', profile: 'work' }
    const handledRequest = { ownerRoute: workOwner, sequence: 1, sessionId: 'shared-id' }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=work#/shared-id?profile=work')

    const { rerender } = render(
      <RouteResumeUrlHarness
        activeSessionId="runtime-work"
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/shared-id"
        locationSearch="?profile=work"
        resumeSession={resumeSession}
        routedSessionId="shared-id"
        runtimeIdByStoredSessionIdRef={{ current: runtimeMap }}
        selectedStoredSessionId="shared-id"
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        sessionResumeRequest={handledRequest}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(resumeSession).toHaveBeenCalledTimes(1)
    expect(resumeSession).toHaveBeenLastCalledWith('shared-id', true, workOwner)
    resumeSession.mockClear()

    // Hash changes to the same stored id on another owner while the handled request stays in store.
    window.history.replaceState(null, '', '/?profile=work#/shared-id?connection=mini&profile=research')
    rerender(
      <RouteResumeUrlHarness
        activeSessionId="runtime-work"
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/shared-id"
        locationSearch="?connection=mini&profile=research"
        resumeSession={resumeSession}
        routedSessionId="shared-id"
        runtimeIdByStoredSessionIdRef={{ current: runtimeMap }}
        selectedStoredSessionId="shared-id"
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        sessionResumeRequest={handledRequest}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(resumeSession).toHaveBeenCalledTimes(1)
    expect(resumeSession).toHaveBeenLastCalledWith('shared-id', true, {
      connectionId: 'mini',
      profile: 'research'
    })
    expect(window.location.search).toBe('')
  })

  it('adopts a remote hash draft owner on cold load, strips stale ?profile=, and preserves the hash route', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=work#/?connection=hosted&profile=Reviewer')

    render(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={false}
        gatewayState="open"
        locationPathname="/"
        locationSearch="?connection=hosted&profile=Reviewer"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=hosted&profile=Reviewer')
    expect(startFreshSessionDraft).toHaveBeenCalledWith({
      preserveProfileSwitch: true,
      preserveRoute: true,
      replaceRoute: true,
      rotateFreshDraftKey: false
    })
    expect(adoptRoutedNewChatOwner).toHaveBeenCalledWith({
      connectionId: 'hosted',
      profile: 'Reviewer'
    })
    expect(resumeSession).not.toHaveBeenCalled()
  })

  it('skips re-adopting when a live pick already activated the remote draft owner and updates when switching draft owners', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    isRoutedDraftOwnerActive.mockReturnValue(true)

    const { rerender } = render(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/"
        locationSearch=""
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    rerender(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/"
        locationSearch="?connection=hosted&profile=Reviewer"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(startFreshSessionDraft).not.toHaveBeenCalled()
    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()

    isRoutedDraftOwnerActive.mockReturnValue(false)
    rerender(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/"
        locationSearch="?connection=hosted&profile=ReviewerMain"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(adoptRoutedNewChatOwner).toHaveBeenCalledExactlyOnceWith({
      connectionId: 'hosted',
      profile: 'ReviewerMain'
    })
  })
})

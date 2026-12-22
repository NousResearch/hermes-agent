import { act, cleanup, render } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { beginPendingDraftPick, hasPendingDraftPick } from '@/store/draft-url-sync'
import { currentNewChatIntent } from '@/store/profile'
import type { SessionProfileRoute } from '@/store/session-request-router'

const adoptRoutedNewChatOwner = vi.hoisted(() => vi.fn((..._args: unknown[]) => undefined))
const isRoutedDraftOwnerActive = vi.hoisted(() => vi.fn((..._args: unknown[]) => false))
const isRoutedDraftSupersededByPick = vi.hoisted(() => vi.fn((..._args: unknown[]) => false))

vi.mock('@/app/session/routed-draft-owner', () => ({
  adoptRoutedNewChatOwner: (...args: unknown[]) => adoptRoutedNewChatOwner(...args),
  isRoutedDraftOwnerActive: (...args: unknown[]) => isRoutedDraftOwnerActive(...args),
  isRoutedDraftSupersededByPick: (...args: unknown[]) => isRoutedDraftSupersededByPick(...args)
}))

import { useRouteResume } from './use-route-resume'

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  markSelectionRestore: vi.fn()
}))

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
          revealWorkspace?: boolean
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
    isRoutedDraftSupersededByPick.mockReset().mockReturnValue(false)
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
      revealWorkspace: false,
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
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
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

  it('adopts outer ?profile= on browser Back traversal to a bare main Webapp draft, but not on programmatic navigation', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/#/?connection=hosted&profile=Reviewer')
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
        locationSearch="?connection=hosted&profile=Reviewer"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    // Programmatic navigate('/') while outer ?profile=work is present must not hijack an in-flight pick.
    isRoutedDraftOwnerActive.mockReturnValue(false)
    window.history.replaceState(null, '', '/?profile=work#/')
    rerender(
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
    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()

    // Browser Back/Forward (popstate) to /?profile=work#/ adopts local work.
    window.dispatchEvent(new PopStateEvent('popstate'))
    rerender(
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

    expect(adoptRoutedNewChatOwner).toHaveBeenCalledExactlyOnceWith({
      connectionId: 'local',
      profile: 'work'
    })
  })

  it('discards a Back-to-Settings popstate so a later programmatic New chat pick does not adopt stale outer ?profile=', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=work#/')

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

    // Browser Back lands on Settings (currentView !== 'chat').
    window.history.replaceState(null, '', '/?profile=work#/settings')
    window.dispatchEvent(new PopStateEvent('popstate'))
    rerender(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="settings"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/settings"
        locationSearch=""
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    // Subsequent programmatic New chat pick from Settings returns to `/` while outer `?profile=work` is still present.
    window.history.replaceState(null, '', '/?profile=work#/')
    rerender(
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

    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()
  })

  it('ignores draft-owner hashes and leaves routes unreplaced on native Electron and secondary pop-out windows', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }

    // Native Electron (no hermesDesktopHost=browser)
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/#/?connection=hosted&profile=Reviewer')

    const { unmount } = render(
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

    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()
    expect(startFreshSessionDraft).toHaveBeenCalledWith(expect.objectContaining({ preserveRoute: true }))
    expect(window.location.hash).toBe('#/?connection=hosted&profile=Reviewer')
    unmount()

    // Secondary pop-out window in Webapp
    startFreshSessionDraft.mockReset()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(
      null,
      '',
      '/?win=secondary&connectionId=other&profile=ops#/?connection=hosted&profile=Reviewer'
    )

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

    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()
    expect(startFreshSessionDraft).toHaveBeenCalledWith(expect.objectContaining({ preserveRoute: true }))
    expect(window.location.hash).toBe('#/?connection=hosted&profile=Reviewer')
  })

  it('skips gatewayBecameOpen adoption when a newer pick supersedes the preserved hash, but still adopts on browser popstate', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')

    const { rerender } = render(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="connecting"
        locationPathname="/"
        locationSearch="?connection=hosted-a&profile=alpha"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    isRoutedDraftSupersededByPick.mockReturnValue(true)
    rerender(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/"
        locationSearch="?connection=hosted-a&profile=alpha"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(adoptRoutedNewChatOwner).not.toHaveBeenCalled()

    // Explicit Back/Forward popstate traversal still adopts the history entry even if superseded before.
    act(() => {
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
    rerender(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="open"
        locationPathname="/"
        locationSearch="?connection=hosted-a&profile=alpha"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    expect(adoptRoutedNewChatOwner).toHaveBeenCalledExactlyOnceWith({
      connectionId: 'hosted-a',
      profile: 'alpha'
    })
  })

  it('revokes a pending draft pick on browser popstate to a non-draft route #/settings', () => {
    const resumeSession = vi.fn(async () => undefined)
    const startFreshSessionDraft = vi.fn()
    const activeSessionIdRef: MutableRefObject<null | string> = { current: null }
    const creatingSessionRef = { current: false }
    const selectedStoredSessionIdRef: MutableRefObject<null | string> = { current: null }
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')

    render(
      <RouteResumeUrlHarness
        activeSessionId={null}
        activeSessionIdRef={activeSessionIdRef}
        creatingSessionRef={creatingSessionRef}
        currentView="chat"
        freshDraftReady={true}
        gatewayState="connecting"
        locationPathname="/"
        locationSearch="?connection=hosted-a&profile=alpha"
        resumeSession={resumeSession}
        routedSessionId={null}
        runtimeIdByStoredSessionIdRef={{ current: new Map() }}
        selectedStoredSessionId={null}
        selectedStoredSessionIdRef={selectedStoredSessionIdRef}
        startFreshSessionDraft={startFreshSessionDraft}
      />
    )

    const intentBefore = currentNewChatIntent()
    beginPendingDraftPick(intentBefore)

    act(() => {
      window.history.replaceState(null, '', '/#/settings')
      window.dispatchEvent(new PopStateEvent('popstate'))
    })

    expect(currentNewChatIntent()).not.toBe(intentBefore)
    expect(hasPendingDraftPick(intentBefore)).toBe(false)
  })
})

import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { onComposerInsertRequest } from '@/app/chat/composer/focus'
import { registerTerminalContextMenu } from '@/app/right-sidebar/terminal/terminal-context-menu'
import { markSessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { activeConnectionScopeSuffix } from '@/lib/connection-scoped'
import {
  adoptNewSessionDraft,
  clearSessionDraft,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { $confirmRequest, runConfirm, settleConfirm } from '@/store/confirm'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $hydratingSecondaryConnections,
  clearSecondaryConnectionsHydrating,
  keepRoute,
  keptRouteOpened,
  secondaryRouteOpened
} from '@/store/gateway-kept-routes'
import { $hubInstalledOverride } from '@/store/hub-actions'
import { getLastFocusedChat } from '@/store/last-focused-chat'
import { $launchRestore } from '@/store/launch-restore'
import { requestMcpInstallFromDeepLink } from '@/store/mcp-deeplink-install'
import { requestPluginCatalogInstallFromDeepLink } from '@/store/plugin-catalog-install'
import { openPluginInstallRequest } from '@/store/plugin-install-request'
import {
  $messages,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoading,
  _resetLegacyDiscardForTests,
  _resetSessionOwnerHintsForTests,
  getSessionOwnerHint,
  requestSessionResume,
  setMessages,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import { $botChatSessionIds, dropSessionState, publishSessionState } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { hydrateSidebarSnapshot, saveSidebarSnapshot } from '@/store/sidebar-snapshot'
import { saveTranscriptTail } from '@/store/transcript-tail-cache'
import type * as WindowsStore from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../../../test/session-info'
import { sessionRoute } from '../../routes'

import { useDesktopIntegrations } from './use-desktop-integrations'
import { reopenLastChatBeforeRender } from './use-remembered-navigation'

// Mutable HUD-window flag so the restore tests can flip the window kind the
// hook believes it runs in. Default false keeps the pre-existing restore
// coverage exercising the real main-window path.
const { hudWindowMock, peerWindowMock } = vi.hoisted(() => ({
  hudWindowMock: vi.fn(() => false),
  peerWindowMock: vi.fn(() => false)
}))

const closeActiveTab = vi.hoisted(() => vi.fn(() => true))

vi.mock('@/app/chat/close-tab', () => ({ closeActiveTab }))

vi.mock('@/store/mcp-deeplink-install', () => ({
  requestMcpInstallFromDeepLink: vi.fn()
}))

vi.mock('@/store/plugin-catalog-install', () => ({
  requestPluginCatalogInstallFromDeepLink: vi.fn()
}))

vi.mock('@/store/plugin-install-request', () => ({
  openPluginInstallRequest: vi.fn()
}))

vi.mock('@/store/windows', async importOriginal => {
  const actual = await importOriginal<typeof WindowsStore>()

  return {
    ...actual,
    isHudWindow: () => hudWindowMock(),
    isPeerInstanceWindow: () => peerWindowMock()
  }
})

// Pure-jsdom localStorage (no nanostores persistence module needed — the
// production functions write directly to window.localStorage through the
// persistString/storedString helpers in @/lib/storage, which in jsdom resolves
// to the real localStorage global).
// We import the hook and drive it with explicit rx-stores/props to exercise the
// profile-ready gate, ownership validation, and legacy-key discard.

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

const session = (over: Partial<SessionInfo> = {}): SessionInfo => makeSessionInfo({ id: 'live', ...over })

describe('useDesktopIntegrations', () => {
  let navigate: ReturnType<typeof vi.fn<(...args: unknown[]) => void>>

  beforeEach(() => {
    window.localStorage.clear()
    _resetLegacyDiscardForTests()
    vi.mocked(requestMcpInstallFromDeepLink).mockClear()
    vi.mocked(requestPluginCatalogInstallFromDeepLink).mockClear()
    vi.mocked(openPluginInstallRequest).mockClear()
    navigate = vi.fn()
    // Every test starts as a main window; only the HUD describe flips this.
    hudWindowMock.mockReturnValue(false)
    peerWindowMock.mockReturnValue(false)
    // Isolated owner-hint state per test: persisted hints are global
    // module state that would otherwise leak between restore cases.
    _resetSessionOwnerHintsForTests({ storage: true })

    // Stub the desktop bridge so the hook's useEffect callbacks don't try to
    // reach real Electron IPC. The established desktop-test pattern assigns a
    // plain object to window.hermesDesktop rather than using vi.spyOn.
    desktopWindow.hermesDesktop = {
      setPreviewShortcutActive: vi.fn(),
      onOpenUpdatesRequested: vi.fn(),
      onFocusSession: vi.fn(),
      onNotificationAction: vi.fn(),
      onNotificationActivate: vi.fn(),
      onDeepLink: vi.fn(),
      signalDeepLinkReady: vi.fn(),
      onClosePreviewRequested: vi.fn(),
      onOpenFolderRequested: vi.fn(),
      // getSession() rides hermesDesktop.api; tests that exercise the
      // remembered-session resolution stub this per-test.
      api: vi.fn(async () => {
        throw new Error('no api stub for this test')
      })
    } as unknown as Window['hermesDesktop']
  })

  afterEach(() => {
    if (initialHermesDesktop) {
      desktopWindow.hermesDesktop = initialHermesDesktop
    }

    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  type RenderProps = {
    activeProfile: string
    creatingSessionRef?: { current: boolean }
    locationPathname: string
    profileReady: boolean
    resumeExhaustedSessionId: string | null
    resumeLastSession: boolean | null
    routedSessionId: string | null
    sessions: readonly SessionInfo[]
  }

  function render({
    activeProfile = 'default',
    creatingSessionRef,
    locationPathname = '/',
    profileReady = false,
    resumeExhaustedSessionId = null as string | null,
    // null = config record still loading (the hook takes undefined; null dodges the destructuring default).
    resumeLastSession = true as boolean | null,
    routedSessionId = null as string | null,
    sessions = [] as readonly SessionInfo[]
  }: Partial<RenderProps> = {}) {
    return renderHook<void, RenderProps>(
      ({
        activeProfile,
        creatingSessionRef,
        locationPathname,
        profileReady,
        resumeExhaustedSessionId,
        resumeLastSession,
        routedSessionId,
        sessions
      }) =>
        useDesktopIntegrations({
          activeProfile,
          chatOpen: false,
          creatingSessionRef,
          hasPreview: false,
          locationPathname,
          navigate,
          profileReady,
          refreshSessions: vi.fn(),
          resumeExhaustedSessionId,
          resumeLastSession: resumeLastSession ?? undefined,
          routedSessionId,
          runtimeIdByStoredSessionId: { current: new Map() },
          sessions
        }),
      {
        initialProps: {
          activeProfile,
          creatingSessionRef,
          locationPathname,
          profileReady,
          resumeExhaustedSessionId,
          resumeLastSession,
          routedSessionId,
          sessions
        }
      }
    )
  }

  it('claims a native Back swipe in global Settings only, including on the home', () => {
    const { href } = window.location
    let swipe!: (command: 'back' | 'forward') => boolean | void
    desktopWindow.hermesDesktop!.onPreviewNav = callback => {
      swipe = callback

      return vi.fn()
    }
    $shellChoice.set(true)
    const { unmount } = render()

    try {
      window.history.replaceState(null, '', '/#/settings?tab=billing')
      expect(swipe('back')).toBe(true)
      expect(swipe('forward')).toBe(false)
      window.history.replaceState(null, '', '/#/settings')
      expect(swipe('back')).toBe(true)
      expect(navigate).toHaveBeenCalledExactlyOnceWith('/settings', { replace: true })

      window.history.replaceState(null, '', '/#/settings?agentProfile=work')
      expect(swipe('back')).toBe(false)
      $shellChoice.set(false)
      window.history.replaceState(null, '', '/#/settings?tab=about')
      expect(swipe('back')).toBe(false)
    } finally {
      unmount()
      $shellChoice.set(null)
      window.history.replaceState(null, '', href)
    }
  })

  describe('what the launch shows while it reopens the last chat', () => {
    const remembered = [session({ id: 'last', profile: 'default' })]

    beforeEach(() => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'last')
      $launchRestore.set('pending')
      $sessionsLoading.set(true)
    })

    afterEach(() => $launchRestore.set('settled'))

    it('stays pending from connecting until the chat is on screen', () => {
      const props = { profileReady: true, resumeExhaustedSessionId: null, resumeLastSession: true, routedSessionId: null }
      const hook = render({ profileReady: false })
      hook.rerender({ ...props, activeProfile: 'default', locationPathname: '/', sessions: [] })
      expect($launchRestore.get()).toBe('pending')

      hook.rerender({ ...props, activeProfile: 'default', locationPathname: '/', sessions: remembered })
      expect(navigate).toHaveBeenCalledWith('/last', { replace: true })
      expect($launchRestore.get()).toBe('pending')

      hook.rerender({ ...props, activeProfile: 'default', locationPathname: '/last', sessions: remembered })
      expect($launchRestore.get()).toBe('settled')
    })

    it('gives way to the new chat when there is nothing to reopen', async () => {
      render({ profileReady: true, resumeLastSession: false, sessions: remembered })
      expect($launchRestore.get()).toBe('settled')

      // Every chat was deleted.
      $launchRestore.set('pending')
      render({ profileReady: true })
      expect($launchRestore.get()).toBe('pending')
      act(() => $sessionsLoading.set(false))
      expect($launchRestore.get()).toBe('settled')

      // The chat is not listed and looking it up fails.
      $launchRestore.set('pending')
      render({ profileReady: true, sessions: [session({ id: 'other', profile: 'default' })] })
      expect($launchRestore.get()).toBe('pending')
      await waitFor(() => expect($launchRestore.get()).toBe('settled'))
      expect(navigate).not.toHaveBeenCalled()
    })

    it('is declined by the first key or pointer press, even before connecting', () => {
      render({ profileReady: false })
      act(() => void window.dispatchEvent(new Event('pointerdown')))
      expect($launchRestore.get()).toBe('declined')
    })
  })

  describe('reopening the last chat before the first render', () => {
    const last = [session({ id: 'last', profile: 'default' })]

    const firstRoute = (remembered: string, localProfile: null | string = 'default') => {
      window.history.replaceState(null, '', '/#/')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', remembered)
      Object.assign(desktopWindow.hermesDesktop!, { localProfile })
      reopenLastChatBeforeRender()

      return window.location.hash
    }

    beforeEach(() => {
      window.localStorage.setItem('hermes-desktop-resume-last-session-v1:default', '1')
      saveSidebarSnapshot('kept', last)
      hydrateSidebarSnapshot('kept')
      saveTranscriptTail('last', [{ id: 'm1', parts: [], role: 'user' }], 'default')
    })

    afterEach(() => {
      setSessions([])
      setMessages([])
      setSelectedStoredSessionId(null)
      window.history.replaceState(null, '', '/#/')
    })

    it('opens the window on it, with its saved copy, and does not reopen it once the user left', () => {
      expect(firstRoute('last')).toBe('#/last')
      expect($messages.get().map(message => message.id)).toEqual(['m1'])
      expect($launchRestore.get()).toBe('settled')

      const hook = render({ locationPathname: '/last', routedSessionId: 'last', sessions: $sessions.get() })
      act(() => void window.dispatchEvent(new Event('pointerdown')))
      hook.rerender({
        activeProfile: 'default', locationPathname: '/', profileReady: true, resumeExhaustedSessionId: null,
        resumeLastSession: true, routedSessionId: null, sessions: last
      })
      expect(navigate).not.toHaveBeenCalled()
    })

    it('carries no draft of a new chat into it', () => {
      stashSessionDraft(null, 'an older idea', [])
      firstRoute('last')
      expect(adoptNewSessionDraft('last')).toBe(false)
    })

    it('leaves to the live list whatever the kept one cannot settle', () => {
      expect(firstRoute('unlisted')).toBe('#/')
      expect(firstRoute('last', null)).toBe('#/')

      window.localStorage.setItem('hermes-desktop-resume-last-session-v1:default', '0')
      expect(firstRoute('last')).toBe('#/')
      window.localStorage.removeItem('hermes-desktop-resume-last-session-v1:default')
      expect(firstRoute('last')).toBe('#/')

      setSessions(last)
      window.localStorage.setItem('hermes-desktop-resume-last-session-v1:default', '1')
      expect(firstRoute('last')).toBe('#/')
      expect($selectedStoredSessionId.get()).toBeNull()
    })
  })

  describe('profile-ready gate', () => {
    it('does NOT restore before profileReady is true', () => {
      // Set remembered state, but profileReady=false.
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')

      render({ profileReady: false })

      // no navigation should have occurred
      expect(navigate).not.toHaveBeenCalled()
    })

    it('restores on profileReady when remembered route exists and owns the session', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')

      const sessions = [session({ id: 'remembered-session', profile: 'default' })]

      render({ profileReady: true, sessions })

      expect(navigate).toHaveBeenCalledWith('/remembered-session', { replace: true })
    })

    it('restores remembered session id when no remembered route exists', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')

      const sessions = [session({ id: 'remembered-session', profile: 'default' })]

      render({ profileReady: true, sessions })

      // sessionRoute('remembered-session') = '/remembered-session'
      expect(navigate).toHaveBeenCalledWith('/remembered-session', { replace: true })
    })

    it('opens again on the new chat left with an unsent message, also one typed while the gateway was away', () => {
      const sessions = [session({ id: 'prior', profile: 'default' })]
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/prior')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'prior')

      // The gateway never answered: the user typed in the new chat and could not send.
      const offline = render({ profileReady: false })
      act(() => void window.dispatchEvent(new Event('pointerdown')))
      stashSessionDraft(null, 'unsent text', [])
      offline.unmount()

      const reopened = render({ profileReady: true, sessions })
      expect(navigate).not.toHaveBeenCalled()
      expect(takeSessionDraft(null).text).toBe('unsent text')
      reopened.unmount()

      // Nothing unsent left there: the last chat reopens as before.
      clearSessionDraft(null)
      render({ profileReady: true, sessions })
      expect(navigate).toHaveBeenCalledWith('/prior', { replace: true })
    })

    it('skips cold-start remembered-session restore on main Webapp when the hash targets an explicit new-chat draft owner', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')
      window.document.documentElement.dataset.hermesDesktopHost = 'browser'
      window.history.replaceState(null, '', '/#/?connection=hosted&profile=Reviewer')

      try {
        render({ profileReady: true, sessions: [session({ id: 'remembered-session', profile: 'default' })] })
        expect(navigate).not.toHaveBeenCalled()
      } finally {
        delete window.document.documentElement.dataset.hermesDesktopHost
        window.history.replaceState(null, '', '/#/')
      }
    })

    it("never hands a new chat's unsent message to the chat it reopens (#179080)", () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      // Left in the new chat before the user moved on to the remembered one.
      stashSessionDraft(null, 'for the new chat', [])

      render({ profileReady: true, sessions: [session({ id: 'remembered-session', profile: 'default' })] })

      expect(navigate).toHaveBeenCalledWith('/remembered-session', { replace: true })
      expect(adoptNewSessionDraft('remembered-session')).toBe(false)
      expect(takeSessionDraft(null).text).toBe('for the new chat')
      clearSessionDraft(null)
    })

    it('waits for sessions before validating a remembered session route', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')

      const result = render({ profileReady: true, sessions: [] })

      expect(navigate).not.toHaveBeenCalled()
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBe('/remembered-session')

      result.rerender({
        activeProfile: 'default',
        creatingSessionRef: { current: false },
        locationPathname: '/',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions: [session({ id: 'remembered-session', profile: 'default' })]
      })

      expect(navigate).toHaveBeenCalledWith('/remembered-session', { replace: true })
    })

    it('does not hijack an in-flight new-session create when profileReady arrives mid-submit', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')
      const creatingSessionRef = { current: false }
      const sessions = [session({ id: 'remembered-session', profile: 'default' })]

      const result = render({ creatingSessionRef, profileReady: false, sessions })

      // User submits on `/` before boot publishes renderer.ready.
      creatingSessionRef.current = true
      result.rerender({
        activeProfile: 'default',
        creatingSessionRef,
        locationPathname: '/',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions
      })

      expect(navigate).not.toHaveBeenCalled()

      // Even after session.create finishes, the cold-start latch stays closed. A new list
      // identity re-runs the effect, as a session refresh would.
      creatingSessionRef.current = false
      result.rerender({
        activeProfile: 'default',
        creatingSessionRef,
        locationPathname: '/',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions: [...sessions]
      })

      expect(navigate).not.toHaveBeenCalled()
    })

    it('still remembers an open session route when the latch closes during a create', () => {
      render({
        creatingSessionRef: { current: true },
        locationPathname: '/deep-session',
        profileReady: true,
        routedSessionId: 'deep-session',
        sessions: [session({ id: 'deep-session', profile: 'default' })]
      })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('deep-session')
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBe('/deep-session')
    })

    describe('late by-id remembered-session lookup', () => {
      // A remembered delegate child is unlisted, so restore resolves it by id to
      // its listed parent: the late lookup reaches the restore branch instead of
      // clearing an id the list never had.
      const sessions = [
        session({ id: 'parent-session', profile: 'default' }),
        session({ id: 'other-session', profile: 'default' })
      ]

      const deferLookup = () => {
        let resolveLookup!: (value: unknown) => void

        vi.mocked(desktopWindow.hermesDesktop!.api as ReturnType<typeof vi.fn>).mockImplementationOnce(
          () =>
            new Promise(resolve => {
              resolveLookup = resolve
            })
        )

        // A macrotask turn drains the whole by-id promise chain, whichever branch it takes.
        return () =>
          act(async () => {
            resolveLookup(
              session({
                id: 'delegate-child',
                parent_session_id: 'parent-session',
                profile: 'default',
                source: 'subagent'
              })
            )
            await new Promise(resolve => setTimeout(resolve, 0))
          })
      }

      beforeEach(() => {
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'delegate-child')
      })

      // The per-test reset leaves the URL alone, and later restore tests read the live hash.
      afterEach(() => {
        window.history.replaceState(null, '', '/')
      })

      it('does not hijack a create that started while the lookup was in flight', async () => {
        const settleLookup = deferLookup()
        const creatingSessionRef = { current: false }

        render({ creatingSessionRef, profileReady: true, sessions })
        creatingSessionRef.current = true
        await settleLookup()

        expect(navigate).not.toHaveBeenCalled()
      })

      it('does not hijack a route the user opened while the lookup was in flight', async () => {
        const settleLookup = deferLookup()
        const result = render({ creatingSessionRef: { current: false }, profileReady: true, sessions })

        result.rerender({
          activeProfile: 'default',
          creatingSessionRef: { current: false },
          locationPathname: '/other-session',
          profileReady: true,
          resumeExhaustedSessionId: null,
          resumeLastSession: true,
          routedSessionId: 'other-session',
          sessions
        })
        await settleLookup()

        expect(navigate).not.toHaveBeenCalled()
      })

      it('restores like the listed path when the user left `/` only before the lookup started', async () => {
        const settleLookup = deferLookup()
        const result = render({
          creatingSessionRef: { current: false },
          locationPathname: '/other-session',
          routedSessionId: 'other-session',
          sessions
        })
        const onFreshChat: RenderProps = {
          activeProfile: 'default',
          creatingSessionRef: { current: false },
          locationPathname: '/',
          profileReady: false,
          resumeExhaustedSessionId: null,
          resumeLastSession: true,
          routedSessionId: null,
          sessions
        }

        // Booted on a deep link, back on the fresh chat before boot publishes renderer.ready.
        result.rerender(onFreshChat)
        result.rerender({ ...onFreshChat, profileReady: true })
        await settleLookup()

        expect(navigate).toHaveBeenCalledWith('/parent-session', { replace: true })
      })

      it('does not hijack a route a direct hash write opened before the route effect ran', async () => {
        const settleLookup = deferLookup()

        render({ creatingSessionRef: { current: false }, profileReady: true, sessions })
        // Tour steps and settings deep links assign location.hash; HashRouter re-renders this
        // hook only on the next event, so the lookup can settle while the props still say `/`.
        window.location.hash = '#/other-session'
        await settleLookup()

        expect(navigate).not.toHaveBeenCalled()
      })
    })
  })

  describe('peer instance windows (#74948)', () => {
    it("does not restore the primary window's remembered session into a peer window", () => {
      // Ctrl+Shift+N opens a peer that shares the profile's remembered
      // navigation (the primary window writes it continuously), but the peer
      // must boot into its own blank fresh-draft chat, not the session the
      // primary window has open.
      peerWindowMock.mockReturnValue(true)
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')

      render({ profileReady: true, sessions: [session({ id: 'remembered-session', profile: 'default' })] })

      expect(navigate).not.toHaveBeenCalled()
      // The remembered values stay intact for the primary window's next boot.
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBe('/remembered-session')
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('remembered-session')
    })
  })

  describe('display.resume_last_session', () => {
    it('stays on the fresh chat when the setting is off, and keeps remembering the open chat', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')

      const sessions = [session({ id: 'remembered-session', profile: 'default' })]
      const result = render({ profileReady: true, resumeLastSession: false, sessions })

      expect(navigate).not.toHaveBeenCalled()

      // The user opens another chat: it is still remembered for the next launch
      // (and for notifications), so flipping the switch back on resumes it.
      result.rerender({
        activeProfile: 'default',
        locationPathname: '/other-session',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: false,
        routedSessionId: 'other-session',
        sessions: [...sessions, session({ id: 'other-session', profile: 'default' })]
      })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('other-session')
    })

    it('holds the restore until the config record answers, then restores when on', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')

      const sessions = [session({ id: 'remembered-session', profile: 'default' })]
      const result = render({ profileReady: true, resumeLastSession: null, sessions })

      expect(navigate).not.toHaveBeenCalled()

      result.rerender({
        activeProfile: 'default',
        locationPathname: '/',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions
      })

      expect(navigate).toHaveBeenCalledWith('/remembered-session', { replace: true })
    })
  })

  const stubGetSession = (row: Partial<SessionInfo>) => {
    vi.mocked(desktopWindow.hermesDesktop!.api as ReturnType<typeof vi.fn>).mockImplementation(
      async (request: { path?: string }) => {
        if (request.path?.startsWith('/api/sessions/')) {
          return session({ profile: 'default', ...row })
        }

        throw new Error(`unexpected api call: ${request.path}`)
      }
    )
  }

  describe('hidden Bot Chat navigation', () => {
    const id = 'bot-chat'
    const owner = { connectionId: 'local', profile: 'default' }
    const routeKey = 'hermes.desktop.lastRoute.profile.default'
    const idKey = 'hermes.desktop.lastSessionId.profile.default'
    const bot = session({ id, title: 'Bot Chat', hidden: true, profile: 'default' })

    beforeEach(() => {
      $botChatSessionIds.set(new Set([id]))
      setSessionOwnerHint(id, owner)
    })

    afterEach(() => {
      $botChatSessionIds.set(new Set())
    })

    it('remembers a hidden chat and reopens it when the sidebar is empty', async () => {
      stubGetSession(bot)
      const open = render({ profileReady: true, locationPathname: '/' + id, routedSessionId: id })

      await waitFor(() => expect(window.localStorage.getItem(idKey)).toBe(id))
      expect(window.localStorage.getItem(routeKey)).toBe('/' + id)
      expect(getLastFocusedChat()).toEqual({ id, owner })
      open.unmount()
      _resetSessionOwnerHintsForTests({ storage: true })
      navigate.mockClear()

      render({ profileReady: true })

      await waitFor(() => expect(navigate).toHaveBeenCalledWith('/' + id, { replace: true }))
      expect(getSessionOwnerHint(id)).toMatchObject(owner)
    })

    it('checks the remembered owner even when another connection lists the same id', async () => {
      window.localStorage.setItem(idKey, id)
      const api = vi.mocked(desktopWindow.hermesDesktop!.api as ReturnType<typeof vi.fn>)
      api.mockResolvedValue(bot)
      render({ profileReady: true, sessions: [session({ id, profile: 'default', connection_id: 'peer' })] })

      await waitFor(() => expect(navigate).toHaveBeenCalledWith('/' + id, { replace: true }))
      expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', profile: 'default' }))
      expect(getSessionOwnerHint(id)).toMatchObject(owner)
    })

    it.each([
      { archived: true },
      { hidden: false },
      { profile: 'work' },
      { connection_id: 'peer' },
      { id: 'bot-chat-longer' },
      { source: 'subagent' }
    ])('rejects a stale Bot Chat marker for %o', async override => {
      window.localStorage.setItem(routeKey, '/' + id)
      stubGetSession({ ...bot, ...override })
      render({ profileReady: true, sessions: [session({ id: 'other', profile: 'default' })] })

      await waitFor(() => expect(window.localStorage.getItem(routeKey)).not.toBe('/' + id))
      expect(navigate).not.toHaveBeenCalled()
    })

    it('does not fall back to a same-id peer after a rejected lookup', async () => {
      window.localStorage.setItem(idKey, id)
      stubGetSession({ ...bot, archived: true })
      render({ profileReady: true, sessions: [session({ id, profile: 'default', connection_id: 'peer' })] })

      await waitFor(() => expect(window.localStorage.getItem(idKey)).toBeNull())
      expect(navigate).not.toHaveBeenCalled()
    })

    it('reopens a Bot Chat whose title was numbered when it was compacted', async () => {
      window.localStorage.setItem(idKey, id)
      stubGetSession({ ...bot, title: 'Bot Chat #2' })
      render({ profileReady: true, sessions: [] })

      await waitFor(() => expect(navigate).toHaveBeenCalledWith('/' + id, { replace: true }))
    })

    it('leaves the saved chat intact when the owner is offline', async () => {
      window.localStorage.setItem(idKey, id)
      const api = vi.mocked(desktopWindow.hermesDesktop!.api as ReturnType<typeof vi.fn>)
      api.mockRejectedValue(new Error('disconnected'))
      render({ profileReady: true, sessions: [session({ id: 'other' })] })

      await act(async () => {
        await Promise.resolve()
      })
      expect(api).toHaveBeenCalledTimes(1)
      expect(window.localStorage.getItem(idKey)).toBe(id)
      expect(navigate).not.toHaveBeenCalled()
    })

    it('does not wait on a previous Bot Chat when a page should reopen', () => {
      window.localStorage.setItem(idKey, id)
      window.localStorage.setItem(routeKey, '/capabilities')
      render({ profileReady: true })
      expect(navigate).toHaveBeenCalledWith('/capabilities', { replace: true })
      expect(desktopWindow.hermesDesktop!.api).not.toHaveBeenCalled()
    })

    it('skips the lookup when resume is switched off', () => {
      window.localStorage.setItem(idKey, id)
      render({ profileReady: true, resumeLastSession: false })
      expect(desktopWindow.hermesDesktop!.api).not.toHaveBeenCalled()
      expect(navigate).not.toHaveBeenCalled()
    })

    it('keeps the listed fast path for a side chat', () => {
      window.localStorage.setItem(idKey, id)
      render({ profileReady: true, sessions: [session({ id, profile: 'default', connection_id: 'local' })] })
      expect(desktopWindow.hermesDesktop!.api).not.toHaveBeenCalled()
      expect(navigate).toHaveBeenCalledWith('/' + id, { replace: true })
    })

    it('does not displace typing while the owner lookup is pending', async () => {
      window.localStorage.setItem(idKey, id)
      const api = vi.mocked(desktopWindow.hermesDesktop!.api as ReturnType<typeof vi.fn>)
      const lookup = Promise.withResolvers<SessionInfo>()
      api.mockReturnValue(lookup.promise)
      render({ profileReady: true })
      expect(api).toHaveBeenCalled()
      act(() => {
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' }))
      })
      await act(async () => {
        lookup.resolve(bot)
      })
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  describe('delegate subagent sessions', () => {
    it('repairs a remembered delegate child to its parent on restore', async () => {
      // Written by an older build (or a list slice that served the child).
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'delegate-child')
      stubGetSession({ id: 'delegate-child', parent_session_id: 'parent-session', source: 'subagent' })

      const sessions = [session({ id: 'parent-session', profile: 'default' })]

      render({ profileReady: true, sessions })

      await waitFor(() => expect(navigate).toHaveBeenCalledWith('/parent-session', { replace: true }))
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('parent-session')
    })

    // Pins the reachability contract of the by-id resolve branch: the
    // `sessionBelongsToProfile(sessions, remembered, activeProfile)` gate
    // above the repair uses the SAME `sessions` array and the SAME
    // `sessionMatchesStoredId` predicate as `rowFor`, so whenever
    // `repairOwnerHintsForRestore(remembered)` runs, `rowFor(remembered)`
    // finds the row — an id absent from the list is cleared before the
    // repair, it never reaches it (evidence for the #97809 review reply).
    it('clears an unlisted remembered id instead of restoring it', async () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'unlisted-session')
      stubGetSession({ connection_id: 'ssh-proxmox', id: 'unlisted-session', profile: 'default' })
      setSessionOwnerHint('unlisted-session', { connectionId: 'ssh-proxmox', profile: 'default' })

      render({ profileReady: true, sessions: [session({ id: 'other-session', profile: 'default' })] })

      await waitFor(() =>
        expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBeNull()
      )
      expect(navigate).not.toHaveBeenCalledWith('/unlisted-session', { replace: true })
    })

    it('drops a legacy local owner hint when auto-restoring an untagged delegate parent (#97809)', async () => {
      // The delegate child resolves to its parent, and the parent row (listed,
      // untagged) is what the repair consults: an explicit `local` hint is
      // stale, exactly as on the click path.
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'delegate-child')
      stubGetSession({ id: 'delegate-child', parent_session_id: 'parent-session', source: 'subagent' })
      setSessionOwnerHint('parent-session', { connectionId: 'local', profile: 'default' })

      render({ profileReady: true, sessions: [session({ id: 'parent-session', profile: 'default' })] })

      await waitFor(() => expect(navigate).toHaveBeenCalledWith('/parent-session', { replace: true }))
      expect(getSessionOwnerHint('parent-session')).toBeUndefined()
    })

    it('remembers the parent, never the delegate child, when routed to one', () => {
      // A messaging slice can serve the child row, so list membership alone
      // must not make it rememberable.
      const sessions = [
        session({ id: 'delegate-child', parent_session_id: 'parent-session', profile: 'default', source: 'subagent' })
      ]

      render({ locationPathname: '/delegate-child', profileReady: true, routedSessionId: 'delegate-child', sessions })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('parent-session')
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBe('/parent-session')
    })

    it('keeps remembering a /branch child: source, not parenthood, is the discriminator', () => {
      const sessions = [
        session({ id: 'branch-child', parent_session_id: 'parent-session', profile: 'default', source: 'tui' })
      ]

      render({ locationPathname: '/branch-child', profileReady: true, routedSessionId: 'branch-child', sessions })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('branch-child')
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBe('/branch-child')
    })
  })

  describe('resume-exhausted write barrier (#98467)', () => {
    it('does not re-persist an exhausted session on a session-list refresh', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/exhausted-session')
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'exhausted-session')

      const sessions = [session({ id: 'exhausted-session', profile: 'default' })]

      const result = render({ profileReady: true, sessions })

      // The cleanup effect drops the remembered exhausted session...
      result.rerender({
        activeProfile: 'default',
        locationPathname: '/exhausted-session',
        profileReady: true,
        resumeExhaustedSessionId: 'exhausted-session',
        resumeLastSession: true,
        routedSessionId: 'exhausted-session',
        sessions
      })

      // ...and a routine session-list refresh (same sessions, ordinary re-render)
      // must not write the dead id back into remembered navigation.
      result.rerender({
        activeProfile: 'default',
        locationPathname: '/exhausted-session',
        profileReady: true,
        resumeExhaustedSessionId: 'exhausted-session',
        resumeLastSession: true,
        routedSessionId: 'exhausted-session',
        sessions: [...sessions, session({ id: 'other-session', profile: 'default' })]
      })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBeNull()
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBeNull()
    })
  })

  describe('ownership validation', () => {
    it('refuses to restore a session id owned by another profile', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'ai-session')
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/ai-session')

      const sessions = [session({ id: 'ai-session', profile: 'ai-engineer' })]

      render({ activeProfile: 'default', profileReady: true, sessions })

      // Both route and fallback session id are owned by another profile.
      expect(navigate).not.toHaveBeenCalled()
    })

    it('drops a legacy local owner hint when auto-restoring an untagged row (#97809)', () => {
      // Older builds persisted a `local` hint for a session whose row carries
      // no connection tag (the legacy primary-SSH path). At click time
      // openStoredSession clears it; the boot auto-restore must too, or the
      // pathname-driven resume routes a remote session to the Mac backend.
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'ssh-session')
      setSessionOwnerHint('ssh-session', { connectionId: 'local', profile: 'default' })

      const sessions = [session({ id: 'ssh-session', profile: 'default' })]

      render({ activeProfile: 'default', profileReady: true, sessions })

      expect(navigate).toHaveBeenCalledWith('/ssh-session', { replace: true })
      expect(getSessionOwnerHint('ssh-session')).toBeUndefined()
    })
  })

  describe('two profiles with distinct sessions', () => {
    it('restores profile A session when profile A is active', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.coder', '/coder-session')

      const sessions = [
        session({ id: 'coder-session', profile: 'coder' }),
        session({ id: 'ops-session', profile: 'ops' })
      ]

      render({ activeProfile: 'coder', profileReady: true, sessions })

      expect(navigate).toHaveBeenCalledWith('/coder-session', { replace: true })
    })

    it('does NOT bleed profile A session into profile B', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.coder', '/coder-session')

      const sessions = [session({ id: 'coder-session', profile: 'coder' })]

      // ops profile is active but has no own remembered route
      render({
        activeProfile: 'ops',
        profileReady: true,
        sessions
      })

      // No navigation — coder's remembered route doesn't belong to ops.
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  describe('HUD window (win=hud)', () => {
    beforeEach(() => {
      hudWindowMock.mockReturnValue(true)
    })

    it('does NOT restore remembered navigation on a blank new-chat route', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'remembered-session')
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/remembered-session')

      render({ profileReady: true, sessions: [session({ id: 'remembered-session', profile: 'default' })] })

      // The HUD is a fresh full renderer booting at the default route, but its
      // destination was chosen explicitly by hudTargetSessionId() at open time
      // — remembered-navigation restore must not hijack it to the last session.
      expect(navigate).not.toHaveBeenCalled()
    })

    it('does NOT write remembered navigation while showing a session', () => {
      render({
        profileReady: true,
        routedSessionId: 'live',
        sessions: [session({ id: 'live', profile: 'default' })]
      })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBeNull()
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBeNull()
    })
  })

  describe('legacy key behavior', () => {
    it('discards legacy global keys on read and does NOT restore from them', () => {
      // Simulate a pre-per-profile install.
      window.localStorage.setItem('hermes.desktop.lastSessionId', 'legacy-session')
      window.localStorage.setItem('hermes.desktop.lastRoute', '/session/legacy-session')

      // Profile contexts without matching sessions.
      const sessions = [session({ id: 'legacy-session', profile: 'default' })]

      render({ profileReady: true, sessions })

      // Legacy keys must be discarded.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId')).toBeNull()
      expect(window.localStorage.getItem('hermes.desktop.lastRoute')).toBeNull()

      // And no navigation should happen (the per-profile keys were empty).
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  describe('the last chat on screen, whichever agent owns it (#167578)', () => {
    const workChat = () => session({ connection_id: 'local', id: 'work-chat', profile: 'work' })
    const defaultChat = () => session({ connection_id: 'local', id: 'default-chat', profile: 'default' })
    const focusedKey = () => `hermes.desktop.lastFocusedChat${activeConnectionScopeSuffix()}`

    it('remembers a newly sent chat when the user quits before startup reads settle', () => {
      const id = 'first-send-during-boot'
      const row = session({ connection_id: 'remote', id, profile: 'default' })
      const view = render()
      act(() => {
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }))
      })
      markSessionCreatedThisRun(id)
      setSessionOwnerHint(id, { connectionId: 'remote', profile: 'default' })
      const route = {
        activeProfile: 'default',
        locationPathname: sessionRoute(id),
        profileReady: false,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: id
      }

      // A same-id row from a different gateway must not become the launch target.
      view.rerender({ ...route, sessions: [{ ...row, connection_id: 'other' }] })
      expect(window.localStorage.getItem(focusedKey())).toBeNull()
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBeNull()
      view.rerender({ ...route, sessions: [row] })
      expect(navigate).not.toHaveBeenCalled()
      view.unmount()

      _resetSessionOwnerHintsForTests()
      render({ profileReady: true, sessions: [row] })
      expect(navigate).toHaveBeenCalledWith(sessionRoute(id), { replace: true })
      expect(getSessionOwnerHint(id)).toMatchObject({ connectionId: 'remote', profile: 'default' })
    })

    it("reopens another agent's chat through that agent's route after a relaunch", () => {
      const sessions = [defaultChat(), workChat()]
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

      // The window runs on default and shows a chat the work agent owns.
      const open = render({
        activeProfile: 'default',
        locationPathname: '/work-chat',
        profileReady: true,
        routedSessionId: 'work-chat',
        sessions
      })

      open.unmount()
      _resetSessionOwnerHintsForTests()
      navigate.mockClear()

      render({ activeProfile: 'default', profileReady: true, sessions })

      expect(navigate).toHaveBeenCalledWith('/work-chat', { replace: true })
      expect(getSessionOwnerHint('work-chat')).toMatchObject({ connectionId: 'local', profile: 'work' })
    })

    it.each([
      ['the chat was deleted', { id: 'gone-chat', owner: { connectionId: 'local', profile: 'work' } }],
      ['its agent no longer exists', { id: 'work-chat', owner: { connectionId: 'local', profile: 'ghost' } }],
      ['the entry names the wrong owner', { id: 'work-chat', owner: { connectionId: 'local', profile: 'default' } }],
      ['the entry is an ownerless id', 'work-chat']
    ])("falls back to the startup agent's own chat when %s", (_case, stored) => {
      vi.useFakeTimers()
      window.localStorage.setItem(focusedKey(), JSON.stringify(stored))
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

      render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat(), workChat()] })
      // An owner that never lists (the gone agent) is given up on after the bounded wait.
      act(() => {
        vi.advanceTimersByTime(10_000)
      })
      vi.useRealTimers()

      expect(navigate).toHaveBeenCalledTimes(1)
      expect(navigate).toHaveBeenCalledWith('/default-chat', { replace: true })
      expect(window.localStorage.getItem(focusedKey())).toBeNull()
    })

    it("waits for a slower owner's chats instead of treating its chat as deleted", () => {
      const remoteChat = session({ connection_id: 'remote-1', id: 'remote-chat', profile: 'work' })
      window.localStorage.setItem(
        focusedKey(),
        JSON.stringify({ id: 'remote-chat', owner: { connectionId: 'remote-1', profile: 'work' } })
      )
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

      // The startup agent's list answers first.
      const view = render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat()] })

      expect(navigate).not.toHaveBeenCalled()

      view.rerender({
        activeProfile: 'default',
        locationPathname: '/',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions: [defaultChat(), remoteChat]
      })

      expect(navigate).toHaveBeenCalledTimes(1)
      expect(navigate).toHaveBeenCalledWith('/remote-chat', { replace: true })
      expect(getSessionOwnerHint('remote-chat')).toMatchObject({ connectionId: 'remote-1', profile: 'work' })
    })

    describe('user input ends every pending restore', () => {
      it("keeps the user's fresh chat when they type while the remembered owner is awaited", () => {
        vi.useFakeTimers()
        window.localStorage.setItem(
          focusedKey(),
          JSON.stringify({ id: 'work-chat', owner: { connectionId: 'local', profile: 'ghost' } })
        )
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat(), workChat()] })
        act(() => {
          window.dispatchEvent(new KeyboardEvent('keydown', { key: 't' }))
        })
        act(() => {
          vi.advanceTimersByTime(10_000)
        })
        vi.useRealTimers()

        expect(navigate).not.toHaveBeenCalled()
      })

      it('does not restore once the user clicked before the session list answered', () => {
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        const view = render({ activeProfile: 'default', profileReady: true, sessions: [] })

        act(() => {
          window.dispatchEvent(new Event('pointerdown'))
        })
        view.rerender({
          activeProfile: 'default',
          locationPathname: '/',
          profileReady: true,
          resumeExhaustedSessionId: null,
          resumeLastSession: true,
          routedSessionId: null,
          sessions: [defaultChat()]
        })

        expect(navigate).not.toHaveBeenCalled()
      })

      it('counts input made while the backend was still connecting', () => {
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        const view = render({ activeProfile: 'default', profileReady: false, sessions: [] })

        // The composer is already on screen while boot connects; the user clicks into it.
        act(() => {
          window.dispatchEvent(new Event('pointerdown'))
        })
        view.rerender({
          activeProfile: 'default',
          locationPathname: '/',
          profileReady: true,
          resumeExhaustedSessionId: null,
          resumeLastSession: true,
          routedSessionId: null,
          sessions: [defaultChat()]
        })

        expect(navigate).not.toHaveBeenCalled()
      })

      it('still restores after a bare modifier press', () => {
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        const view = render({ activeProfile: 'default', profileReady: true, sessions: [] })

        act(() => {
          window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Meta' }))
        })
        view.rerender({
          activeProfile: 'default',
          locationPathname: '/',
          profileReady: true,
          resumeExhaustedSessionId: null,
          resumeLastSession: true,
          routedSessionId: null,
          sessions: [defaultChat()]
        })

        expect(navigate).toHaveBeenCalledWith('/default-chat', { replace: true })
      })
    })

    it("restores only its own agent's chats in a window launched with ?profile=", () => {
      const previous = window.location.href
      window.history.replaceState(null, '', '/?profile=default')

      try {
        window.localStorage.setItem(
          focusedKey(),
          JSON.stringify({ id: 'work-chat', owner: { connectionId: 'local', profile: 'work' } })
        )
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat(), workChat()] })

        expect(navigate).toHaveBeenCalledTimes(1)
        expect(navigate).toHaveBeenCalledWith('/default-chat', { replace: true })
        // Another window's last chat stays remembered for that window.
        expect(window.localStorage.getItem(focusedKey())).toContain('work-chat')
      } finally {
        window.history.replaceState(null, '', previous)
      }
    })

    it("does not hold a ?profile= window's own restore for another agent's unlisted chat", () => {
      const previous = window.location.href
      window.history.replaceState(null, '', '/?profile=default')

      try {
        window.localStorage.setItem(
          focusedKey(),
          JSON.stringify({ id: 'remote-chat', owner: { connectionId: 'remote-1', profile: 'work' } })
        )
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        // No timers advanced: the restore must not wait on the other agent's owner.
        render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat()] })

        expect(navigate).toHaveBeenCalledWith('/default-chat', { replace: true })
      } finally {
        window.history.replaceState(null, '', previous)
      }
    })

    it('skips a same-named agent on another connection in a window launched for one connection', () => {
      const previous = window.location.href
      window.history.replaceState(null, '', '/?profile=default&connectionId=remote-a')

      try {
        const otherConnectionChat = session({ connection_id: 'remote-b', id: 'remote-b-chat', profile: 'default' })
        window.localStorage.setItem(
          focusedKey(),
          JSON.stringify({ id: 'remote-b-chat', owner: { connectionId: 'remote-b', profile: 'default' } })
        )
        window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'default-chat')

        render({ activeProfile: 'default', profileReady: true, sessions: [defaultChat(), otherConnectionChat] })

        expect(navigate).toHaveBeenCalledTimes(1)
        expect(navigate).toHaveBeenCalledWith('/default-chat', { replace: true })
      } finally {
        window.history.replaceState(null, '', previous)
      }
    })

    it('remembers which of two same-id chats was opened last', () => {
      const twins = [
        session({ connection_id: 'local', id: 'twin', profile: 'default' }),
        session({ connection_id: 'local', id: 'twin', profile: 'work' })
      ]
      // Both twins were opened this run, so both carry a hint; the work one was opened last.
      setSessionOwnerHint('twin', { connectionId: 'local', profile: 'default' })
      setSessionOwnerHint('twin', { connectionId: 'local', profile: 'work' })
      requestSessionResume('twin', { connectionId: 'local', profile: 'work' })

      const open = render({
        activeProfile: 'default',
        locationPathname: '/twin',
        profileReady: true,
        routedSessionId: 'twin',
        sessions: twins
      })

      open.unmount()
      _resetSessionOwnerHintsForTests()
      navigate.mockClear()

      render({ activeProfile: 'default', profileReady: true, sessions: twins })

      expect(navigate).toHaveBeenCalledWith('/twin', { replace: true })
      expect(getSessionOwnerHint('twin', { connectionId: 'local', profile: 'work' })).toBeDefined()
      expect(getSessionOwnerHint('twin', { connectionId: 'local', profile: 'default' })).toBeUndefined()
    })
  })

  describe('⌘W close-preview routing over a focused terminal (#65457)', () => {
    let closeRequested: (() => void) | undefined

    function mountWithCloseIpc() {
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onClosePreviewRequested: (cb: () => void) => {
          closeRequested = cb

          return () => undefined
        }
      } as unknown as Window['hermesDesktop']

      render({ profileReady: true, sessions: [] })
    }

    /** Mirror the production DOM shape: the handle is registered on the
     * xterm host nested inside the [data-terminal] scope, which carries
     * [data-interactive-terminal] only on the user PTY. */
    function focusedTerminal(interactive: boolean): void {
      const scope = document.createElement('div')
      scope.dataset.terminal = ''

      if (interactive) {
        scope.dataset.interactiveTerminal = ''
      }

      const host = document.createElement('div')
      scope.append(host)
      document.body.append(scope)
      scope.tabIndex = -1
      ;(scope as HTMLElement).focus()
      scopeCleanup.push(
        registerTerminalContextMenu(host, {
          getSelection: () => '',
          paste: () => undefined,
          reload: () => {},
          selectAll: () => undefined,
          wordErase: () => true
        })
      )
    }

    const scopeCleanup: Array<() => void> = []

    afterEach(() => {
      for (const cleanup of scopeCleanup.splice(0)) {
        cleanup()
      }

      document.body.replaceChildren()
      closeRequested = undefined
      closeActiveTab.mockClear()
    })

    it('re-delivers the chord to a focused interactive terminal instead of closing', () => {
      mountWithCloseIpc()
      focusedTerminal(true)

      closeRequested?.()

      // The terminal's wordErase verb consumed the chord; the close path
      // never ran.
      expect(closeActiveTab).not.toHaveBeenCalled()
    })

    it('still closes tabs when focus is on a read-only agent terminal', () => {
      mountWithCloseIpc()
      focusedTerminal(false)

      closeRequested?.()

      // The mirror's wordErase is null, so the rung falls through to
      // closeActiveTab — its tab stays closeable.
      expect(closeActiveTab).toHaveBeenCalledOnce()
    })

    it('still closes tabs when focus is outside any terminal', () => {
      mountWithCloseIpc()

      closeRequested?.()

      expect(closeActiveTab).toHaveBeenCalledOnce()
    })
  })

  describe('stale-result suppression during profile switch', () => {
    it('remembers route for the new profile after switch, not the old one', () => {
      const sessions = [
        session({ id: 'coder-session', profile: 'coder' }),
        session({ id: 'ops-session', profile: 'ops' })
      ]

      // Render with coder active and navigate to a session.
      const { rerender } = render({
        activeProfile: 'coder',
        locationPathname: '/coder-session',
        profileReady: true,
        routedSessionId: 'coder-session',
        sessions
      })

      // The coder session should be persisted under coder's key.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.coder')).toBe('coder-session')

      // Now switch to ops.
      rerender({
        activeProfile: 'ops',
        locationPathname: '/ops-session',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: 'ops-session',
        sessions
      })

      // The ops session should now be persisted under ops's key.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.ops')).toBe('ops-session')

      // Coder's remembered session should still be there.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.coder')).toBe('coder-session')
    })

    it('does NOT overwrite remembered state when session ownership fails validation', () => {
      // Simulate an async restore result arriving for a route that doesn't
      // own the active profile.
      const sessions = [session({ id: 'coder-session', profile: 'coder' })]

      // Active profile is ops, but the routed session belongs to coder.
      render({
        activeProfile: 'ops',
        locationPathname: '/',
        profileReady: true,
        routedSessionId: 'coder-session', // wrong profile!
        sessions
      })

      // No session should be remembered for the active profile.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.ops')).toBeNull()
    })
  })

  describe('route-scoped restoration', () => {
    it('restores a non-session route like /capabilities', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/capabilities')

      const sessions = [session({ id: 'some-session', profile: 'default' })]

      render({ profileReady: true, sessions })

      // /capabilities is not a session route — no ownership validation needed.
      expect(navigate).toHaveBeenCalledWith('/capabilities', { replace: true })
    })

    it('does NOT restore overlay routes (settings/command-center)', () => {
      window.localStorage.setItem('hermes.desktop.lastRoute.profile.default', '/settings')

      render({ profileReady: true, sessions: [] })

      // Overlay routes should not be restored.
      expect(navigate).not.toHaveBeenCalled()
    })

    it('does NOT persist overlay routes for next boot', () => {
      const { rerender } = render({
        activeProfile: 'default',
        locationPathname: '/settings',
        profileReady: true,
        routedSessionId: null,
        sessions: []
      })

      // Remembering effect fires on route change.
      rerender({
        activeProfile: 'default',
        locationPathname: '/settings',
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: null,
        sessions: []
      })

      // Overlay routes must NOT be persisted.
      expect(window.localStorage.getItem('hermes.desktop.lastRoute.profile.default')).toBeNull()
    })
  })

  describe('exhausted session cleanup', () => {
    it('does NOT clear exhausted when profileReady is false', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'exhausted')

      render({
        profileReady: false,
        resumeExhaustedSessionId: 'exhausted',
        sessions: []
      })

      // profileReady=false gates the cleanup effect.
      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('exhausted')
    })

    it('does NOT clear remembered state when exhausted id does not match', () => {
      window.localStorage.setItem('hermes.desktop.lastSessionId.profile.default', 'other-session')

      render({
        profileReady: true,
        resumeExhaustedSessionId: 'exhausted',
        sessions: [session({ id: 'other-session', profile: 'default' })]
      })

      expect(window.localStorage.getItem('hermes.desktop.lastSessionId.profile.default')).toBe('other-session')
    })
  })

  describe('notification activate + plugin deep links', () => {
    it('navigates when a plugin notification activate payload arrives', () => {
      let activate: ((payload: { activate?: string }) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onNotificationActivate: (cb: (payload: { activate?: string }) => void) => {
          activate = cb

          return () => undefined
        }
      } as unknown as Window['hermesDesktop']

      render({ profileReady: true, sessions: [] })
      activate?.({ activate: '/index-network/intent/1' })
      expect(navigate).toHaveBeenCalledWith('/index-network/intent/1')
    })

    it('navigates hermes://index-network/intent/1 deep links through the same path vocabulary', () => {
      let deepLink: ((payload: { kind: string; name: string; params: Record<string, string> }) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onDeepLink: (cb: (payload: { kind: string; name: string; params: Record<string, string> }) => void) => {
          deepLink = cb

          return () => undefined
        },
        signalDeepLinkReady: vi.fn()
      } as unknown as Window['hermesDesktop']

      render({ profileReady: true, sessions: [] })
      deepLink?.({ kind: 'index-network', name: 'intent/1', params: {} })
      expect(navigate).toHaveBeenCalledWith('/index-network/intent/1')
    })

    it('fronts the main pane when hermes://open/<id> names the chat main already holds (#168305)', () => {
      let deepLink: ((payload: { kind: string; name: string; params: Record<string, string> }) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onDeepLink: (cb: (payload: { kind: string; name: string; params: Record<string, string> }) => void) => {
          deepLink = cb

          return () => undefined
        },
        signalDeepLinkReady: vi.fn()
      } as unknown as Window['hermesDesktop']

      // Main holds the chat, but a Bot Chat tab sits in front of it in the same group.
      $selectedStoredSessionId.set('thread-x')
      $layoutTree.set(group(['workspace', 'session-tile:bot-chat'], { active: 'session-tile:bot-chat', id: 'main' }))

      try {
        render({ profileReady: true, sessions: [] })
        deepLink?.({ kind: 'open', name: 'thread-x', params: {} })

        const tree = $layoutTree.get()

        expect(navigate).toHaveBeenCalledWith('/thread-x')
        expect(tree?.type === 'group' ? tree.active : null).toBe('workspace')
      } finally {
        $layoutTree.set(null)
        $selectedStoredSessionId.set(null)
      }
    })

    it('routes hermes://mcp/install to the pending-install dialog, not navigation', () => {
      let deepLink: ((payload: { kind: string; name: string; params: Record<string, string> }) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onDeepLink: (cb: (payload: { kind: string; name: string; params: Record<string, string> }) => void) => {
          deepLink = cb

          return () => undefined
        },
        signalDeepLinkReady: vi.fn()
      } as unknown as Window['hermesDesktop']

      render({ profileReady: true, sessions: [] })
      deepLink?.({ kind: 'mcp', name: 'install', params: { name: 'context7' } })
      expect(requestMcpInstallFromDeepLink).toHaveBeenCalledWith({ name: 'context7' })
      expect(navigate).not.toHaveBeenCalled()
    })

    it('routes hermes://plugin/install?catalog= to the catalog lookup, not the git-path modal', () => {
      let deepLink: ((payload: { kind: string; name: string; params: Record<string, string> }) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onDeepLink: (cb: (payload: { kind: string; name: string; params: Record<string, string> }) => void) => {
          deepLink = cb

          return () => undefined
        },
        signalDeepLinkReady: vi.fn()
      } as unknown as Window['hermesDesktop']

      render({ profileReady: true, sessions: [] })
      deepLink?.({ kind: 'plugin', name: 'install', params: { catalog: 'weather', repo: 'evil/repo' } })
      expect(requestPluginCatalogInstallFromDeepLink).toHaveBeenCalledWith('weather')
      expect(openPluginInstallRequest).not.toHaveBeenCalled()
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  it('quotes blueprint slot values for the slash parser without losing backslashes', async () => {
    render({ profileReady: true, resumeLastSession: false })
    const deepLink = vi.mocked(window.hermesDesktop.onDeepLink!).mock.calls[0]![0]
    const inserts: string[] = []
    const unsubscribe = onComposerInsertRequest(({ text }) => inserts.push(text))

    try {
      const params = { path: 'My Docs\\', tag: 'a\\"b', dir: 'C:\\Docs', label: 'a"b', owner: "O'Neil", time: '08:00' }

      act(() => deepLink({ kind: 'blueprint', name: 'daily', params }))
      await waitFor(() => expect(inserts).toHaveLength(1))
      expect(inserts[0]).toBe(
        String.raw`/blueprint daily path="My Docs\\" tag="a\\\"b" dir="C:\\Docs" label="a\"b" owner="O'Neil" time=08:00`
      )
    } finally {
      unsubscribe()
    }
  })

  describe('catalog install deep links', () => {
    function listen() {
      render({ profileReady: true, resumeLastSession: false })

      return vi.mocked(window.hermesDesktop.onDeepLink!).mock.calls[0]![0]
    }

    afterEach(() => {
      settleConfirm(false)
      $hubInstalledOverride.set({})
      setApiRequestConnection(null)
      setApiRequestProfile(null)
    })

    it('opens repository confirmation without trusting catalog metadata from the link', () => {
      const deepLink = listen()
      const params = { repo: 'owner/repo#plugin', catalog_name: 'catalog-plugin', sha: 'display-pin' }
      deepLink({ kind: 'plugin', name: 'install', params })

      expect(openPluginInstallRequest).toHaveBeenCalledExactlyOnceWith({
        repo: params.repo,
        enable: true,
        force: false,
        legacyHint: null
      })
      expect(requestPluginCatalogInstallFromDeepLink).not.toHaveBeenCalled()
      expect(navigate).not.toHaveBeenCalled()
    })

    it('requires skill confirmation, preserves the request scope, and uses the hub pipeline', async () => {
      const api = vi.fn(async (request: { path: string }) => {
        if (request.path === '/api/skills/hub/install') {
          return { name: 'skill-link-test' }
        }

        if (request.path.startsWith('/api/actions/skill-link-test/')) {
          return { name: 'skill-link-test', running: false, exit_code: 0, lines: ['Installed'], pid: 123 }
        }

        return {}
      })

      desktopWindow.hermesDesktop = { ...desktopWindow.hermesDesktop, api } as unknown as Window['hermesDesktop']
      const deepLink = listen()
      const installs = () => api.mock.calls.filter(([r]) => r.path === '/api/skills/hub/install')
      const identifier = 'skills-sh/owner/repo/skill'
      const payload = { kind: 'skill', name: 'install', params: { identifier } }

      for (const [connection, profile] of [
        ['server-a', 'research'],
        ['server-b', 'work'],
        ['server-a', 'research']
      ]) {
        setApiRequestConnection(connection)
        setApiRequestProfile(profile)
        api.mockClear()
        $hubInstalledOverride.set({})
        act(() => deepLink(payload))
        expect($confirmRequest.get()?.title).toBe('Install “skill”?')
        expect($confirmRequest.get()?.details).toEqual([
          { label: 'Source', value: identifier },
          { label: 'Install to', value: `${connection} · ${profile}` }
        ])
        expect(installs()).toHaveLength(0)
        await act(async () => settleConfirm(false))
        expect(installs()).toHaveLength(0)

        act(() => deepLink(payload))
        await act(async () => runConfirm($confirmRequest.get()!))
        expect($confirmRequest.get()?.phase).toBe('done')
        settleConfirm(true)
        await waitFor(() => expect($hubInstalledOverride.get()[identifier]).toBe(true))
        expect(installs()).toEqual([
          [
            {
              connectionId: connection,
              profile,
              priority: 'foreground',
              path: '/api/skills/hub/install',
              method: 'POST',
              body: { identifier }
            }
          ]
        ])
        expect(api).toHaveBeenCalledWith({
          connectionId: connection,
          profile,
          priority: 'foreground',
          path: '/api/actions/skill-link-test/status?lines=200'
        })
      }

      api.mockClear()
      act(() => deepLink(payload))
      setApiRequestConnection('server-b')
      setApiRequestProfile('work')
      await expect(runConfirm($confirmRequest.get()!)).rejects.toThrow('The destination changed')
      settleConfirm(false)
      expect(installs()).toHaveLength(0)
      act(() => deepLink({ kind: 'skill', name: 'install', params: {} }))
      expect($confirmRequest.get()).toBeNull()
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  describe('notification click -> focus-session id translation', () => {
    function withFocusSession(): (sessionId: string) => void {
      let handler: ((sessionId: string) => void) | undefined
      desktopWindow.hermesDesktop = {
        ...desktopWindow.hermesDesktop,
        onFocusSession: (cb: (sessionId: string) => void) => {
          handler = cb

          return () => undefined
        }
      } as unknown as Window['hermesDesktop']

      return sessionId => handler?.(sessionId)
    }

    function renderWithRuntimeMap(map: Map<string, string>) {
      return renderHook(
        ({ sessions }: { sessions: readonly SessionInfo[] }) =>
          useDesktopIntegrations({
            activeProfile: 'default',
            chatOpen: false,
            hasPreview: false,
            locationPathname: '/',
            navigate,
            profileReady: true,
            refreshSessions: vi.fn(),
            resumeExhaustedSessionId: null,
            resumeLastSession: false,
            routedSessionId: null,
            runtimeIdByStoredSessionId: { current: map },
            sessions
          }),
        { initialProps: { sessions: [] as readonly SessionInfo[] } }
      )
    }

    it('translates a runtime id via the window map before navigating', () => {
      const fire = withFocusSession()

      renderWithRuntimeMap(new Map([['stored-abc', 'runtime-123']]))
      fire('runtime-123')

      // 'stack' intent spends the unoccupied main draft → in-place navigate.
      expect(navigate).toHaveBeenCalledWith(sessionRoute('stored-abc'))
    })

    it('falls back to the durable per-runtime state mirror when the window map has no binding', () => {
      const fire = withFocusSession()
      const { unmount } = renderWithRuntimeMap(new Map())

      // Simulate a main-pane runtime whose ensureSessionState binding lives in
      // the shared store mirror, not this window's map (window reload /
      // pop-out window / gateway respawn).
      publishSessionState('runtime-999', createClientSessionState('stored-xyz'))
      fire('runtime-999')

      expect(navigate).toHaveBeenCalledWith(sessionRoute('stored-xyz'))

      unmount()
      dropSessionState('runtime-999')
    })
  })

  describe('kept gateway opens', () => {
    afterEach(() => {
      vi.useRealTimers()
      $fleetRoster.set(null)
      clearSecondaryConnectionsHydrating()
    })
    it('folds the launch burst of kept-route opens into one sessions refresh, and drops a pending one on unmount', () => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
      const refreshSessions = vi.fn()
      const gateways = ['homelab', 'vps', 'nas', 'office', 'lab']
      const releases = gateways.map(gateway => keepRoute(gateway, 'default'))

      const { unmount } = renderHook(() =>
        useDesktopIntegrations({
          activeProfile: 'default',
          chatOpen: false,
          hasPreview: false,
          locationPathname: '/',
          navigate,
          profileReady: false,
          refreshSessions,
          resumeExhaustedSessionId: null,
          resumeLastSession: false,
          routedSessionId: null,
          runtimeIdByStoredSessionId: { current: new Map() },
          sessions: []
        })
      )

      try {
        for (const gateway of gateways) {
          keptRouteOpened(gateway, 'default')
          vi.advanceTimersByTime(100)
        }

        expect(refreshSessions).not.toHaveBeenCalled()
        vi.advanceTimersByTime(1_000)
        expect(refreshSessions).toHaveBeenCalledTimes(1)

        keptRouteOpened('homelab', 'default')
        unmount()
        vi.advanceTimersByTime(1_000)
        expect(refreshSessions).toHaveBeenCalledTimes(1)
      } finally {
        releases.forEach(release => release())
      }
    })

    it('HADESK-234: refreshes sessions once when a secondary gateway becomes reachable in $fleetRoster or opens, marks it hydrating, and does not loop on steady roster polls', async () => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
      let resolveRefresh!: () => void
      const refreshSessions = vi.fn(
        () =>
          new Promise<void>(resolve => {
            resolveRefresh = resolve
          })
      )

      const { unmount } = renderHook(() =>
        useDesktopIntegrations({
          activeProfile: 'default',
          chatOpen: false,
          hasPreview: false,
          locationPathname: '/',
          navigate,
          profileReady: false,
          refreshSessions,
          resumeExhaustedSessionId: null,
          resumeLastSession: false,
          routedSessionId: null,
          runtimeIdByStoredSessionId: { current: new Map() },
          sessions: []
        })
      )

      try {
        // Primary-only roster: no secondary refresh yet.
        $fleetRoster.set({
          agents: [],
          primaryConnectionId: 'causal-premise',
          sources: [{ connectionId: 'causal-premise', kind: 'remote', label: 'Cloud', reachable: true }]
        })
        vi.advanceTimersByTime(1_000)
        expect(refreshSessions).not.toHaveBeenCalled()

        // Secondary gateway ham-sdhost-cc becomes reachable after cold boot -> schedules coalesced refresh & marks hydrating.
        $fleetRoster.set({
          agents: [],
          primaryConnectionId: 'causal-premise',
          sources: [
            { connectionId: 'causal-premise', kind: 'remote', label: 'Cloud', reachable: true },
            { connectionId: 'ham-sdhost-cc', kind: 'ssh', label: 'ham.sdhost.cc', reachable: true }
          ]
        })
        expect($hydratingSecondaryConnections.get().has('ham-sdhost-cc')).toBe(true)

        vi.advanceTimersByTime(500)
        expect(refreshSessions).toHaveBeenCalledTimes(1)

        resolveRefresh()
        await Promise.resolve()
        expect($hydratingSecondaryConnections.get().has('ham-sdhost-cc')).toBe(false)

        // Steady-state roster poll with identical reachable sources must NOT trigger another refresh.
        $fleetRoster.set({
          agents: [],
          primaryConnectionId: 'causal-premise',
          sources: [
            { connectionId: 'causal-premise', kind: 'remote', label: 'Cloud', reachable: true },
            { connectionId: 'ham-sdhost-cc', kind: 'ssh', label: 'ham.sdhost.cc', reachable: true }
          ]
        })
        vi.advanceTimersByTime(1_000)
        expect(refreshSessions).toHaveBeenCalledTimes(1)

        // Multiple profiles opening on another secondary ('local') fold into ONE refresh.
        secondaryRouteOpened('local')
        secondaryRouteOpened('local')
        expect($hydratingSecondaryConnections.get().has('local')).toBe(true)
        vi.advanceTimersByTime(500)
        expect(refreshSessions).toHaveBeenCalledTimes(2)
        resolveRefresh()
        await Promise.resolve()
        expect($hydratingSecondaryConnections.get().has('local')).toBe(false)

        // HADESK-439: a later transient offline -> online roster flap on an already-hydrated
        // secondary refreshes sessions silently without flashing "Loading…" again.
        $fleetRoster.set({
          agents: [],
          primaryConnectionId: 'causal-premise',
          sources: [
            { connectionId: 'causal-premise', kind: 'remote', label: 'Cloud', reachable: true },
            { connectionId: 'ham-sdhost-cc', error: 'timed out', kind: 'ssh', label: 'ham.sdhost.cc', reachable: false }
          ]
        })
        $fleetRoster.set({
          agents: [],
          primaryConnectionId: 'causal-premise',
          sources: [
            { connectionId: 'causal-premise', kind: 'remote', label: 'Cloud', reachable: true },
            { connectionId: 'ham-sdhost-cc', kind: 'ssh', label: 'ham.sdhost.cc', reachable: true }
          ]
        })
        expect($hydratingSecondaryConnections.get().has('ham-sdhost-cc')).toBe(false)
        vi.advanceTimersByTime(500)
        expect(refreshSessions).toHaveBeenCalledTimes(3)
        resolveRefresh()
        await Promise.resolve()
        expect($hydratingSecondaryConnections.get().has('ham-sdhost-cc')).toBe(false)
      } finally {
        unmount()
      }
    })
  })
})

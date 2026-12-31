import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const focusOpenSession = vi.fn()
let botChatScopes: Record<string, unknown> = {}
let knownOwner: undefined | { connectionId: string; profile: string; targetProfile?: string }
const frontMainIfSelected = vi.fn((storedSessionId: string) => false)
const openSessionTile = vi.fn()
const reuseBlankDraftTile = vi.fn()
const setSessionTileWorkspaceScope = vi.fn()

const focusedSessionWorkspaceScope = vi.fn<() => { workspaceMode: 'bots' | 'sessions'; workspaceOwnerKey?: string }>(
  () => ({ workspaceMode: 'sessions' })
)

const openSessionInNewWindow = vi.fn()
const canOpenSessionWindow = vi.fn(() => true)
const workspaceIsPageGet = vi.fn(() => false)
const noteSessionVisit = vi.fn()
const sessionHistoryNavigator = vi.fn<() => null | ((to: string) => void)>(() => null)
const focusedSession = { id: null as null | string }

const canOpenSessionOwner = vi.fn(() => true)

vi.mock('@/store/session-owner-open', () => ({ canOpenSessionOwner: () => canOpenSessionOwner() }))
vi.mock('@/store/session-focus', () => ({ $focusedStoredSessionId: { get: () => focusedSession.id } }))
vi.mock('./shell/session-history', () => ({
  noteSessionVisit: (...args: unknown[]) => noteSessionVisit(...args),
  sessionHistoryNavigator: () => sessionHistoryNavigator()
}))

vi.mock('@/store/session-states/chat-splits', () => ({ focusSidebarSession: vi.fn() }))

vi.mock('@/store/session-states', () => ({
  focusedSessionNeedsRoute: (focused: 'main' | 'tile' | null, workspaceIsPage: boolean) =>
    !focused || (focused === 'main' && workspaceIsPage),
  focusedSessionWorkspaceScope: () => focusedSessionWorkspaceScope(),
  focusOpenSession: (...args: unknown[]) => focusOpenSession(...args),
  frontMainIfSelected: (storedSessionId: string) => frontMainIfSelected(storedSessionId),
  $botChatScopes: { get: () => botChatScopes },
  knownOwnerForSession: () => knownOwner,
  openSessionTile: (...args: unknown[]) => openSessionTile(...args),
  reuseBlankDraftTile: (...args: unknown[]) => reuseBlankDraftTile(...args),
  setSessionTileWorkspaceScope: (...args: unknown[]) => setSessionTileWorkspaceScope(...args)
}))

vi.mock('@/store/windows', () => ({
  canOpenSessionWindow: () => canOpenSessionWindow(),
  openSessionInNewWindow: (...args: unknown[]) => openSessionInNewWindow(...args)
}))

vi.mock('./routes', () => ({
  $workspaceIsPage: { get: () => workspaceIsPageGet() },
  sessionRoute: (id: string) => `/c/${encodeURIComponent(id)}`
}))

import { openSessionRef } from '@/components/assistant-ui/directive-text'
import { $activeSessionId, $selectedStoredSessionId, $sessionResumeRequest } from '@/store/session'
import { _resetUserSessionOpenForTests, currentUserSessionOpen } from '@/store/session-open-intent'
import { focusSidebarSession } from '@/store/session-states/chat-splits'
import { setSessionTabsEnabled } from '@/store/session-tabs'
import { $shellChoice } from '@/store/shell-variant'

import { openChatOfClosedPage, openSession, openSessionFromPicker, openSessionIntentFromModifiers } from './open-session'

describe('openSessionIntentFromModifiers', () => {
  it('defaults to in-place', () => {
    expect(openSessionIntentFromModifiers()).toBe('in-place')
    expect(openSessionIntentFromModifiers(null)).toBe('in-place')
    expect(openSessionIntentFromModifiers({})).toBe('in-place')
  })

  it('returns the caller base for an unmodified select', () => {
    expect(openSessionIntentFromModifiers(undefined, 'stack')).toBe('stack')
    expect(openSessionIntentFromModifiers({}, 'stack')).toBe('stack')
  })

  it('reads ⌘/⌃ as tab and ⇧+mod as window', () => {
    expect(openSessionIntentFromModifiers({ metaKey: true })).toBe('tab')
    expect(openSessionIntentFromModifiers({ ctrlKey: true })).toBe('tab')
    expect(openSessionIntentFromModifiers({ metaKey: true, shiftKey: true })).toBe('window')
    expect(openSessionIntentFromModifiers({ shiftKey: true })).toBe('in-place')
  })

  it('lets modifiers override the base', () => {
    expect(openSessionIntentFromModifiers({ metaKey: true }, 'stack')).toBe('tab')
    expect(openSessionIntentFromModifiers({ metaKey: true, shiftKey: true }, 'stack')).toBe('window')
  })
})

describe('openSession', () => {
  const navigate = vi.fn()

  beforeEach(() => {
    navigate.mockClear()
    focusOpenSession.mockReset()
    frontMainIfSelected.mockClear()
    frontMainIfSelected.mockReturnValue(false)
    openSessionTile.mockReset()
    openSessionInNewWindow.mockReset()
    canOpenSessionWindow.mockReturnValue(true)
    workspaceIsPageGet.mockReturnValue(false)
    reuseBlankDraftTile.mockReset()
    setSessionTileWorkspaceScope.mockReset()
    focusedSessionWorkspaceScope.mockReset()
    focusedSessionWorkspaceScope.mockReturnValue({ workspaceMode: 'sessions' })
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $sessionResumeRequest.set(null)
    noteSessionVisit.mockReset()
    focusedSession.id = null
  })

  it('records a sidebar replacement as a tab visit without navigating the main chat', () => {
    focusedSession.id = 'previous'
    vi.mocked(focusSidebarSession).mockReturnValueOnce('tile')

    openSession('next', navigate, 'sidebar')

    expect(navigate).not.toHaveBeenCalled()
    expect(noteSessionVisit).toHaveBeenCalledWith(navigate, 'next', { workspaceMode: 'sessions' }, {
      before: 'previous',
      focused: 'tile'
    })
  })

  it('in-place focuses an existing tile and records that visit', () => {
    focusOpenSession.mockReturnValue('tile')
    focusedSession.id = 's0'
    openSession('s1', navigate)
    expect(focusOpenSession).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(navigate).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(noteSessionVisit).toHaveBeenCalledWith(navigate, 's1', { workspaceMode: 'sessions' }, {
      before: 's0',
      focused: 'tile'
    })
  })

  it('passes the chat it was working in, so a re-select can be ignored as a visit', () => {
    focusOpenSession.mockReturnValue('tile')
    focusedSession.id = 's1'
    openSession('s1', navigate)
    expect(noteSessionVisit).toHaveBeenCalledWith(navigate, 's1', { workspaceMode: 'sessions' }, {
      before: 's1',
      focused: 'tile'
    })
  })

  it('in-place focuses main when already selected and not on a page', () => {
    focusOpenSession.mockReturnValue('main')
    openSession('s1', navigate)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('in-place routes when the main session is covered by a page', () => {
    focusOpenSession.mockReturnValue('main')
    workspaceIsPageGet.mockReturnValue(true)
    openSession('s1', navigate)
    expect(navigate).toHaveBeenCalledWith('/c/s1')
  })

  it('in-place routes when the session is not on screen, leaving the route entry as the visit', () => {
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate)
    expect(navigate).toHaveBeenCalledWith('/c/s1')
    // The visit helper declines a non-tab focus; the router entry IS the visit.
    expect(noteSessionVisit).toHaveBeenCalledWith(navigate, 's1', { workspaceMode: 'sessions' }, {
      before: null,
      focused: null
    })
  })

  it('in-place fronts main when a Bot-scoped open targets the chat main already holds', () => {
    // #125899: the bot lost its tile (closing main promoted it into the
    // workspace pane) and another bot's tab is active. focusOpenSession won't
    // claim 'main' for a Bot scope, and the route already points at the chat
    // so navigating changes nothing — only the explicit front makes the
    // roster click visible.
    const scope = { workspaceMode: 'bots' as const, workspaceOwnerKey: 'bot:local::emp' }
    $selectedStoredSessionId.set('s1')
    focusOpenSession.mockReturnValue(null)
    frontMainIfSelected.mockReturnValue(true)

    openSession('s1', navigate, 'in-place', scope)

    expect(navigate).toHaveBeenCalledWith('/c/s1')
    expect(frontMainIfSelected).toHaveBeenCalledWith('s1')
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('in-place skips the main front when focus already landed somewhere', () => {
    focusOpenSession.mockReturnValue('tile')
    openSession('s1', navigate)
    expect(frontMainIfSelected).not.toHaveBeenCalled()
  })

  it('main routes to the workspace even when the session is already open as a tile', () => {
    focusOpenSession.mockReturnValue('tile')
    openSession('s1', navigate, 'main')
    expect(navigate).toHaveBeenCalledWith('/c/s1')
    expect(focusOpenSession).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('tab focuses an existing open session instead of stacking another', () => {
    focusOpenSession.mockReturnValue('tile')
    openSession('s1', navigate, 'tab')
    expect(focusOpenSession).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })

  it('tab opens a stacked session tile and records that visit', () => {
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate, 'tab')
    expect(openSessionTile).toHaveBeenCalledWith('s1', 'center', undefined, undefined, { workspaceMode: 'sessions' })
    expect(navigate).not.toHaveBeenCalled()
    expect(noteSessionVisit).toHaveBeenCalledWith(navigate, 's1', { workspaceMode: 'sessions' }, {
      before: null,
      focused: 'tile'
    })
  })

  it('threads an exact Bot owner into a new session tile', () => {
    const scope = { workspaceMode: 'bots' as const, workspaceOwnerKey: 'connection-a::default' }
    focusOpenSession.mockReturnValue(null)

    openSession('s1', navigate, 'tab', scope)

    expect(setSessionTileWorkspaceScope).toHaveBeenCalledWith('s1', scope)
    expect(focusOpenSession).toHaveBeenCalledWith('s1', scope)
    expect(openSessionTile).toHaveBeenCalledWith('s1', 'center', undefined, undefined, scope)
  })

  it('stack focuses a session that is already on screen', () => {
    $selectedStoredSessionId.set('s0')
    focusOpenSession.mockReturnValue('tile')
    openSession('s1', navigate, 'stack')
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })

  it.each(['stack', 'tab'] as const)('%s uncovers the existing main chat when a page is showing', intent => {
    $selectedStoredSessionId.set('s1')
    focusOpenSession.mockReturnValue('main')
    workspaceIsPageGet.mockReturnValue(true)

    openSession('s1', navigate, intent)

    expect(navigate).toHaveBeenCalledWith('/c/s1')
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('stack opens a tab rather than taking main from a loaded chat', () => {
    $selectedStoredSessionId.set('s0')
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate, 'stack')
    expect(openSessionTile).toHaveBeenCalledWith('s1', 'center', undefined, undefined, { workspaceMode: 'sessions' })
    expect(navigate).not.toHaveBeenCalled()
  })

  it('stack spends an open blank draft tab before stacking a new one', () => {
    $selectedStoredSessionId.set('s0')
    focusOpenSession.mockReturnValue(null)
    reuseBlankDraftTile.mockReturnValue(true)
    openSession('s1', navigate, 'stack')
    expect(reuseBlankDraftTile).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })

  it('stack prefers the session already on screen over a blank draft tab', () => {
    $selectedStoredSessionId.set('s0')
    focusOpenSession.mockReturnValue('tile')
    reuseBlankDraftTile.mockReturnValue(true)
    openSession('s1', navigate, 'stack')
    expect(reuseBlankDraftTile).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('stack opens a tab while main is mid-turn on an unsaved session', () => {
    $activeSessionId.set('runtime-a')
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate, 'stack')
    expect(openSessionTile).toHaveBeenCalledWith('s1', 'center', undefined, undefined, { workspaceMode: 'sessions' })
  })

  it('stack loads into main when it holds only a blank draft', () => {
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate, 'stack')
    expect(navigate).toHaveBeenCalledWith('/c/s1')
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('picker doors resume into the focused Bot workspace and stay in-place in Sessions', () => {
    const scope = { workspaceMode: 'bots' as const, workspaceOwnerKey: 'connection-a::default' }

    // /resume overlay and an artifact's "open chat" (unmodified = in-place) from a Bot tab.
    focusedSessionWorkspaceScope.mockReturnValue(scope)
    focusOpenSession.mockReturnValue(null)
    reuseBlankDraftTile.mockReturnValue(true)
    openSessionFromPicker('s1', navigate)

    expect(reuseBlankDraftTile).toHaveBeenCalledWith('s1', scope)
    expect(navigate).not.toHaveBeenCalled()

    // ⌘K session search (unmodified = stack) from the same Bot tab lands in the Bot workspace too.
    reuseBlankDraftTile.mockReturnValue(false)
    openSessionFromPicker('s2', navigate, 'stack')

    expect(openSessionTile).toHaveBeenCalledWith('s2', 'center', undefined, undefined, scope)
    expect(navigate).not.toHaveBeenCalled()

    // Control: the same doors in the Sessions workspace keep their in-place behaviour.
    $activeSessionId.set('runtime-current')
    focusedSessionWorkspaceScope.mockReturnValue({ workspaceMode: 'sessions' })
    openSessionFromPicker('s3', navigate)

    expect(navigate).toHaveBeenCalledWith('/c/s3')
  })

  // #62045: picking the session this window already shows must still be an
  // EXPLICIT reselect — the picker door queues the resume request the sidebar
  // door always does, so use-route-resume re-runs resumeSession instead of
  // treating the click as an already-active no-op.
  it('picker queues an explicit resume request even for the session already on screen', () => {
    // The active session, already selected in main — the in-place open path
    // below would front 'main' and navigate nowhere.
    $selectedStoredSessionId.set('s1')
    $activeSessionId.set('runtime-current')
    focusOpenSession.mockReturnValue('main')

    expect($sessionResumeRequest.get()).toBeNull()

    openSessionFromPicker('s1', navigate)

    expect($sessionResumeRequest.get()?.sessionId).toBe('s1')
    // The session still lands on screen exactly as before.
    expect(navigate).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()

    // Not just the active row: every picker pick is an explicit reselect, so a
    // DIFFERENT session's request is queued too (with a fresh sequence).
    openSessionFromPicker('s2', navigate)

    expect($sessionResumeRequest.get()?.sessionId).toBe('s2')
    expect($sessionResumeRequest.get()?.sequence ?? 0).toBeGreaterThan(1)
  })

  it('window pops out when the bridge supports it', () => {
    openSession('s1', navigate, 'window')
    expect(openSessionInNewWindow).toHaveBeenCalledWith('s1', { ownerRoute: undefined })
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  // Main marks the row read and records its scope in this window before popping out; the
  // redesign's cross-profile list leaves this window's same-id row untouched.
  it.each([
    [false, 1],
    [true, 0]
  ])('window pop-out touches this window’s row only in classic (redesign=%s)', (redesign, calls) => {
    $shellChoice.set(redesign)
    openSession('s1', navigate, 'window')
    expect(openSessionInNewWindow).toHaveBeenCalledWith('s1', { ownerRoute: undefined })
    expect(setSessionTileWorkspaceScope).toHaveBeenCalledTimes(calls)
    $shellChoice.set(null)
  })

  it('pops a same-id twin out of classic, but refuses it in this window', () => {
    $shellChoice.set(false)
    canOpenSessionOwner.mockReturnValue(false)

    try {
      openSession('s1', navigate, 'window')
      expect(openSessionInNewWindow).toHaveBeenCalledOnce()
      openSession('s1', navigate, 'tab')
      expect(focusOpenSession).not.toHaveBeenCalled()
    } finally {
      canOpenSessionOwner.mockReturnValue(true)
      $shellChoice.set(null)
    }
  })

  it('window falls back to a tab when pop-out is unavailable', () => {
    canOpenSessionWindow.mockReturnValue(false)
    focusOpenSession.mockReturnValue(null)
    openSession('s1', navigate, 'window')
    expect(openSessionInNewWindow).not.toHaveBeenCalled()
    expect(openSessionTile).toHaveBeenCalledWith('s1', 'center', undefined, undefined, { workspaceMode: 'sessions' })
  })

  describe('with session tabs disabled', () => {
    beforeEach(() => {
      setSessionTabsEnabled(false)
      $selectedStoredSessionId.set('occupied')
      focusOpenSession.mockReturnValue(null)
    })

    afterEach(() => {
      setSessionTabsEnabled(true)
      sessionHistoryNavigator.mockReset()
    })

    it.each(['tab', 'stack', 'window'] as const)('reuses main for %s without window support', intent => {
      canOpenSessionWindow.mockReturnValue(false)
      openSession('target', navigate, intent)
      expect(navigate).toHaveBeenCalledWith('/c/target')
      expect(openSessionTile).not.toHaveBeenCalled()
      expect(openSessionInNewWindow).not.toHaveBeenCalled()
    })

    it('routes an unopened transcript reference through the live window navigator', async () => {
      sessionHistoryNavigator.mockReturnValue(navigate)
      openSessionRef('work/20260101_abc123')
      await vi.waitFor(() => expect(navigate).toHaveBeenCalledWith('/c/20260101_abc123'))
      expect(openSessionTile).not.toHaveBeenCalled()
    })

    it.each(['tab', 'window'] as const)('still opens %s without a router or a session-window bridge', intent => {
      canOpenSessionWindow.mockReturnValue(false)
      openSession('referenced', null, intent)
      expect(openSessionTile).toHaveBeenCalledWith('referenced', 'center', undefined, undefined, {
        workspaceMode: 'sessions'
      })
    })

    it('keeps a bot picker in its own workspace', () => {
      const scope = { workspaceMode: 'bots' as const, workspaceOwnerKey: 'work' }
      focusedSessionWorkspaceScope.mockReturnValue(scope)
      openSessionFromPicker('bot-chat', navigate)
      expect(openSessionTile).toHaveBeenCalledWith('bot-chat', 'center', undefined, undefined, scope)
      expect(navigate).not.toHaveBeenCalled()
    })
  })

  it('no-ops on an empty id', () => {
    openSession('', navigate)
    expect(navigate).not.toHaveBeenCalled()
    expect(focusOpenSession).not.toHaveBeenCalled()
  })
})

// The launch restore yields to this revision (store/connections.ts), so a real
// open has to move it at once, and a pop-out (another window) must not.
describe('openSession marks a chat the person opened', () => {
  const navigate = vi.fn()

  beforeEach(() => {
    _resetUserSessionOpenForTests()
    focusOpenSession.mockReturnValue(null)
    canOpenSessionWindow.mockReturnValue(true)
  })

  it('bumps the user-open revision synchronously for an in-window open', () => {
    const before = currentUserSessionOpen()
    openSession('s1', navigate)
    expect(currentUserSessionOpen()).toBe(before + 1)
  })

  it('leaves it alone for a native pop-out', () => {
    const before = currentUserSessionOpen()
    openSession('s1', navigate, 'window')
    expect(openSessionInNewWindow).toHaveBeenCalledWith('s1', { ownerRoute: undefined })
    expect(currentUserSessionOpen()).toBe(before)
  })
})

describe('openChatOfClosedPage', () => {
  const alpha = { connectionId: 'm1', profile: 'alpha', targetProfile: 'alpha' }
  const beta = { connectionId: 'm1', profile: 'beta', targetProfile: 'beta' }

  function reopen(targetProfile?: string) {
    const navigate = vi.fn()
    openChatOfClosedPage({ chat: 's1', inView: false, machine: 'm1', profile: 'beta', targetProfile }, navigate)

    return { route: $sessionResumeRequest.get()?.ownerRoute, to: JSON.stringify(navigate.mock.calls) }
  }

  it('opens the chat of the page\u2019s own agent, whatever is known of another one with that id', () => {
    knownOwner = alpha
    botChatScopes = { s1: { ownerRoute: alpha, workspaceMode: 'bots' } }

    const { route, to } = reopen()
    expect(route).toEqual(beta)
    expect(to).not.toContain('alpha')
  })

  it('keeps the route of an agent that has another name on its machine', () => {
    knownOwner = { ...beta, targetProfile: 'ceo' }
    botChatScopes = {}

    expect(reopen('ceo').route).toEqual(knownOwner)
  })
})

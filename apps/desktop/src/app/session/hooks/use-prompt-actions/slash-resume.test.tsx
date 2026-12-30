import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { openSessionFromPicker } from '@/app/open-session'
import {
  AGENTS_ROUTE,
  ARTIFACTS_ROUTE,
  CAPABILITIES_ROUTE,
  NEW_CHAT_ROUTE,
  sessionRoute,
  SETTINGS_ROUTE,
  syncWorkspaceRoute
} from '@/app/routes'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { getSession } from '@/hermes'
import { en } from '@/i18n/en'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import {
  $selectedStoredSessionId,
  $sessionResumeRequest,
  _resetSessionOwnerHintsForTests,
  setSessions
} from '@/store/session'
import { $sessionTiles, focusedSessionWorkspaceScope, knownOwnerForSession, openSessionTile } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { actRender, Harness, type HarnessHandle, sessionInfo } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

describe('/resume with a name or an id', () => {
  beforeEach(() => {
    setSessions(() => [sessionInfo({ id: '20260610_120000_abcdef', title: 'Loaded session' })])
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
    $profiles.set([])
    $selectedStoredSessionId.set(null)
    vi.mocked(getSession).mockReset()
    $sessionTiles.set([])
    $layoutTree.set(null)
    $shellChoice.set(null)
    $sessionResumeRequest.set(null)
    syncWorkspaceRoute(NEW_CHAT_ROUTE)
    _resetSessionOwnerHintsForTests({ storage: true })
  })

  // #175892: resuming alone selects the chat and leaves the route on the old one, which then comes back.
  it('opens the chat a typed /resume name matches instead of resuming it in place', async () => {
    const openPickedSession = vi.fn()
    const resumeStoredSession = vi.fn()

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
        resumeStoredSession={resumeStoredSession}
      />
    )

    await handle!.submitText('/resume loaded sess')

    expect(openPickedSession).toHaveBeenCalledExactlyOnceWith(
      '20260610_120000_abcdef',
      expect.objectContaining({ title: 'Loaded session' })
    )
    expect(resumeStoredSession).not.toHaveBeenCalled()
  })

  it('opens an exact session id that is not in the loaded sidebar cache, unless no such chat exists', async () => {
    const openPickedSession = vi.fn()
    const requestGateway = vi.fn(async () => ({}) as never)
    $profiles.set([{ name: 'default' } as never])
    vi.mocked(getSession).mockImplementation(async id => {
      if (id === '20260610_130000_123abc') {
        return sessionInfo({ id })
      }

      throw new Error(id === '20260610_140000_123abc' ? 'network down' : '404: Session not found')
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
      />
    )

    await handle!.submitText('/resume 20260610_130000_123abc')
    expect(openPickedSession).toHaveBeenLastCalledWith(
      '20260610_130000_123abc',
      expect.objectContaining({ profile: 'default' })
    )

    // A lookup that proves nothing still opens: the resume itself reports and retries.
    await handle!.submitText('/resume 20260610_140000_123abc')
    expect(openPickedSession).toHaveBeenLastCalledWith('20260610_140000_123abc', undefined)
    expect($notifications.get()).toEqual([])

    await handle!.submitText('/resume 20260610_150000_123abc')
    expect(openPickedSession).toHaveBeenCalledTimes(2)
    expect($notifications.get()).toEqual([expect.objectContaining({ kind: 'error', message: en.desktop.resumeFailed })])
    expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  })

  it('leaves the user where they went while an unlisted id was being looked up', async () => {
    const openPickedSession = vi.fn()
    $selectedStoredSessionId.set('stored-a')
    vi.mocked(getSession).mockImplementation(async id => {
      $selectedStoredSessionId.set('stored-b')

      return sessionInfo({ id })
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
      />
    )

    await handle!.submitText('/resume 20260610_130000_123abc')

    expect(openPickedSession).not.toHaveBeenCalled()
  })

  // Pages leave the focused chat as it was: only the route says the user moved.
  it.each([
    ['stays on Settings opened meanwhile', sessionRoute('stored-a'), SETTINGS_ROUTE, false],
    ['stays on a full page opened meanwhile', sessionRoute('stored-a'), ARTIFACTS_ROUTE, false],
    ['stays on another page opened from the first', ARTIFACTS_ROUTE, CAPABILITIES_ROUTE, false],
    ['stays on another overlay opened from the first', SETTINGS_ROUTE, AGENTS_ROUTE, false],
    ['opens the chat when the page was already there', ARTIFACTS_ROUTE, ARTIFACTS_ROUTE, true]
  ])('while an unlisted id is looked up: %s', async (_case, before, during, opens) => {
    const navigate = vi.fn()
    $selectedStoredSessionId.set('stored-a')
    syncWorkspaceRoute(before)
    vi.mocked(getSession).mockImplementation(async id => {
      syncWorkspaceRoute(during)

      return sessionInfo({ id })
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={(id, session) => openSessionFromPicker(id, navigate, 'in-place', session)}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
      />
    )

    await handle!.submitText('/resume 20260610_130000_123abc')

    expect(navigate.mock.calls.map(([to]) => to)).toEqual(
      opens ? [expect.stringContaining('20260610_130000_123abc')] : []
    )
    expect($sessionResumeRequest.get()?.sessionId).toBe(opens ? '20260610_130000_123abc' : undefined)
  })

  // The redesign lists every agent's chats, so the chosen one may not belong to the Bot Chat it was typed in.
  it.each([
    ['already open in another tab', 'local', true],
    ['closed', 'local', false],
    ['closed, on another machine', 'office', false]
  ])("opens another agent's chat as that agent from a Bot Chat tab: %s", async (_case, connectionId, open) => {
    const work = { connectionId: 'local', profile: 'work' }
    const owner = { connectionId, profile: connectionId === 'local' ? 'default' : 'work' }
    const navigate = vi.fn()
    $shellChoice.set(true)
    setSessions([sessionInfo({ connection_id: connectionId, id: 'saved-alpha', profile: owner.profile, title: 'alpha' })])
    openSessionTile('bot-chat', 'center', undefined, undefined, {
      ownerRoute: work,
      workspaceMode: 'bots',
      workspaceOwnerKey: 'local::work',
      workspaceTabTitle: 'Bot Chat'
    })

    if (open) {
      openSessionTile('saved-alpha', 'center', undefined, undefined, { ownerRoute: owner, workspaceMode: 'sessions' })
    }

    $layoutTree.set(
      group(['workspace', ...(open ? ['session-tile:saved-alpha'] : []), 'session-tile:bot-chat'], {
        active: 'session-tile:bot-chat',
        id: 'main'
      })
    )
    expect(focusedSessionWorkspaceScope().ownerRoute).toEqual(work)

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={(id, session) => openSessionFromPicker(id, navigate, 'in-place', session)}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
      />
    )

    await handle!.submitText('/resume alpha', { sessionId: 'bot-chat', storedSessionId: 'bot-chat' })

    expect($notifications.get()).toEqual([])
    expect(knownOwnerForSession('saved-alpha')).toMatchObject(owner)
    expect($sessionResumeRequest.get()).toMatchObject({ ownerRoute: owner, sessionId: 'saved-alpha' })

    if (open) {
      expect($layoutTree.get()).toMatchObject({ active: 'session-tile:saved-alpha' })
    } else {
      expect(navigate).toHaveBeenCalledWith(expect.stringContaining('saved-alpha'))
    }
  })
})

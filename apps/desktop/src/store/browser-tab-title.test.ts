// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $workspaceOwnerLabels, setWorkspaceOwnerLabel } from '@/components/pane-shell/workspace-scope'
import type { DesktopConnectionsRegistry } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { $browserTabAgent, type BrowserTabStatus, browserTabTitle, installBrowserTabTitle } from './browser-tab-title'
import { $connectionsRegistry } from './connection-registry-state'
import { $selectedStoredSessionId, $sessions, $unreadFinishedSessionIds, setSessions } from './session'
import { $botChatScopes, $sessionTiles, clearAllSessionStates, publishSessionState } from './session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers } from './session-unread'
import { setStreamerMode } from './streamer-mode'

const row = (over: Partial<SessionInfo>): SessionInfo => makeSessionInfo({ message_count: 3, ...over })

const state = (storedId: string, over: { busy?: boolean; needsInput?: boolean } = {}) => ({
  ...createClientSessionState(storedId),
  ...over
})

const tabTitle = (over: Partial<BrowserTabStatus> = {}) =>
  browserTabTitle({ agent: 'Hermes', caption: 'Fix login', needsInput: false, unread: 0, working: false, ...over })

let uninstall = () => {}

function reset() {
  uninstall()

  uninstall = () => {}
  clearAllSessionStates()
  $connectionsRegistry.set(null)
  $botChatScopes.set({})
  $workspaceOwnerLabels.set({})
  $sessionTiles.set([])
  $sessions.set([])
  $selectedStoredSessionId.set(null)
  $sessionSeenCounts.set({})
  $unreadFinishedMarkers.set({})
  $unreadFinishedSessionIds.set([])
  delete document.documentElement.dataset.hermesDesktopHost
  document.title = 'Hermes'
}

describe('browserTabTitle', () => {
  it('lets a blocking prompt speak over a running turn, behind the unread count', () => {
    const idle = tabTitle()
    const working = tabTitle({ working: true })
    const blocked = tabTitle({ needsInput: true, working: true })

    expect(idle).toContain('Fix login')
    // Each status marks the front of the idle title; a blocking prompt replaces
    // the running mark rather than joining it.
    expect(working).not.toBe(idle)
    expect(working.endsWith(idle)).toBe(true)
    expect(blocked).not.toBe(working)
    expect(blocked.endsWith(idle)).toBe(true)
    expect(blocked).toBe(tabTitle({ needsInput: true }))

    const counted = tabTitle({ needsInput: true, unread: 2 })
    expect(counted.endsWith(blocked)).toBe(true)
    expect(counted.slice(0, -blocked.length)).toContain('2')

    // Without a caption the title falls back to the app name alone.
    const bare = tabTitle({ caption: '' })
    expect(bare).not.toBe('')
    expect(idle.endsWith(bare)).toBe(true)
    expect(tabTitle({ caption: '', unread: 1 }).endsWith(bare)).toBe(true)
  })
})

describe('installBrowserTabTitle', () => {
  beforeEach(reset)
  afterEach(reset)

  it('follows the focused session and background status in a browser host', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', title: 'Fix login' }), row({ id: 's2', profile: 'writer', title: 'Draft essay' })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe(tabTitle())

    publishSessionState('r1', state('s1', { busy: true }))
    expect(document.title).toBe(tabTitle({ working: true }))

    // Another session blocks on an approval: the whole window needs the user.
    publishSessionState('r2', state('s2', { busy: true, needsInput: true }))
    expect(document.title).toBe(tabTitle({ needsInput: true, working: true }))

    // It finishes unwatched; the focused turn ends too, while being looked at.
    publishSessionState('r2', state('s2'))
    publishSessionState('r1', state('s1'))
    expect(document.title).toBe(tabTitle({ unread: 1 }))

    // Opening it reads it, and names the agent it belongs to.
    $selectedStoredSessionId.set('s2')
    $unreadFinishedSessionIds.set([])
    expect(document.title).toBe('Draft essay – writer')
  })

  it('hides private text in the tab while streamer mode is on', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', title: 'Reply to ada@example.com' })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()
    setStreamerMode(true)
    expect(document.title).not.toContain('ada@example.com')

    setStreamerMode(false)
    expect(document.title).toContain('ada@example.com')
  })

  it('names the agent and its machine, in a chat with no title too', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connectionsRegistry.set({
      connections: [{ id: 'local', kind: 'local', label: 'Family Planner' }],
      primary: 'local'
    } as unknown as DesktopConnectionsRegistry)
    setSessions([
      row({ connection_id: 'local', id: 's1', title: 'Fix login' }),
      row({ connection_id: 'local', id: 's2', title: null })
    ])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Fix login – Hermes (Family Planner)')

    $selectedStoredSessionId.set('s2')
    expect(document.title).toBe('Hermes (Family Planner)')
  })

  it("names a hidden Bot Chat's agent once, from its tab", () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    // Only Bot Mode knows this name: no profile or roster row carries it.
    setWorkspaceOwnerLabel('bot', 'Research Assistant')
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'local', profile: 'writer' },
        storedSessionId: 'b1',
        workspaceMode: 'bots',
        workspaceOwnerKey: 'bot',
        workspaceTabTitle: 'Bot Chat'
      }
    ])
    $selectedStoredSessionId.set('b1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Research Assistant')
  })

  it("names a main-pane Bot Chat's agent and connection from $botChatScopes when no tile exists", () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connectionsRegistry.set({
      connections: [{ id: 'mini', kind: 'ssh', label: 'Mac Mini' }],
      primary: 'local'
    } as unknown as DesktopConnectionsRegistry)
    setWorkspaceOwnerLabel('remote-bot', 'Research Assistant')
    $botChatScopes.set({
      'b-main': {
        ownerRoute: { connectionId: 'mini', profile: 'writer' },
        workspaceMode: 'bots',
        workspaceOwnerKey: 'remote-bot',
        workspaceTabTitle: 'Bot Chat'
      }
    })
    $selectedStoredSessionId.set('b-main')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Research Assistant (Mac Mini)')
    expect($browserTabAgent.get()).toMatchObject({
      connectionId: 'mini',
      ownerLabel: 'Research Assistant',
      profile: 'writer'
    })
  })
  it('never puts unsent or untitled text in the tab', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', preview: 'my bank password is', title: null })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Hermes')
  })

  it('leaves the native window title alone', () => {
    setSessions([row({ id: 's1', title: 'Fix login' })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()
    publishSessionState('r1', state('s1', { busy: true }))

    expect(document.title).toBe('Hermes')
  })
})

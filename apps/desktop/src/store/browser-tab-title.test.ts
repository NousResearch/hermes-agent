// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $routeOverlayOpen, $workspaceIsPage, syncWorkspaceRoute } from '@/app/routes'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import {
  $workspaceOwnerChats,
  $workspaceOwnerLabels,
  setWorkspaceOwnerChats,
  setWorkspaceOwnerLabel
} from '@/components/pane-shell/workspace-scope'
import { registry } from '@/contrib/registry'
import type { DesktopConnectionsRegistry } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { $browserTabAgent, type BrowserTabStatus, browserTabTitle, installBrowserTabTitle } from './browser-tab-title'
import { $connectionsRegistry } from './connection-registry-state'
import {
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  $unreadFinishedSessionIds,
  requestSessionResume,
  setMessagingSessions,
  setSessions
} from './session'
import { $botChatScopes, $sessionTiles, clearAllSessionStates, publishSessionState } from './session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers } from './session-unread'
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
  $workspaceOwnerChats.set({})
  $sessionResumeRequest.set(null)
  $sessionTiles.set([])
  $sessions.set([])
  $messagingSessions.set([])
  $cronSessions.set([])
  $layoutTree.set(null)
  $routeOverlayOpen.set(false)
  $workspaceIsPage.set(false)
  noteActiveTreeGroup(null)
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

  it.each([
    [
      'its route names the agent twice',
      { ownerRoute: { connectionId: 'mini', profile: 'mini-w', targetProfile: 'w' } }
    ],
    ['only its key names the agent', {}]
  ])('keeps the name of a hidden Bot Chat opened by address when %s', (_case, owner) => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const connectionId = 'ownerRoute' in owner ? 'mini' : 'local'
    setWorkspaceOwnerLabel(`bot:${connectionId}::mini-w`, 'Research Assistant')
    $botChatScopes.set({
      b1: {
        ...owner,
        workspaceMode: 'bots',
        workspaceOwnerKey: `bot:${connectionId}::mini-w`,
        workspaceTabTitle: 'Bot Chat'
      }
    })
    $selectedStoredSessionId.set('b1')
    requestSessionResume('b1', { connectionId, profile: 'mini-w' })
    uninstall = installBrowserTabTitle()

    expect($browserTabAgent.get()).toMatchObject({ connectionId, ownerLabel: 'Research Assistant', profile: 'mini-w' })
    expect(document.title).toMatch(/^Research Assistant/)
  })

  it('captions a messaging session that the recents list does not carry', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setMessagingSessions([row({ id: 'm1', source: 'telegram', title: 'Telegram chat' })])
    $selectedStoredSessionId.set('m1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Telegram chat – Hermes')
  })

  it('names a routine run of another agent, and follows a rename and a switch', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const run = row({ connection_id: 'local', id: 'c1', profile: 'writer', source: 'cron', title: 'Morning digest' })
    $cronSessions.set([run])
    setMessagingSessions([row({ connection_id: 'local', id: 'm1', source: 'signal', title: 'Family' })])
    $selectedStoredSessionId.set('c1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Morning digest – writer')

    $cronSessions.set([{ ...run, title: 'Evening digest' }])
    expect(document.title).toBe('Evening digest – writer')

    $selectedStoredSessionId.set('m1')
    expect(document.title).toBe('Family – Hermes')

    $selectedStoredSessionId.set(null)
    expect(document.title).toBe('Hermes')
  })

  it("never shows the title of another agent's or machine's chat with the same id", () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const copy = (connection_id: string, profile: string, title: string) =>
      row({ connection_id, id: 'same', profile, source: 'telegram', title })
    setMessagingSessions([copy('local', 'default', 'Mine'), copy('local', 'writer', 'Drafts')])
    setSessions([copy('studio', 'default', 'Studio plan')])
    const dispose = registry.register({ area: 'panes', id: 'session-tile:same', render: () => null })
    $sessionTiles.set([{ ownerRoute: { connectionId: 'local', profile: 'writer' }, storedSessionId: 'same' }])
    $selectedStoredSessionId.set('same')
    $layoutTree.set(group(['workspace', 'session-tile:same'], { active: 'session-tile:same' }))
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Drafts – writer')

    // Its own row is gone: no name rather than a namesake's.
    setMessagingSessions([copy('local', 'default', 'Mine')])
    expect(document.title).toBe('writer')
    dispose()
  })

  describe.each(['main', 'second'] as const)('two copies of one chat id, shown in the %s tab', tab => {
    const LISTS = { cron: $cronSessions, telegram: $messagingSessions }
    let dispose = () => {}
    afterEach(() => dispose())

    const scopeOf = (profile: string) => ({
      ownerRoute: { connectionId: 'local', profile },
      workspaceMode: 'bots' as const,
      workspaceOwnerKey: `bot:local::${profile}`,
      workspaceTabTitle: 'Bot Chat'
    })

    /** `shown` is the copy on screen; Bot Mode remembers the same id as `botOf`'s own chat. */
    const show = (
      source: keyof typeof LISTS,
      titles: Record<string, null | string>,
      shown: null | string,
      botOf: string
    ) => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      LISTS[source].set(
        Object.entries(titles).map(([profile, title]) =>
          row({ connection_id: 'local', id: 'same', preview: null, profile, source, title })
        )
      )
      setWorkspaceOwnerLabel(`bot:local::${botOf}`, `${botOf} bot`)
      setWorkspaceOwnerChats(`bot:local::${botOf}`, ['same'])
      $botChatScopes.set({ same: scopeOf(botOf) })
      const ownerRoute = shown ? { connectionId: 'local', profile: shown } : undefined
      $selectedStoredSessionId.set(tab === 'main' ? 'same' : 'other')

      if (tab === 'second') {
        dispose = registry.register({ area: 'panes', id: 'session-tile:same', render: () => null })
        $sessionTiles.set([{ ownerRoute, storedSessionId: 'same' }])
        $layoutTree.set(group(['workspace', 'session-tile:same'], { active: 'session-tile:same' }))
      } else if (ownerRoute) {
        requestSessionResume('same', ownerRoute)
      }

      uninstall = installBrowserTabTitle()
    }

    describe.each(['telegram', 'cron'] as const)('%s', source => {
      it.each([
        ['default', 'writer', 'Hermes'],
        ['writer', 'default', 'writer']
      ])('shows %s, not the Bot Chat of %s', (shown, other, name) => {
        show(source, { [other]: 'Other', [shown]: 'Mine' }, shown, other)
        expect(document.title).toBe(`Mine – ${name}`)
        expect($browserTabAgent.get()).toEqual({ connectionId: 'local', ownerLabel: undefined, profile: shown })

        // Untitled: no name, and not the other's either.
        LISTS[source].set(LISTS[source].get().map(chat => (chat.profile === shown ? { ...chat, title: null } : chat)))
        expect(document.title).toBe(name)
      })

      it('shows the Bot Chat of the agent it is, by that name alone', () => {
        show(source, { default: 'Other', writer: 'Bot Chat' }, 'writer', 'writer')
        expect(document.title).toBe('writer bot')
      })

      it("shows the window's agent and no name while it is unknown which copy it is", () => {
        show(source, { reviewer: 'Other', writer: 'Mine' }, null, 'writer')
        expect(document.title).toBe('Hermes')
        expect($browserTabAgent.get().profile).toBe('default')
      })
    })
  })

  it('names the group chat in front, not the private chat behind it', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', profile: 'writer', title: 'Draft essay' })])
    $selectedStoredSessionId.set('s1')
    const pane = 'plugin-workspace:hermes-bots:group:harbor-crew'
    const dispose = registry.register({ area: 'panes', id: pane, render: () => null, title: 'Harbor crew' })
    const zone = group(['workspace', pane], { active: pane })
    $layoutTree.set(zone)
    noteActiveTreeGroup(zone.id)
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Harbor crew – Hermes')
    dispose()
  })

  describe('a chat covered by something else', () => {
    const room = 'plugin-workspace:hermes-bots:group:harbor-crew'
    const pageTab = 'route-tile:/artifacts'
    let dispose: (() => void)[] = []

    beforeEach(() => {
      dispose = ['workspace', 'session-tile:t1', pageTab, room].map(id =>
        registry.register({ area: 'panes', id, render: () => null, title: id === room ? 'Harbor crew' : id })
      )
    })

    afterEach(() => dispose.forEach(undo => undo()))

    const open = {
      group: () => {
        const zone = group(['workspace', room], { active: room })
        $layoutTree.set(zone)
        noteActiveTreeGroup(zone.id)
        setMessagingSessions([row({ connection_id: 'local', id: 'c1', profile: 'writer', title: 'Behind the group' })])
      },
      routine: () => {
        $layoutTree.set(group(['workspace'], { active: 'workspace' }))
        $cronSessions.set([
          row({ connection_id: 'local', id: 'c1', profile: 'writer', source: 'cron', title: 'Digest' })
        ])
      },
      telegram: () => {
        $layoutTree.set(group(['workspace'], { active: 'workspace' }))
        setMessagingSessions([
          row({ connection_id: 'local', id: 'c1', profile: 'writer', source: 'telegram', title: 'Family' })
        ])
      }
    }

    it.each([
      ['telegram', 'Family – writer', 'writer'],
      ['routine', 'Digest – writer', 'writer'],
      ['group', 'Harbor crew – Hermes', 'default']
    ] as const)('is not named by the tab: %s', (kind, title, profile) => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      $selectedStoredSessionId.set('c1')
      open[kind]()
      uninstall = installBrowserTabTitle()
      expect(document.title).toBe(title)

      for (const page of ['/settings', '/cron', '/profiles']) {
        syncWorkspaceRoute(page)
        expect([page, document.title, $browserTabAgent.get().profile]).toEqual([page, 'Hermes', 'default'])

        syncWorkspaceRoute('/c1')
        expect([page, document.title, $browserTabAgent.get().profile]).toEqual([page, title, profile])
      }
    })

    it.each(['/artifacts', '/messaging'])('is not named while %s takes its pane', page => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      $selectedStoredSessionId.set('c1')
      open.telegram()
      uninstall = installBrowserTabTitle()

      syncWorkspaceRoute(page)
      expect(document.title).toBe('Hermes')

      syncWorkspaceRoute('/c1')
      expect(document.title).toBe('Family – writer')
    })

    it('is not named behind a page tab or a preview, and is again beside one', () => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      $selectedStoredSessionId.set('c1')
      open.telegram()
      uninstall = installBrowserTabTitle()

      const covering = group(['workspace', pageTab], { active: pageTab })
      $layoutTree.set(covering)
      noteActiveTreeGroup(covering.id)
      expect(document.title).toBe('Hermes')

      const beside = group([pageTab], { active: pageTab })
      $layoutTree.set(split('row', [group(['workspace'], { active: 'workspace' }), beside]))
      noteActiveTreeGroup(beside.id)
      expect(document.title).toBe('Family – writer')
    })

    it('leaves the name to the half being worked in when main shows a page', () => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      setMessagingSessions([
        row({ connection_id: 'local', id: 'c1', title: 'Family' }),
        row({ connection_id: 'local', id: 't1', profile: 'writer', title: 'Boat repairs' })
      ])
      $sessionTiles.set([{ ownerRoute: { connectionId: 'local', profile: 'writer' }, storedSessionId: 't1' }])
      $selectedStoredSessionId.set('c1')
      const main = group(['workspace'], { active: 'workspace' })
      const tile = group(['session-tile:t1'], { active: 'session-tile:t1' })
      $layoutTree.set(split('row', [main, tile]))
      noteActiveTreeGroup(main.id)
      uninstall = installBrowserTabTitle()
      expect(document.title).toBe('Family – Hermes')

      syncWorkspaceRoute('/artifacts')
      expect(document.title).toBe('Hermes')

      noteActiveTreeGroup(tile.id)
      expect(document.title).toBe('Boat repairs – writer')

      syncWorkspaceRoute('/settings')
      expect(document.title).toBe('Hermes')

      syncWorkspaceRoute('/artifacts')
      noteActiveTreeGroup(main.id)
      syncWorkspaceRoute('/c1')
      expect(document.title).toBe('Family – Hermes')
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

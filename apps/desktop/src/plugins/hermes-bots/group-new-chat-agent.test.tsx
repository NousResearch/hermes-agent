import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { SimplifiedNewSession } from '@/app/chat/sidebar/simplified-new-session'
import { runNewSessionCommand } from '@/app/session/new-session-command'
import { findGroupOfPane, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { $layoutTree, noteActiveTreeGroup, setTreeGroupMinimized } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { SessionInfo } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import * as profile from '@/store/profile'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { stubResizeObserver } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { publishCanonicalGroup } from './canonical-group-registry'
import { openGroupChat } from './group-chat-view'
import { closeGroupChatMainTab } from './group-panes'

const LOCAL = { connectionId: 'local', profile: 'default' }
const STUDIO = { connectionId: 'studio', profile: 'default' }

let opened: string[] = []
let dispose = () => {}

/** The window works on `machine` and shows `tree`; its main chat is on `chat`'s machine. */
function showWindow(machine: typeof LOCAL, chat: typeof LOCAL, tree: LayoutNode) {
  const sessions: SessionInfo[] = [
    makeSessionInfo({ connection_id: chat.connectionId, id: 'last-chat', profile: chat.profile })
  ]
  const tile = 'session-tile:last-chat'
  dispose = registry.registerMany([
    {
      area: 'panes',
      data: { placement: 'left' },
      id: 'sessions',
      render: () => <SimplifiedNewSession sessions={sessions} />
    },
    { area: 'panes', data: { placement: 'main' }, id: 'workspace', render: () => <div>Chat</div> },
    { area: 'panes', data: { placement: 'main' }, id: tile, render: () => <div>Chat in a split</div> }
  ])
  $connection.set({ connectionId: machine.connectionId } as typeof $connection.value)
  $apiRequestScope.set(machine)
  $selectedStoredSessionId.set('last-chat')
  $layoutTree.set(tree)
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
}

async function openGroup(name: string, origin: 'key' | 'name') {
  opened.push(name)
  await act(async () => openGroupChat(name, origin))
}

/** Where the shortcut and the button start a chat. */
function starts() {
  vi.mocked(profile.newSessionInAgent).mockClear()
  act(() => runNewSessionCommand())
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))

  return vi.mocked(profile.newSessionInAgent).mock.calls.map(([route]) => route)
}

beforeEach(() => {
  stubResizeObserver()
  $shellChoice.set(true)
  profile.$profiles.set([{ is_default: true, name: 'default' }] as typeof profile.$profiles.value)
  $fleetRoster.set({
    agents: [
      { ...LOCAL, connectionKind: 'local', connectionLabel: 'This device', handle: 'default' },
      { ...STUDIO, connectionKind: 'remote', connectionLabel: 'Studio', handle: 'studio::default' }
    ],
    primaryConnectionId: 'local',
    sources: []
  } as unknown as typeof $fleetRoster.value)
  vi.spyOn(profile, 'newSessionInAgent').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  opened.forEach(closeGroupChatMainTab)
  opened = []
  dispose()
  noteActiveTreeGroup(null)
  $layoutTree.set(null)
  $selectedStoredSessionId.set(null)
  $connection.set(null)
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  profile.$profiles.set([])
  $shellChoice.set(false)
  vi.restoreAllMocks()
})

it('a group opened by name beside a chat in another split starts New chat on the machine its room resolved to', async () => {
  const room = { members: [], name: 'Team', room_id: 'room' }
  showWindow(
    STUDIO,
    LOCAL,
    split('row', [group(['sessions']), group(['workspace']), group(['session-tile:last-chat'], { id: 'split' })])
  )
  act(() => noteActiveTreeGroup('split'))
  expect(starts()).toEqual([LOCAL, LOCAL])
  publishCanonicalGroup(STUDIO, 'Team', { authority: STUDIO, room }, 'name')
  await openGroup('Team', 'name')
  expect(starts()).toEqual([STUDIO, STUDIO])
})

it('a group whose split is minimized leaves New chat to the chat still on screen', async () => {
  const key = 'canonical:studio:default:room'
  const pane = 'plugin-workspace:hermes-bots:group:canonical-studio-default-room'
  showWindow(LOCAL, LOCAL, split('row', [group(['sessions']), group(['workspace'])]))
  await openGroup(key, 'key')
  expect(findGroupOfPane($layoutTree.get()!, pane)).toBeTruthy()
  act(() => {
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group([pane], { id: 'room' })]))
    noteActiveTreeGroup('room')
  })
  expect(starts()).toEqual([STUDIO, STUDIO])
  act(() => setTreeGroupMinimized('room', true))
  expect(starts()).toEqual([LOCAL, LOCAL])
})

it('a group on an SSH machine the roster does not list keeps its exact agent, sidebar on screen or not', async () => {
  const pinned = { ...STUDIO, targetProfile: 'research' }
  $fleetRoster.set(null)
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'studio', kind: 'ssh', label: 'Studio', remoteProfile: 'research' }
    ],
    primary: 'local'
  } as unknown as typeof $connectionsRegistry.value)
  showWindow(LOCAL, LOCAL, split('row', [group(['sessions']), group(['workspace'])]))
  await openGroup('canonical:studio:default:room', 'key')
  expect(starts()).toEqual([pinned, pinned])
  act(() => $layoutTree.set(findGroupOfPane($layoutTree.get()!, 'workspace')))
  expect(screen.queryByRole('button', { name: 'New session' })).toBeNull()
  vi.mocked(profile.newSessionInAgent).mockClear()
  act(() => runNewSessionCommand())
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith(pinned)
})

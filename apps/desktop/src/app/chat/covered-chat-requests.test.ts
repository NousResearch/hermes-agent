// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $expandedPane, toggleExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearAllPrompts, replayPendingApproval } from '@/store/prompts'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'
import { $userRequest } from '@/store/session-card-wait'
import { $sessionStates, $sessionTiles } from '@/store/session-states'

import { watchCoveredChatRequests } from './covered-chat-requests'

const PAGE = 'preview-tile:url:1'
const ROOM = 'plugin-workspace:hermes-bots:group:room'
const PANES = ['workspace', 'session-tile:beside', 'session-tile:behind', ROOM, PAGE]

const state = (id: string, needsInput: boolean) => ({ ...createClientSessionState(id), needsInput })
const publish = (id: string, needsInput: boolean) =>
  $sessionStates.set({ ...$sessionStates.get(), [id]: state(id, needsInput) })
const grown = () => $expandedPane.get() !== null
const grow = () => !grown() && toggleExpandedPane(PAGE, () => false)

const request = (id: string, sessionId: string) =>
  rememberServerRequest({
    fail: vi.fn(),
    id,
    method: 'anything',
    params: { session_id: sessionId },
    respond: vi.fn()
  } as never)

let disposers: (() => void)[] = []
watchCoveredChatRequests()

beforeEach(() => {
  disposers = PANES.map(id => registry.register({ area: 'panes', id, render: () => null }))
  $layoutTree.set(
    split('row', [
      group(['workspace']),
      group(['session-tile:beside', 'session-tile:behind'], { active: 'session-tile:beside' }),
      group([ROOM]),
      group([PAGE])
    ])
  )
  $activeSessionId.set('main')
  $sessionTiles.set([
    { runtimeId: 'beside-run', storedSessionId: 'beside' },
    { runtimeId: 'behind-run', storedSessionId: 'behind' }
  ])
  $sessionStates.set({})
  grow()
})

afterEach(() => {
  disposers.forEach(dispose => dispose())
  $expandedPane.set(null)
  $sessionStates.set({})
  $sessionTiles.set([])
  $layoutTree.set(null)
  resetServerRequestsForTests()
  clearAllPrompts()
})

it.each(['main', 'beside-run'])('gives the layout back when a covered chat (%s) starts to wait for the user', id => {
  publish(id, false)
  expect(grown()).toBe(true)
  publish(id, true)
  expect(grown()).toBe(false)
})

it('stays for a chat behind another tab or not open', () => {
  publish('behind-run', true)
  publish('elsewhere', true)
  expect(grown()).toBe(true)
})

it('may be expanded over a waiting chat, until that chat asks for something new', () => {
  request('first', 'main')
  publish('main', true)
  grow()
  request('first', 'main')
  publish('main', true)
  expect(grown()).toBe(true)

  request('second', 'main')
  expect(grown()).toBe(false)
})

it('gives the layout back for a card a plugin pane reports, a group chat', () => {
  $userRequest.set({ paneId: ROOM })
  expect(grown()).toBe(false)
})

it('gives the layout back for an approval read back from the gateway, once', async () => {
  const approvals = [{ command: 'rm -rf build', request_id: 'queued' }]
  const gateway = { request: vi.fn(async () => ({ approvals })) } as never

  await replayPendingApproval(gateway, 'main')
  expect(grown()).toBe(false)

  grow()
  await replayPendingApproval(gateway, 'main')
  expect(grown()).toBe(true)
})

it('gives the layout back once a chat that asked early gets its runtime id', () => {
  $sessionTiles.set([{ storedSessionId: 'beside' }])
  publish('late-run', true)
  expect(grown()).toBe(true)

  $sessionTiles.set([{ runtimeId: 'late-run', storedSessionId: 'beside' }])
  expect(grown()).toBe(false)
})

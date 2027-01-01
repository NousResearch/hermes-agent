// @vitest-environment jsdom
import { JSON_RPC_REQUEST_ABANDONED } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { listenPluginRequestScope, pluginRequestScope } from '@/api/plugins'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { createPluginContext } from '@/contrib/plugin'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile, $profilesByConnection } from '@/store/profile'
import { resetServerRequestsForTests } from '@/store/server-requests'
import {
  $activeSessionId,
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  forgetSessionOwnerHintsForSession,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'
import { applySessionsChangeDelta } from '@/store/session-delta-patch'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

// The lists, hints and ids that say whose chat is in front are written one after the other. Between two
// writes nobody is named: that is not a switch to the window's agent.

const getSession = vi.hoisted(() => vi.fn())
vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<Record<string, unknown>>()), getSession }))

// SAFETY: plugin.request reads none of these; handleServerRequest only needs the shape.
const deps = {
  activeSessionIdRef: { current: null },
  sessionInterrupted: () => false,
  sessionStateByRuntimeIdRef: { current: new Map() },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('stored-session')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

const row = (id: string, profile: string, extra: Partial<SessionInfo> = {}) =>
  makeSessionInfo({ connection_id: 'local', id, message_count: 2, profile, title: id, ...extra })

const pane = (id: string) => `session-tile:${id}`
const scope = () => `${pluginRequestScope().connectionId}/${pluginRequestScope().profile}`
let dispose: (() => void)[] = []
let release = () => {}

/** A tool call of `chat` whose handler waits for `release`, then answers with the agent it reaches. */
function start(chat = 'chat') {
  const request = { decline: vi.fn(), fail: vi.fn(), respond: vi.fn() }
  const params = { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: chat }
  handleServerRequest(
    { ...request, connectionId: 'local', id: 'srq-1', method: 'plugin.request', params, profile: 'work' },
    deps,
    chat
  )

  return request
}

async function finish(request: ReturnType<typeof start>) {
  release()
  await vi.waitFor(() =>
    expect(request.respond.mock.calls.length + request.decline.mock.calls.length + request.fail.mock.calls.length).toBe(
      1
    )
  )

  return request.respond.mock.lastCall?.[0] ?? request.fail.mock.lastCall?.[0]
}

/** Compression, as the app is told of it: the running chat's stored id changes. */
function compress(from: string, to: string, runtime = 'rt') {
  publishSessionState(runtime, createClientSessionState(from))
  publishSessionState(runtime, createClientSessionState(to))
}

function openTab() {
  $sessionTiles.set([{ ownerProfile: 'work', runtimeId: 'rt', storedSessionId: 'chat' }])
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group([pane('chat')], { active: pane('chat'), id: 'side' })
    ])
  )
  noteActiveTreeGroup('side')
}

beforeEach(() => {
  setConnection({ connectionId: 'local', mode: 'local' } as never)
  $apiRequestScope.set({ connectionId: 'local', profile: null })
  $sessions.set([row('chat', 'work'), row('home', 'default')])
  $activeSessionId.set('rt')
  $selectedStoredSessionId.set('chat')
  createPluginContext('pen-canvas', off => void dispose.push(off)).onRequest('canvas.run', async request => {
    if (!request.windowServesProfile) {
      return request.decline()
    }

    await new Promise<void>(resolve => (release = resolve))

    return scope()
  })
})

afterEach(() => {
  dispose.forEach(off => off())
  dispose = []
  $sessionTiles.set([])
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $messagingSessions.set([])
  $cronSessions.set([])
  $profilesByConnection.set(new Map())
  clearAllSessionStates()
  forgetSessionOwnerHintsForSession('chat')
  setConnection(null)
  $activeGatewayProfile.set('default')
  $apiRequestScope.set({ connectionId: null, profile: null })
  resetServerRequestsForTests()
})

describe('a plugin request while nothing names the chat in front', () => {
  const updates: [string, () => Promise<unknown> | void, string?][] = [
    [
      'its row moves from the chat list to Messaging',
      () => {
        getSession.mockResolvedValue(row('chat', 'work', { source: 'telegram' }))
        const entry = { connectionId: 'local', deletedIds: new Set<string>(), fullRefresh: false, profile: 'work' }

        return applySessionsChangeDelta([{ ...entry, sessionIds: new Set(['chat']), treeChanged: false }], 'local')
      }
    ],
    [
      'a full refresh publishes one list before the other',
      () => {
        $sessions.set([row('home', 'default')])
        $messagingSessions.set([row('chat', 'work', { source: 'telegram' })])
      }
    ],
    [
      'compression gives it a new id before a row has that id',
      () => {
        compress('chat', 'chat-2')
        $selectedStoredSessionId.set('chat-2')
        $sessions.set([row('home', 'default')])
        $sessions.set([row('chat-2', 'work'), row('home', 'default')])
      },
      'chat-2'
    ],
    [
      'it compresses twice before the first new id comes to the front',
      () => {
        compress('chat', 'chat-2')
        compress('chat-2', 'chat-3')
        $selectedStoredSessionId.set('chat-3')
      },
      'chat-3'
    ],
    [
      'only the owner it was opened with was known, and it compresses',
      () => {
        compress('chat', 'chat-2')
        $selectedStoredSessionId.set('chat-2')
      },
      'chat-2'
    ]
  ]

  it.each(updates)('%s: it runs on, and every call reaches the same agent', async (title, update, after = 'chat') => {
    if (title.startsWith('only the owner')) {
      $sessions.set([])
      setSessionOwnerHint('chat', { connectionId: 'local', profile: 'work' })
    }

    const request = start()
    const reached = new Set([scope()])
    dispose.push(listenPluginRequestScope(() => void reached.add(scope())))
    await update()

    expect($focusedStoredSessionId.get()).toBe(after)
    expect([...reached]).toEqual(['local/work'])
    expect(await finish(request)).toEqual({ ok: true, value: 'local/work' })
  })

  it('its tab is renamed by compression: it runs on', async () => {
    $selectedStoredSessionId.set('home')
    openTab()
    expect($focusedStoredSessionId.get()).toBe('chat')

    const request = start()
    compress('chat', 'chat-2')
    expect($focusedStoredSessionId.get()).toBe('chat-2')
    expect(scope()).toBe('local/work')
    expect(await finish(request)).toEqual({ ok: true, value: 'local/work' })
  })

  it('a request that arrives in the gap reaches the agent of the chat', async () => {
    compress('chat', 'chat-2')
    $selectedStoredSessionId.set('chat-2')
    expect(await finish(start('chat-2'))).toEqual({ ok: true, value: 'local/work' })
  })

  const ends: [string, () => void, string][] = [
    ['another chat comes to the front', () => $selectedStoredSessionId.set('home'), 'local/default'],
    ['a draft comes to the front', () => $selectedStoredSessionId.set(null), 'local/default'],
    ['the new row names another agent', () => $sessions.set([row('chat', 'ops')]), 'local/ops'],
    [
      'the new row names another machine',
      () => $sessions.set([row('chat', 'work', { connection_id: 'studio' })]),
      'studio/work'
    ],
    [
      'a hint names another agent',
      () => setSessionOwnerHint('chat', { connectionId: 'local', profile: 'ops' }),
      'local/ops'
    ],
    [
      'requests move to another machine',
      () => $apiRequestScope.set({ connectionId: 'studio', profile: null }),
      'studio/default'
    ],
    [
      'its agent is deleted or renamed',
      () => $profilesByConnection.set(new Map([['local', [{ name: 'default' }, { name: 'job' }] as never]])),
      'local/default'
    ]
  ]

  it.each(ends)('%s during the gap: it ends at once, and nothing is remembered', async (_, change, now) => {
    const request = start()
    $sessions.set([])
    expect(request.fail).not.toHaveBeenCalled()
    change()
    expect(request.fail).toHaveBeenCalledWith(JSON_RPC_REQUEST_ABANDONED, expect.any(String))
    expect(scope()).toBe(now)
    release()
    await new Promise(resolve => setTimeout(resolve))
    expect(request.respond).not.toHaveBeenCalled()
    expect(request.decline).not.toHaveBeenCalled()
  })

  it('forgets the owner once another chat was in front, also in the other half of a split', () => {
    $selectedStoredSessionId.set('home')
    openTab()
    $sessions.set([row('home', 'ops')])
    expect(scope()).toBe('local/work')

    noteActiveTreeGroup('main')
    expect(scope()).toBe('local/ops')
    noteActiveTreeGroup('side')
    expect(scope()).toBe('local/default')
  })

  it("does not take over the new id of another machine's copy of the chat", () => {
    // Studio's copy, open elsewhere under the same id, is the one that compressed.
    compress('chat', 'studio-chat-2', 'rt-studio')
    $selectedStoredSessionId.set('studio-chat-2')
    expect(scope()).toBe('local/default')
  })
})

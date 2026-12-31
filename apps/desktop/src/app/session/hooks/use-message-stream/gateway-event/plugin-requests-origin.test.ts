// @vitest-environment jsdom
import { JsonRpcGatewayClient, type ServerRequest, type ServerRequestHandler } from '@hermes/shared'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope, HermesGateway } from '@/api/client'
import { pluginRequestScope } from '@/api/plugins'
import { createPluginContext } from '@/contrib/plugin'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  configureGatewayRegistry,
  dispatchPrimaryServerRequest,
  type ScopedServerRequest,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import { resetServerRequestsForTests } from '@/store/server-requests'
import {
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  forgetSessionOwnerHintsForSession,
  setConnection,
  setSessionOwnerHint
} from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

// The gateway names no agent in a plugin request. The window's socket serves every agent, so the app's tag
// is a guess there; which agent's copy of the chat the socket is attached to is not.

// SAFETY: plugin.request reads none of these; handleServerRequest only needs the shape.
const deps = {
  activeSessionIdRef: { current: null },
  sessionInterrupted: () => false,
  sessionStateByRuntimeIdRef: { current: new Map() },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('stored-session')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

const row = (id: string, profile: string) => makeSessionInfo({ connection_id: 'local', id, profile })
let arrive: ServerRequestHandler
let gateway: HermesGateway
let dispose = () => {}

/** A socket attached to `chat` as each of `agents`; its requests carry `tag` unless it knows better. */
async function attach(chat: string, agents: string[], tag: string) {
  gateway = new HermesGateway()
  gateway.onRequest(request => dispatchPrimaryServerRequest(request, tag))
  await gateway.connect('ws://localhost/api/ws?native_dial=fixture&ticket=first')

  for (const profile of agents) {
    await gateway.request('session.resume', { profile, session_id: chat })
  }
}

/** What a tool of `chat` gets while `front` is in front: the agent that answered, or null when refused. */
async function ask(chat: string, front: string): Promise<null | string> {
  $selectedStoredSessionId.set(front)
  const params = { name: 'canvas.run', payload: null, plugin: 'pen-canvas', session_id: chat }
  const request = { decline: vi.fn(), fail: vi.fn(), id: 'srq-1', method: 'plugin.request', params, respond: vi.fn() }
  arrive(request as unknown as ServerRequest)
  await vi.waitFor(() => expect(request.respond.mock.calls.length + request.decline.mock.calls.length).toBe(1))

  return request.respond.mock.lastCall?.[0].value ?? null
}

beforeEach(() => {
  vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
  vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(
    async (_method, params) =>
      ({ execution_generation: 1, prompts: [], revision: 1, session_id: params?.session_id }) as never
  )
  vi.spyOn(JsonRpcGatewayClient.prototype, 'onRequest').mockImplementation(handler => {
    arrive = handler

    return () => {}
  })
  configureGatewayRegistry({
    onEvent: vi.fn(),
    onServerRequest: (request: ScopedServerRequest) => void handleServerRequest(request, deps, null)
  } as never)
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' })
  setConnection({ connectionId: 'local', mode: 'local' } as never)
  $apiRequestScope.set({ connectionId: 'local', profile: null })
  createPluginContext('pen-canvas', off => void (dispose = off)).onRequest('canvas.run', request =>
    request.windowServesProfile ? pluginRequestScope().profile : request.decline()
  )
})

afterEach(() => {
  dispose()
  gateway.close()
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $messagingSessions.set([])
  forgetSessionOwnerHintsForSession('twin')
  setConnection(null)
  setPrimaryGatewayConnection(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  resetServerRequestsForTests()
  vi.restoreAllMocks()
})

const agents = ['default', 'work']

const twins = agents.flatMap(asking =>
  ['shared', "the agent's own"].flatMap(socket =>
    [agents, [...agents].reverse(), ['work'], ['default']].flatMap(rows =>
      [null, ...agents].map(hint => ({ asking, hint, rows, socket }))
    )
  )
)

it.each(twins)(
  "$asking's copy asks on $socket socket, rows $rows, opened as $hint: only its own agent answers",
  async ({ asking, hint, rows, socket }) => {
    $sessions.set([
      ...rows.map(profile => row('twin', profile)),
      row('front-default', 'default'),
      row('front-work', 'work')
    ])
    hint && setSessionOwnerHint('twin', { connectionId: 'local', profile: hint })
    await attach('twin', [asking], socket === 'shared' ? 'default' : asking)

    expect(await ask('twin', 'front-default')).toBe(asking === 'default' ? 'default' : null)
    expect(await ask('twin', 'front-work')).toBe(asking === 'work' ? 'work' : null)
    // The visible copy is the one it was opened as.
    hint && expect(await ask('twin', 'twin')).toBe(asking === hint ? hint : null)
  }
)

it('guesses nothing when the shared socket holds both copies: the request keeps its tag, as before', async () => {
  $sessions.set([row('twin', 'work'), row('front-default', 'default'), row('front-work', 'work')])
  setSessionOwnerHint('twin', { connectionId: 'local', profile: 'work' })
  await attach('twin', agents, 'default')

  expect(await ask('twin', 'twin')).toBeNull()
  expect(await ask('twin', 'front-work')).toBeNull()
  expect(await ask('twin', 'front-default')).toBe('default')
})

it.each(['recent', 'messaging', 'unlisted'])('answers a %s chat of another agent on the shared socket', async list => {
  $sessions.set([row('front-work', 'work'), ...(list === 'recent' ? [row('chat', 'work')] : [])])
  $messagingSessions.set(list === 'messaging' ? [row('chat', 'work')] : [])
  await attach('chat', ['work'], 'default')

  expect(await ask('chat', 'front-work')).toBe('work')
})

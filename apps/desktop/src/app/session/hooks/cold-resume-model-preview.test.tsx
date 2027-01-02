import { useStore } from '@nanostores/react'
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { useEffect, useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { ModelPill } from '@/app/chat/composer/model-pill'
import { ReasoningPill } from '@/app/chat/composer/reasoning-pill'
import type { ChatBarState } from '@/app/chat/composer/types'
import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import type { HermesConnection } from '@/global'
import { getLatestSessionMessages } from '@/hermes'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  setActiveSessionId,
  setConnection,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import type { SessionInfo, SessionResumeResult } from '@/types/hermes'

import { handleSessionInfoEvent, handleSessionUpdatedEvent } from './use-message-stream/gateway-event/session-info'
import type { GatewayEventContext } from './use-message-stream/gateway-event/types'
import { useSessionActions } from './use-session-actions'
import { useSessionStateCache } from './use-session-state-cache'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

type Resume = ReturnType<typeof useSessionActions>['resumeSession']
let cache!: ReturnType<typeof useSessionStateCache>

function ResumeHarness({
  expose,
  requestGateway
}: {
  expose: (resume: Resume) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}) {
  const activeSessionId = useStore($activeSessionId)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const busyRef = useRef(false)
  cache = useSessionStateCache({
    activeSessionId,
    busyRef,
    selectedStoredSessionId,
    setMessages,
    setBusy: vi.fn(),
    setAwaitingResponse: vi.fn()
  })
  const { resumeSession } = useSessionActions({
    ...cache,
    activeSessionId,
    busyRef,
    creatingSessionRef: useRef(false),
    getRouteToken: () => 'resume-preview',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn(),
    requestGateway,
    routedSessionId: null,
    selectedStoredSessionId
  })
  useEffect(() => expose(resumeSession), [expose, resumeSession])

  const model = useStore(PRIMARY_SESSION_VIEW.$model)
  const provider = useStore(PRIMARY_SESSION_VIEW.$provider)
  const controls: ChatBarState['model'] = { canSwitch: true, model, provider, reasoningMenuContent: <div /> }
  const disabled = !activeSessionId

  return (
    <>
      <ModelPill disabled={disabled} model={controls} />
      <ReasoningPill disabled={disabled} model={controls} />
    </>
  )
}

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  setConnection(null)
  setMessages([])
  vi.clearAllMocks()
})

const id = 'saved-chat'
const runtime = 'saved-chat-runtime'

const resumed = (info: SessionResumeResult['info']): SessionResumeResult => ({
  info,
  message_count: 2,
  messages: [],
  messages_omitted: true,
  resumed: id,
  session_id: runtime,
  session_key: id
})

const labels = () => [screen.getByTestId('model-pill').textContent, screen.getByTestId('reasoning-pill').textContent]

async function startColdResume(listedModel: SessionInfo['model'], connection: HermesConnection | null = null) {
  setConnection(connection)
  setSessions([{ id, source: 'gui', model: listedModel, message_count: 2 } as SessionInfo])
  const history = Promise.withResolvers<Awaited<ReturnType<typeof getLatestSessionMessages>>>()
  vi.mocked(getLatestSessionMessages).mockReturnValueOnce(history.promise)
  const reply = Promise.withResolvers<SessionResumeResult>()
  const gateway = vi.fn().mockImplementation(method => (method === 'session.resume' ? reply.promise : {}))
  let resume!: Resume
  render(
    <ResumeHarness
      expose={fn => {
        resume = fn
      }}
      requestGateway={gateway}
    />
  )
  let pending!: Promise<unknown>
  await act(async () => {
    pending = resume(id, true)
  })
  await waitFor(() =>
    expect(gateway).toHaveBeenCalledWith('session.resume', expect.objectContaining({ session_id: id }))
  )
  expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)

  return {
    publish: async (info: SessionResumeResult['info']) => {
      await act(async () => {
        reply.resolve(resumed(info))
      })
    },
    complete: async () => {
      await act(async () => {
        history.resolve({
          messages: [
            { role: 'user', content: 'question', timestamp: 1 },
            { role: 'assistant', content: 'answer', timestamp: 2 }
          ],
          session_id: id
        })
        await pending
      })
    }
  }
}

const info = {
  model: 'gpt-5.4',
  provider: 'custom',
  reasoning_effort: 'high',
  revision: 4,
  stored_session_id: id
}

it.each(['gpt-5', null])('paints confirmed labels with history still loading (list model: %s)', async listed => {
  const flight = await startColdResume(listed)

  await flight.publish(info)

  const duringHistory = labels()
  expect($activeSessionId.get()).toBeNull()
  expect(screen.getByTestId('model-pill').hasAttribute('disabled')).toBe(true)
  expect(screen.getByTestId('reasoning-pill').hasAttribute('disabled')).toBe(true)
  await flight.complete()
  expect($activeSessionId.get()).toBe(runtime)
  expect(labels()).toEqual(['GPT-5.4', 'High'])
  expect(duringHistory).toEqual(labels())
})

// Opening an unread chat marks it read. That write raises the chat's revision and can overtake the reply.
it('keeps the labels of a reply that a change of something else overtook', async () => {
  const flight = await startColdResume('gpt-5')

  await act(async () => {
    handleSessionUpdatedEvent({
      deps: cache,
      event: { type: 'session.updated' },
      payload: { operation: 'sidebar', revision: 5, session_id: runtime, unread: false },
      sessionId: runtime
    } as unknown as GatewayEventContext)
  })
  await flight.publish(info)
  await flight.complete()

  expect($activeSessionId.get()).toBe(runtime)
  expect(labels()).toEqual(['GPT-5.4', 'High'])
  expect(cache.sessionStateByRuntimeIdRef.current.get(runtime)?.revision).toBe(5)
})

it('fills only the missing model when newer settings overtook the reply too', async () => {
  const flight = await startColdResume('gpt-5')
  const deps = {
    ...cache,
    activeSessionIdRef: { current: null },
    lastCwdInfoSessionRef: { current: null },
    queryClient: new QueryClient(),
    scheduleSessionsRefresh: vi.fn()
  }

  const receive = (handle: (ctx: GatewayEventContext) => boolean, type: string, payload: Record<string, unknown>) =>
    act(async () => {
      handle({
        deps,
        event: { type },
        explicitSid: runtime,
        fromActiveSource: () => true,
        isActiveEvent: false,
        payload,
        sessionId: runtime
      } as unknown as GatewayEventContext)
    })

  await receive(handleSessionUpdatedEvent, 'session.updated', {
    operation: 'sidebar',
    revision: 5,
    session_id: runtime
  })
  // Another window turns fast mode off and lowers the effort before the older reply arrives.
  await receive(handleSessionInfoEvent, 'session.info', {
    fast: false,
    reasoning_effort: 'low',
    reasoning_effort_wire: 'low',
    revision: 5,
    service_tier: ''
  })
  await flight.publish({ ...info, fast: true, reasoning_effort_wire: 'high', service_tier: 'priority' })
  await flight.complete()

  expect(labels()).toEqual(['GPT-5.4', 'Low'])
  expect(cache.sessionStateByRuntimeIdRef.current.get(runtime)).toMatchObject({
    fast: false,
    model: 'gpt-5.4',
    provider: 'custom',
    reasoningEffort: 'low',
    reasoningEffortWire: 'low',
    revision: 5,
    serviceTier: ''
  })
})

it('keeps the labels provisional when the reply does not identify the selected chat', async () => {
  const flight = await startColdResume('gpt-5')
  const provisional = labels()

  await flight.publish({ ...info, stored_session_id: 'other-chat' })

  expect(labels()).toEqual(provisional)
  expect($activeSessionId.get()).toBeNull()
  await flight.complete()
})

it('does not guess the effort when the cold resume reply omits it', async () => {
  const flight = await startColdResume('gpt-5')
  const provisional = labels()

  await flight.publish({ ...info, reasoning_effort: undefined })

  expect(labels()).toEqual(provisional)
  expect($activeSessionId.get()).toBeNull()
  await flight.complete()
})

it('never paints a late acknowledgement after a user has selected another chat', async () => {
  const flight = await startColdResume('gpt-5')

  await act(async () => setSelectedStoredSessionId('other-chat'))
  const provisional = labels()

  await flight.publish(info)

  expect(labels()).toEqual(provisional)
  expect($activeSessionId.get()).toBeNull()
  await flight.complete()
})

it('drops the preview when the active gateway profile changes during history', async () => {
  const flight = await startColdResume('gpt-5')
  const previousProfile = $activeGatewayProfile.get()
  const provisional = labels()

  try {
    await flight.publish(info)
    expect(labels()).toEqual(['GPT-5.4', 'High'])

    await act(async () => $activeGatewayProfile.set('another-test-profile'))

    expect(labels()).toEqual(provisional)
    expect($activeSessionId.get()).toBeNull()
    await flight.complete()
  } finally {
    await act(async () => $activeGatewayProfile.set(previousProfile))
  }
})

it('keeps the same backend preview across a window chrome update but drops it on a backend switch', async () => {
  const connection: HermesConnection = {
    baseUrl: 'http://127.0.0.1:40101',
    isFullscreen: false,
    logs: [],
    mode: 'local',
    nativeOverlayWidth: 0,
    token: '',
    windowButtonPosition: null,
    wsUrl: 'ws://127.0.0.1:40101'
  }
  const flight = await startColdResume('gpt-5', connection)
  const provisional = labels()

  await flight.publish(info)
  expect(labels()).toEqual(['GPT-5.4', 'High'])

  await act(async () => setConnection({ ...connection, isFullscreen: true }))
  expect(labels()).toEqual(['GPT-5.4', 'High'])

  await act(async () => setConnection({ ...connection, baseUrl: 'http://127.0.0.1:40102' }))
  expect(labels()).toEqual(provisional)
  await flight.complete()
})

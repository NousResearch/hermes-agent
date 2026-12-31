import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  $queuedPromptsBySession,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  MAX_AUTO_DRAIN_ATTEMPTS
} from '@/store/composer-queue'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessions, forgetSessionOwnerHintsForSession, setSessionOwnerHint, setSessionsLoading } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

import { useBackgroundQueueDrain } from './use-background-queue-drain'
import { actRender, Harness, type HarnessHandle } from './use-prompt-actions/index-test-utils'
import type { SubmitTextOptions } from './use-prompt-actions/utils'

const route = vi.hoisted(() => ({ open: false }))

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  gatewayRouteState: () => ({ gateway: null, key: 'remote-a', open: route.open })
}))

const CHAT = 'recipes-chat'

beforeEach(() => {
  vi.useFakeTimers()
  route.open = false
  setSessionsLoading(false)
  setSessionOwnerHint(CHAT, { connectionId: 'remote-a', profile: 'default' })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  $connectionsRegistry.set(null)
  $queuedPromptsBySession.set({})
  window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
  $sessions.set([])
  setSessionsLoading(true)
  forgetSessionOwnerHintsForSession(CHAT)
  clearNotifications()
  clearAllSessionStates()
})

const mount = (
  submitText: (text: string, options?: SubmitTextOptions) => Promise<boolean>,
  runtimes = new Map<string, string>()
) =>
  renderHook(
    ({ selected }) =>
      useBackgroundQueueDrain({
        enabled: true,
        runtimeIdByStoredSessionIdRef: { current: runtimes },
        selectedStoredSessionId: selected,
        submitText
      }),
    { initialProps: { selected: 'another-chat' } }
  )

// Step by step: a retry tick renders before the next one is scheduled.
async function pass(ms: number) {
  for (let at = 0; at < ms; at += 5_000) {
    await act(async () => void (await vi.advanceTimersByTimeAsync(5_000)))
  }
}

async function reconnect() {
  route.open = true
  await act(async () => noteGatewaySocketState())
}

const endTurn = () => act(async () => publishSessionState('rt-recipes', createClientSessionState(CHAT, [])))

// #178324: the messages outlived a night offline but gave up in its first seconds, or on the first busy answer after it.
it('holds a queue while its machine is away, then sends it once when the turn running there has ended', async () => {
  enqueueQueuedPrompt(CHAT, { text: 'lentil soup', attachments: [] })
  enqueueQueuedPrompt(CHAT, { text: 'apple cake', attachments: [] })
  let running = true

  const submitText = vi.fn(async (_text: string, options?: SubmitTextOptions) => {
    // As the real submit answers a busy refusal: the chat stays marked as running.
    if (running) {
      options?.onNotTaken?.()
      publishSessionState('rt-recipes', { ...createClientSessionState(CHAT, []), busy: true })
    }

    return !running
  })

  mount(submitText)
  await pass(10 * 60_000)
  expect(submitText).not.toHaveBeenCalled()

  await reconnect()

  // One refusal more than the budget, each tried again only when that turn ends.
  for (let refusals = 1; refusals <= MAX_AUTO_DRAIN_ATTEMPTS + 1; refusals += 1) {
    expect(submitText).toHaveBeenCalledTimes(refusals)
    await pass(60_000)
    expect(submitText).toHaveBeenCalledTimes(refusals)
    running = refusals <= MAX_AUTO_DRAIN_ATTEMPTS
    await endTurn()
  }

  expect($notifications.get()).toEqual([])
  expect(submitText).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS + 2)
  expect(submitText).toHaveBeenLastCalledWith('lentil soup\n\napple cake', expect.anything())
  expect(getQueuedPrompts(CHAT)).toEqual([])
})

it('browsing other chats while a machine is away neither tries its queue nor leaves a timer', async () => {
  enqueueQueuedPrompt(CHAT, { text: 'lentil soup', attachments: [] })
  const submitText = vi.fn(async () => false)
  const { rerender } = mount(submitText)

  for (let chat = 0; chat < 10; chat += 1) {
    rerender({ selected: `chat-${chat}` })
    await act(async () => void (await vi.advanceTimersByTimeAsync(1_100)))
  }

  await pass(60_000)
  expect(submitText).not.toHaveBeenCalled()
  expect(vi.getTimerCount()).toBe(0)
})

it('dials an idle machine from an extra window, which keeps no machine connected', async () => {
  window.history.replaceState(null, '', '/?peer=1')

  try {
    enqueueQueuedPrompt(CHAT, { text: 'lentil soup', attachments: [] })
    const submitText = vi.fn(async () => true)
    mount(submitText)
    await pass(5_000)

    expect(submitText).toHaveBeenCalledTimes(1)
    expect(getQueuedPrompts(CHAT)).toEqual([])
  } finally {
    window.history.replaceState(null, '', '/')
  }
})

it('never wakes a sleeping Cloud machine for a queue; the user\'s own Send does', async () => {
  $connectionsRegistry.set({
    connections: [{ cloudAccountId: 'acct', cloudMachineId: 'm-1', id: 'remote-a', kind: 'cloud', label: 'Studio' }],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  } as unknown as DesktopConnectionsRegistry)

  const wakes: unknown[] = []

  vi.stubGlobal('hermesDesktop', {
    getConnectionFor: async (request: { wake?: boolean }) => {
      wakes.push(request.wake)
      throw new Error('no network')
    }
  })

  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      getRuntimeIdForStoredSession={() => 'rt-recipes'}
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={async () => Promise.reject(new Error('ambient'))}
      runtimeIdByStoredSessionIdRef={{ current: new Map([[CHAT, 'rt-recipes']]) }}
      storedSessionId="another-chat"
    />
  )

  const entry = enqueueQueuedPrompt(CHAT, { text: 'lentil soup', attachments: [] })!
  mount((text, options) => handle!.submitText(text, options), new Map([[CHAT, 'rt-recipes']]))
  await pass(60_000)
  expect(wakes).toEqual([])

  // The machine fell asleep between the queue's own check and its send.
  const send = { fromQueue: true, sessionId: 'rt-recipes', storedSessionId: CHAT, submission_id: entry.id }
  expect(await handle!.submitText('lentil soup', { ...send, automatic: true })).toBe(false)
  expect(wakes).toEqual([])

  await handle!.submitText('lentil soup', send)
  expect(wakes).toContain(true)
  expect(getQueuedPrompts(CHAT)).toHaveLength(1)
})

it('never repeats a send that may have arrived, and still sends what is queued after it', async () => {
  route.open = true
  enqueueQueuedPrompt(CHAT, { text: 'lentil soup', attachments: [] })

  const submitText = vi.fn(async (text: string, options?: SubmitTextOptions) => {
    if (text !== 'lentil soup') {
      return true
    }

    options?.onResendUnsafe?.()

    return false
  })

  mount(submitText)
  await pass(10 * 60_000)

  expect(submitText).toHaveBeenCalledTimes(1)
  expect(getQueuedPrompts(CHAT)).toMatchObject([{ text: 'lentil soup', deliveryUnknown: true }])

  act(() => void enqueueQueuedPrompt(CHAT, { text: 'apple cake', attachments: [] }))
  await pass(60_000)

  expect(submitText.mock.calls.map(([text]) => text)).toEqual(['lentil soup', 'apple cake'])
  expect(getQueuedPrompts(CHAT).map(entry => entry.text)).toEqual(['lentil soup'])
})

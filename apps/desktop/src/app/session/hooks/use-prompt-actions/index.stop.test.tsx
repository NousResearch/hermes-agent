import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { USER_STOP } from '@/api/pending-stops'
import { getLatestSessionMessages } from '@/hermes'
import { textPart } from '@/lib/chat-messages'
import {
  $queuedPromptsBySession,
  parkQueuedPrompts,
  reconcileOwnerQueueHold,
  unparkQueuedPrompts
} from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $busy, setMessages } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

const seed = [
  { id: 'u1', parts: [textPart('first')], role: 'user' as const, timestamp: 0 },
  { id: 'a1', parts: [textPart('reply')], role: 'assistant' as const, timestamp: 1 }
]

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  vi.mocked(getLatestSessionMessages).mockImplementation(async () => ({ messages: [], session_id: 'session' }))
  $busy.set(false)
  setMessages(seed as never)
})

afterEach(() => {
  cleanup()
  clearNotifications()
  setMessages([])
  $busy.set(false)
  $queuedPromptsBySession.set({})
  unparkQueuedPrompts(RUNTIME_SESSION_ID)
  vi.restoreAllMocks()
})

async function mountRunning(requestGateway: ReturnType<typeof vi.fn>): Promise<HarnessHandle> {
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway as never}
      seedMessages={seed}
    />
  )
  await handle!.submitText('keep working')
  handle!.handleEvent({ type: 'message.start', session_id: RUNTIME_SESSION_ID, payload: {} })
  handle!.handleEvent({ type: 'message.delta', session_id: RUNTIME_SESSION_ID, payload: { text: 'still going' } })

  return handle!
}

describe('main chat Stop', () => {
  it('reads running again with a Retry when the gateway refuses the Stop', async () => {
    let refuse = true

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.interrupt' && refuse) {
        throw new Error('gateway unreachable')
      }

      return {} as never
    })

    const handle = await mountRunning(requestGateway)

    await handle.cancelRun()

    // The agent never stopped: the turn must not read stopped (or accept no more of its stream).
    expect(handle.state()).toMatchObject({ busy: true, interrupted: false })
    expect($busy.get()).toBe(true)

    const toast = $notifications.get().at(-1)

    expect(toast?.action?.label).toBe('Retry')

    refuse = false
    toast?.action?.onClick()
    await vi.waitFor(() => expect(handle.state()).toMatchObject({ busy: false, interrupted: true }))
  })

  it('marks Stop without parking an empty queue only for an owner that understands holds', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)
    const handle = await mountRunning(requestGateway)

    reconcileOwnerQueueHold(RUNTIME_SESSION_ID, false)
    await handle.cancelRun()

    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', {
      session_id: RUNTIME_SESSION_ID,
      hold_queue: false,
      [USER_STOP]: true
    })
  })

  it('asks an owner that holds its queue to hold it when the Stop parked the queue', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)
    const handle = await mountRunning(requestGateway)

    $queuedPromptsBySession.set({
      [RUNTIME_SESSION_ID]: [{ attachments: [], id: 'adm-1', queuedAt: 0, serverStatus: 'queued', text: 'next' }]
    })
    // The owner's pending snapshots carry `queue_held`, so it can hold its FIFO on a Stop.
    reconcileOwnerQueueHold(RUNTIME_SESSION_ID, false)
    expect(parkQueuedPrompts(RUNTIME_SESSION_ID)).toBe(true)

    await handle.cancelRun()

    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', {
      session_id: RUNTIME_SESSION_ID,
      hold_queue: true,
      [USER_STOP]: true
    })
  })

  it("sends Send now's interrupt unmarked, so a reconnect never replays it as the person's Stop", async () => {
    const requestGateway = vi.fn(async (_method: string, _params: Record<string, unknown>) => ({}) as never)
    const handle = await mountRunning(requestGateway)

    await handle.cancelRun('advance')

    const [, params] = requestGateway.mock.calls.find(([method]) => method === 'session.interrupt')!

    expect(params).toEqual({ session_id: RUNTIME_SESSION_ID })
    expect(USER_STOP in params).toBe(false)
  })

  it('leaves a turn that settled while its Stop was pending settled when that Stop is refused', async () => {
    let refuse: (error: Error) => void = () => undefined

    const requestGateway = vi.fn((method: string) =>
      method === 'session.interrupt'
        ? new Promise<never>((_resolve, reject) => (refuse = reject))
        : Promise.resolve({} as never)
    )

    const handle = await mountRunning(requestGateway)
    const stopping = handle.cancelRun()

    handle.handleEvent({ type: 'message.complete', session_id: RUNTIME_SESSION_ID, payload: { text: 'done' } } as never)
    refuse(new Error('gateway unreachable'))
    await stopping

    // The reply finished: a late refusal must not read it running again (or reopen its stream).
    expect(handle.state()).toMatchObject({ busy: false, streamId: null })
  })

  it('binds a refused Stop and its Retry to the chat it stopped, not the chat now in front', async () => {
    let refuse: (error: Error) => void = () => undefined
    let pending = true

    const requestGateway = vi.fn((method: string, _params?: Record<string, unknown>) => {
      if (method === 'session.interrupt' && pending) {
        pending = false

        return new Promise<never>((_resolve, reject) => (refuse = reject))
      }

      return Promise.resolve({} as never)
    })

    const handle = await mountRunning(requestGateway)
    const stopping = handle.cancelRun()

    // The user switches to another, idle chat before the gateway refuses the Stop.
    handle.activeSessionIdRef.current = 'other-chat'
    $busy.set(false)
    refuse(new Error('gateway unreachable'))
    await stopping

    expect($busy.get()).toBe(false)
    expect(handle.state()).toMatchObject({ busy: true, interrupted: false })

    $notifications.get().at(-1)?.action?.onClick()
    const interrupts = () => requestGateway.mock.calls.filter(([method]) => method === 'session.interrupt')

    await vi.waitFor(() => expect(interrupts()).toHaveLength(2))

    expect(interrupts().map(([, params]) => params?.session_id)).toEqual([RUNTIME_SESSION_ID, RUNTIME_SESSION_ID])
  })

  it('leaves a turn sent while the Stop was pending alone when that Stop is accepted', async () => {
    let accept: (value: never) => void = () => undefined
    let pending = true

    const requestGateway = vi.fn((method: string) => {
      if (method === 'session.interrupt' && pending) {
        pending = false

        return new Promise<never>(resolve => (accept = resolve))
      }

      return Promise.resolve({} as never)
    })

    const handle = await mountRunning(requestGateway)
    const stopping = handle.cancelRun()

    await handle.submitText('a new question')
    handle.handleEvent({ type: 'message.start', session_id: RUNTIME_SESSION_ID, payload: {} })
    expect($busy.get()).toBe(true)

    accept({} as never)
    await stopping

    // The old Stop's answer is not about this turn: it must not read it idle.
    expect($busy.get()).toBe(true)
    expect(handle.state()).toMatchObject({ busy: true })
  })
  // Every order of the refusal against the stopped turn settling and the next turn starting: the
  // Retry stops the turn it was offered for while that turn runs, and is a no-op once it is over.
  it.each([
    [['refuse']],
    [['refuse', 'settle']],
    [['refuse', 'settle', 'next']],
    [['settle', 'refuse']],
    [['settle', 'refuse', 'next']],
    [['settle', 'next', 'refuse']]
  ] satisfies [('next' | 'refuse' | 'settle')[]][])(
    "a refused Stop's Retry stops only the turn it was offered for: %j",
    async steps => {
      let refuse: (error: Error) => void = () => undefined
      let pending = true

      const requestGateway = vi.fn((method: string) => {
        if (method === 'session.interrupt' && pending) {
          pending = false

          return new Promise<never>((_resolve, reject) => (refuse = reject))
        }

        return Promise.resolve({} as never)
      })

      const handle = await mountRunning(requestGateway)
      const stopping = handle.cancelRun()

      for (const step of steps) {
        if (step === 'refuse') {
          refuse(new Error('gateway unreachable'))
          await stopping
        } else if (step === 'settle') {
          handle.handleEvent({
            type: 'message.complete',
            session_id: RUNTIME_SESSION_ID,
            payload: { text: 'done' }
          } as never)
        } else {
          // The owner's drain starts the next queued message.
          handle.handleEvent({ type: 'message.start', session_id: RUNTIME_SESSION_ID, payload: {} })
          handle.handleEvent({ type: 'message.delta', session_id: RUNTIME_SESSION_ID, payload: { text: 'next' } })
        }
      }

      $notifications
        .get()
        .find(note => note.action?.label === 'Retry')
        ?.action?.onClick()
      await new Promise(resolve => setTimeout(resolve, 0))

      const interrupts = requestGateway.mock.calls.filter(([method]) => method === 'session.interrupt')
      const stoppedTurnStillRuns = !steps.includes('settle')

      expect(interrupts).toHaveLength(stoppedTurnStillRuns ? 2 : 1)
    }
  )
})

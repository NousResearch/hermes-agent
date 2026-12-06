import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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

    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', { session_id: RUNTIME_SESSION_ID, hold_queue: true })
  })
})

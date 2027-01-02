import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

afterEach(() => {
  cleanup()
  clearNotifications()
  vi.useRealTimers()
})

it('keeps a handoff open while the gateway waits for the bot to log in', async () => {
  vi.useFakeTimers()
  const calls: { method: string; params?: Record<string, unknown> }[] = []
  let state: Record<string, unknown> = { state: 'pending', waiting: true }

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    calls.push({ method, params })

    return (method === 'handoff.state' ? state : {}) as never
  })

  let handle: HarnessHandle | null = null
  await actRender(
    <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
  )

  const result = handle!.submitText('/handoff telegram')
  await vi.advanceTimersByTimeAsync(2_000)
  expect($notifications.get().filter(n => String(n.message).includes('telegram to log in'))).toHaveLength(1)
  await vi.advanceTimersByTimeAsync(150_000)

  const polls = calls.filter(call => call.method === 'handoff.state')
  // The first poll must suit an older gateway, which refuses the parameter.
  expect(polls[0].params).toEqual({ session_id: RUNTIME_SESSION_ID })
  expect(polls.at(-1)!.params).toEqual({ session_id: RUNTIME_SESSION_ID, wait: true })

  state = { state: 'completed' }
  await vi.advanceTimersByTimeAsync(2_000)
  await result
  expect(calls.some(call => call.method === 'handoff.fail')).toBe(false)
})

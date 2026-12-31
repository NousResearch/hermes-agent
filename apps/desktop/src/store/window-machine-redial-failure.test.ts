// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

// One click on a Cloud machine that fails fast for a real reason (stopped, access lost) is ONE
// attempt: the reason is shown, and nothing redials it again and again for the wake budget. Only a
// cold start (the machine still starting) is retried inside the budget.

const attempts = vi.hoisted(() => ({ count: 0, fail: null as null | (() => void) }))

vi.mock(import('@/store/gateway-reconnect'), async importOriginal => ({
  ...(await importOriginal()),
  reconnectGateway: vi.fn(async () => {
    attempts.count += 1
    attempts.fail?.()
  })
}))

const { notePrimaryDialOutcome } = await import('@/app/gateway/hooks/cloud-primary')
const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { $cloudDialFailures } = await import('@/store/cloud-dial-failure')
const { $notifications, clearNotifications } = await import('@/store/notifications')
const { setGatewayState } = await import('@/store/session')
const { redialParkedCloudWindowMachine } = await import('@/store/window-machine-redial')

afterEach(() => {
  vi.useRealTimers()
  $connectionsRegistry.set(null)
  $cloudDialFailures.set({})
  clearNotifications()
  attempts.count = 0
})

it("a real failure ends the user's one attempt with its reason, no retry storm", async () => {
  vi.useFakeTimers()
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('closed')
  // The primary attempt meets a stopped machine (as use-gateway-boot's attemptReconnect records it).
  attempts.fail = () => {
    notePrimaryDialOutcome(
      new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'),
      'night-owl'
    )
    setGatewayState('closed')
  }

  const done = redialParkedCloudWindowMachine()
  await vi.advanceTimersByTimeAsync(125_000)
  await done

  expect(attempts.count).toBe(1)
  expect($notifications.get().some(notice => notice.kind === 'error' && /is stopped/.test(notice.message ?? ''))).toBe(
    true
  )
})

it('switching the window to another machine ends the old wake: it never reconnects the new one', async () => {
  vi.useFakeTimers()
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { cloudAccountId: 'acct', cloudMachineId: 'm2', id: 'day-owl', kind: 'remote', label: 'Day owl' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('closed')
  // Night owl is still cold-starting; the user then moves the window to Day owl.
  attempts.fail = () => {
    setGatewayState('closed')
    $connectionsRegistry.set({ ...($connectionsRegistry.get() as object), primary: 'day-owl' } as never)
  }

  const done = redialParkedCloudWindowMachine()
  await vi.advanceTimersByTimeAsync(125_000)
  await done

  expect(attempts.count).toBe(1)
})

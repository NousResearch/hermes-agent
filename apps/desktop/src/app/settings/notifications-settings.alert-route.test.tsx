// After Send test notification, Settings says where a real alert would land: what this computer
// proved, and for the phone only what this computer reports, never that a phone got it.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $gateway } from '@/store/gateway'
import { setNativeNotifyEnabled } from '@/store/native-notifications'
import { startPresenceReporter } from '@/store/presence'

import { alertRoute } from './alert-route'
import { NotificationsSettings } from './notifications-settings'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

let stop: (() => void) | null = null

async function runTest({ connected = true, connectionClaims = true, idleSeconds = 4, shown = true }) {
  const snapshot = { idleSeconds, locked: false, sampledAt: Date.now(), seq: 1, suspended: false, system: true }

  window.hermesDesktop = {
    notify: vi.fn(async () => shown),
    presence: { get: async () => snapshot, onChange: () => () => undefined }
  } as never
  window.location.hash = '#/settings/notifications'
  $gateway.set({
    clientActivity: true,
    clientActivityConnection: connectionClaims,
    connectionState: connected ? 'open' : 'connecting',
    request: vi.fn(async () => ({}))
  } as never)
  stop = startPresenceReporter()
  await act(() => vi.advanceTimersByTimeAsync(0))

  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: 'Send test notification' }))
  await act(() => vi.advanceTimersByTimeAsync(0))

  return screen.getByRole('status', { name: 'Where alerts land' }).textContent ?? ''
}

it('does not infer absence from a missing activity sample', () => {
  expect(alertRoute({ alertsOn: true, presence: { active: false, idleSeconds: null }, shown: true }).phone).toBe(
    'notReported'
  )
})

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  setNativeNotifyEnabled(true)
})

afterEach(() => {
  cleanup()
  stop?.()
  stop = null
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
  window.location.hash = ''
  $gateway.set(null)
  setNativeNotifyEnabled(true)
  vi.restoreAllMocks()
  vi.useRealTimers()
})

it('does not infer phone suppression on a session-only backend in Settings', async () => {
  expect(await runTest({ connectionClaims: false })).toContain('Phone: unknown.')
})

it('updates the report when preferences or the connection change without sending another test', async () => {
  await runTest({})
  act(() => setNativeNotifyEnabled(false))
  const report = screen.getByRole('status', { name: 'Where alerts land' })
  expect(report.textContent).toContain('notifications are off')
  expect(report.textContent).toContain('You are active')
  vi.mocked(window.document.hasFocus).mockReturnValue(false)
  await act(() => vi.advanceTimersByTimeAsync(5000))
  expect(report.textContent).toContain('Phone: unknown.')
  act(() => $gateway.set(null))
  expect(report.textContent).toContain('Phone: unknown.')
  expect(window.hermesDesktop?.notify).toHaveBeenCalledTimes(1)
})

it('active here: says the phone alert is held and that Hermes cannot confirm the phone', async () => {
  const report = await runTest({ idleSeconds: 4 })

  expect(report).toContain('This computer: test sent.')
  expect(report).toContain('You are active on this computer')
  expect(report).toContain('Hermes cannot confirm a phone is paired or received anything.')
  expect(report).not.toMatch(/phone: (sent|delivered|seen)/i)
})

it('not connected and alerts off: reports unknown for the phone and the real suppression here', async () => {
  setNativeNotifyEnabled(false)
  const report = await runTest({ connected: false })

  expect(report).toContain('notifications are off')
  expect(report).toContain('Phone: unknown.')
  expect(report).not.toContain('You are active')
})

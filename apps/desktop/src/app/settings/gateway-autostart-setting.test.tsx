import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { GatewayServiceStatus, HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { $connection } from '@/store/session'

import { GatewayAutostartSetting, gatewayAutostartUnavailable } from './gateway-autostart-setting'

const errors = vi.hoisted(() => vi.fn())
vi.mock('@/store/notifications', () => ({ notifyError: errors }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))

const original = window.hermesDesktop
const copy = en.gatewayAutostart

const status = (overrides: Partial<GatewayServiceStatus> = {}): GatewayServiceStatus => ({
  available: true,
  backend: 'systemd',
  installed: false,
  enabled: false,
  choice: null,
  managed: false,
  reason: null,
  ...overrides
})

function bridge(initial: GatewayServiceStatus) {
  const listeners = new Set<(next: GatewayServiceStatus) => void>()

  const api = {
    get: vi.fn(async () => initial),
    set: vi.fn(async (enabled: boolean) => {
      const next = status({ installed: enabled, enabled, choice: enabled ? 'install' : 'decline' })
      listeners.forEach(listener => listener(next))

      return next
    }),
    onChanged: (listener: (next: GatewayServiceStatus) => void) => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    }
  }

  window.hermesDesktop = { ...original, gatewayService: api }

  return { api, listeners }
}

const connect = (mode: 'local' | 'remote') => $connection.set({ mode } as HermesConnection)

beforeEach(() => connect('local'))

afterEach(() => {
  cleanup()
  window.hermesDesktop = original
  $connection.set(null)
  vi.clearAllMocks()
})

test('shows the installed state and turns it off through the native bridge', async () => {
  const { api } = bridge(status({ installed: true, enabled: true, choice: 'install' }))
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))

  fireEvent.click(toggle)

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(false))
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
})

test('rolls back and reports when the change fails', async () => {
  const { api } = bridge(status())
  api.set.mockRejectedValueOnce(new Error('systemd is not running'))
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))

  await act(async () => {
    fireEvent.click(toggle)
  })

  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.saveFailed))
  expect(toggle.getAttribute('aria-checked')).toBe('false')
})

test('explains and locks the toggle where this computer cannot install it', async () => {
  bridge(status({ available: false, reason: 'alias_unavailable' }))
  render(<GatewayAutostartSetting />)

  expect(await screen.findByText(copy.unavailable.aliasUnavailable)).toBeTruthy()
  expect(screen.getByRole('switch', { name: copy.title }).hasAttribute('disabled')).toBe(true)
})

test('never renders for a remote gateway, and never asks main', async () => {
  const { api } = bridge(status())
  connect('remote')
  const view = render(<GatewayAutostartSetting />)

  await act(async () => undefined)
  expect(view.container.innerHTML).toBe('')
  expect(api.get).not.toHaveBeenCalled()
})

test('maps every unavailable reason to user-facing copy', () => {
  expect(gatewayAutostartUnavailable(status(), copy)).toBeNull()
  expect(gatewayAutostartUnavailable(status({ available: false, managed: true, reason: 'managed' }), copy)).toBe(
    copy.unavailable.managed
  )
  expect(gatewayAutostartUnavailable(status({ available: false, reason: 'container' }), copy)).toBe(
    copy.unavailable.container
  )
  expect(gatewayAutostartUnavailable(status({ available: false, reason: 'unsupported' }), copy)).toBe(
    copy.unavailable.unsupported
  )
  expect(gatewayAutostartUnavailable(status({ available: true, reason: 'alias_unavailable' }), copy)).toBe(
    copy.unavailable.aliasUnavailable
  )
})

test('one quiet line: the supervisor while active, nothing under the label while off, the why behind the info button', async () => {
  bridge(status({ backend: 'launchd', installed: true, enabled: true, choice: 'install' }))
  const view = render(<GatewayAutostartSetting />)

  expect(await screen.findByText(copy.status.activeLaunchd)).toBeTruthy()
  expect(screen.getByRole('button', { name: copy.infoLabel })).toBeTruthy()
  expect(screen.queryByText(copy.tooltip)).toBeNull()
  view.unmount()

  bridge(status({ backend: 'systemd', installed: false, choice: 'decline' }))
  const off = render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))
  expect(screen.queryByText(copy.status.activeSystemd)).toBeNull()
  expect(off.container.querySelector('[data-slot="settings-row"] .font-mono')).toBeNull()
})

test('copy says what keeps working and what to do when off, and names routines, never scheduled tasks', () => {
  expect(copy.title).toBe('Run Hermes in the background at login')
  expect(copy.tooltip).toBe(
    'Routines and phone connections work without opening the app. If this is off, open Hermes after you log in to use them.'
  )
  expect(copy.changeLater).toBe('You can change this anytime in Settings → Gateway.')
  expect(JSON.stringify(copy)).not.toMatch(/scheduled (tasks|jobs)/i)
})

test('binds the switch to login startup being enabled, not to a unit merely existing', async () => {
  const { api } = bridge(status({ installed: true, enabled: false, choice: null }))
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))
  expect(toggle.getAttribute('aria-checked')).toBe('false')
  expect(screen.queryByText(copy.status.activeSystemd)).toBeNull()

  fireEvent.click(toggle)

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(true))
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
})

test('a temporary status failure offers Retry instead of locking the switch', async () => {
  const { api } = bridge(status({ installed: true, enabled: true, choice: 'install' }))
  api.get.mockRejectedValueOnce(new Error('hermes gateway service-status timed out after 20000ms'))
  render(<GatewayAutostartSetting />)

  const retry = await screen.findByRole('button', { name: en.settings.screenshot.retry })
  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.loadFailed))

  fireEvent.click(retry)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
  expect(toggle.hasAttribute('disabled')).toBe(false)
  expect(screen.queryByRole('button', { name: en.settings.screenshot.retry })).toBeNull()
})

test('reconciles the switch when set fails after the change already landed', async () => {
  const { api } = bridge(status())
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))

  api.set.mockRejectedValueOnce(new Error('hermes gateway service-status timed out after 20000ms'))
  api.get.mockResolvedValueOnce(status({ installed: true, enabled: true, choice: 'install' }))

  await act(async () => {
    fireEvent.click(toggle)
  })

  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.saveFailed))
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
  expect(api.get).toHaveBeenCalledTimes(2)
  expect(errors).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole('button', { name: en.settings.screenshot.retry })).toBeNull()
})

test('keeps the rolled-back state without Retry or a second toast when reconciliation also fails', async () => {
  const { api } = bridge(status())
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))

  api.set.mockRejectedValueOnce(new Error('systemd is not running'))
  api.get.mockRejectedValueOnce(new Error('hermes gateway service-status timed out after 20000ms'))

  await act(async () => {
    fireEvent.click(toggle)
  })

  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.saveFailed))
  await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
  await act(async () => undefined)

  expect(toggle.getAttribute('aria-checked')).toBe('false')
  expect(toggle.hasAttribute('disabled')).toBe(false)
  expect(errors).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole('button', { name: en.settings.screenshot.retry })).toBeNull()
})

test('ignores a stale reconciliation read that resolves after a newer onChanged update', async () => {
  const { api, listeners } = bridge(status())
  render(<GatewayAutostartSetting />)

  const toggle = await screen.findByRole('switch', { name: copy.title })
  await waitFor(() => expect(toggle.hasAttribute('disabled')).toBe(false))

  let resolveReconcile!: (next: GatewayServiceStatus) => void
  api.set.mockRejectedValueOnce(new Error('hermes gateway service-status timed out after 20000ms'))
  api.get.mockImplementationOnce(
    () =>
      new Promise<GatewayServiceStatus>(resolve => {
        resolveReconcile = resolve
      })
  )

  await act(async () => {
    fireEvent.click(toggle)
  })

  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.saveFailed))
  await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))

  act(() => {
    listeners.forEach(listener => listener(status({ installed: true, enabled: true, choice: 'install' })))
  })
  expect(toggle.getAttribute('aria-checked')).toBe('true')

  await act(async () => {
    resolveReconcile(status({ installed: false, enabled: false, choice: null }))
  })

  expect(toggle.getAttribute('aria-checked')).toBe('true')
  expect(errors).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole('button', { name: en.settings.screenshot.retry })).toBeNull()
})

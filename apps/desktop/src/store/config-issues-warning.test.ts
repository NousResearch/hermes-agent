import { beforeEach, expect, test, vi } from 'vitest'

const getConfigIssues = vi.fn()

vi.mock('@/hermes', async original => ({
  ...(await original<object>()),
  getConfigIssues: (...args: unknown[]) => getConfigIssues(...args)
}))

import { warnIfConfigIssues } from './config-issues-warning'
import { $notifications, clearNotifications } from './notifications'
import { $routeRequest } from './recovery-requests'

beforeEach(() => {
  clearNotifications()
  getConfigIssues.mockReset()
})

// Before this, config.yaml structure problems were printed only to the gateway's
// stderr, so a Desktop user never learned a custom provider entry was ignored.
test('config.yaml issues raise one toast listing every issue with its hint; healthy or failed reads stay silent', async () => {
  getConfigIssues.mockResolvedValue({
    issues: [
      { severity: 'warning', message: "custom_providers[0] is missing 'base_url'", hint: 'Add base_url' },
      { severity: 'error', message: 'fallback_model appears inside custom_providers', hint: 'Move it to the root' }
    ]
  })

  expect(await warnIfConfigIssues()).toBe(true)
  expect(await warnIfConfigIssues()).toBe(true)

  const toasts = $notifications.get()
  expect(toasts).toHaveLength(1)
  expect(toasts[0]?.kind).toBe('error')
  expect(toasts[0]?.message).toContain('2')
  // Both problems lead the detail box, before any fix text pushes them below its scroll fold.
  expect(toasts[0]?.detail?.split('\n').slice(0, 2)).toEqual([
    "• custom_providers[0] is missing 'base_url'",
    '• fallback_model appears inside custom_providers'
  ])
  expect(toasts[0]?.detail).toContain('→ Add base_url\n→ Move it to the root')

  toasts[0]?.action?.onClick()
  expect($routeRequest.get()?.path).toContain('maintenance')

  clearNotifications()
  getConfigIssues.mockResolvedValue({ issues: [] })
  expect(await warnIfConfigIssues()).toBe(false)
  getConfigIssues.mockRejectedValue(new Error('404'))
  expect(await warnIfConfigIssues()).toBe(false)
  expect($notifications.get()).toHaveLength(0)
})

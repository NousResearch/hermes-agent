// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from 'vitest'

const getConfigIssues = vi.fn()

vi.mock('@/hermes', async original => ({
  ...(await original<object>()),
  getConfigIssues: (...args: unknown[]) => getConfigIssues(...args)
}))

import { warnIfConfigIssues } from './config-issues-warning'
import { $notifications, clearNotifications } from './notifications'
import { $activeGatewayProfile } from './profile'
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


// An agent switch starts a new check; the previous agent's slow answer must not paint its
// problems over the new agent, and a healthy new agent clears the old warning.
test('a late answer from the previous agent is dropped and a healthy agent clears the warning', async () => {
  const broken = { issues: [{ severity: 'warning', message: "timezone 'Mars/Olympus' is not valid", hint: '' }] }
  let releaseOld: (value: unknown) => void = () => {}
  getConfigIssues.mockResolvedValueOnce(broken)
  expect(await warnIfConfigIssues()).toBe(true)
  expect($notifications.get()).toHaveLength(1)

  getConfigIssues.mockReturnValueOnce(new Promise(resolve => (releaseOld = resolve)))
  const stale = warnIfConfigIssues()
  getConfigIssues.mockResolvedValueOnce({ issues: [] })
  expect(await warnIfConfigIssues()).toBe(false)
  expect($notifications.get()).toHaveLength(0)

  releaseOld(broken)
  expect(await stale).toBe(false)
  expect($notifications.get()).toHaveLength(0)
})

// Warning toasts never expire: switching to an agent whose check FAILS (an older backend, a
// 404) must still take down the previous agent's warning, while a failed re-check of the same
// agent keeps its own.
test("a failed check on another agent drops the previous agent's warning; on the same agent it keeps it", async () => {
  const broken = { issues: [{ severity: 'warning', message: "timezone 'Mars/Olympus' is not valid", hint: '' }] }
  $activeGatewayProfile.set('alpha')
  getConfigIssues.mockResolvedValueOnce(broken)
  expect(await warnIfConfigIssues()).toBe(true)

  getConfigIssues.mockRejectedValueOnce(new Error('network'))
  expect(await warnIfConfigIssues()).toBe(false)
  expect($notifications.get()).toHaveLength(1)

  $activeGatewayProfile.set('bravo')
  getConfigIssues.mockRejectedValueOnce(new Error('404'))
  expect(await warnIfConfigIssues()).toBe(false)
  expect($notifications.get()).toHaveLength(0)
})

// @vitest-environment jsdom
import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { $notifications, clearNotifications } from '@/store/notifications'

import { createPrimaryReauthState, notifyPrimaryReauth } from './primary-reauth-notice'

const state = vi.hoisted(() => ({ active: true, completeDesktopBoot: vi.fn(), failDesktopBoot: vi.fn() }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  isActivePrimary: () => state.active
}))

vi.mock('@/store/boot', async importOriginal => ({
  ...(await importOriginal<object>()),
  completeDesktopBoot: state.completeDesktopBoot,
  failDesktopBoot: state.failDesktopBoot
}))

afterEach(() => {
  clearNotifications()
  state.active = true
  state.completeDesktopBoot.mockReset()
  state.failDesktopBoot.mockReset()
})

const errorToasts = () => $notifications.get().filter(entry => entry.kind === 'error')

it('leaves a signed-out Webapp tab to its sign-in view, with no toast', () => {
  // A toast about a remote session would be wrong there, and screen readers announce it behind the view.
  notifyPrimaryReauth(WEBAPP_LAUNCH_REQUIRED, () => WEBAPP_LAUNCH_REQUIRED)

  expect(errorToasts()).toEqual([])
})

it('hands a foreground sign-in to the boot overlay with the error current at the click', () => {
  notifyPrimaryReauth('Your remote gateway session has expired.', () => 'latest error')
  const [toast] = errorToasts()

  expect(toast.detail).toBe('Your remote gateway session has expired.')
  toast.action?.onClick()
  expect(state.failDesktopBoot).toHaveBeenCalledWith('latest error')
})

it('offers machine settings to a parked background primary, whatever the error', () => {
  state.active = false

  for (const detail of [WEBAPP_LAUNCH_REQUIRED, 'Your remote gateway session has expired.']) {
    notifyPrimaryReauth(detail, () => detail)
  }

  expect(errorToasts().map(toast => toast.action?.label)).toEqual([
    en.notifications.actions.openGateways,
    en.notifications.actions.openGateways
  ])
})

it('applies a saved startup reauth error on finishBootOverlay for foreground primary, or defers until focus returns from a secondary', () => {
  let bootCompleted = false
  const reauth = createPrimaryReauthState({
    isBootCompleted: () => bootCompleted,
    isCancelled: () => false,
    markBootCompleted: () => {
      bootCompleted = true
    }
  })

  state.active = false
  reauth.recordFailure(new GatewayReauthRequiredError(WEBAPP_LAUNCH_REQUIRED))
  expect(state.failDesktopBoot).not.toHaveBeenCalled()

  reauth.finishBootOverlay()
  expect(bootCompleted).toBe(true)
  expect(state.completeDesktopBoot).toHaveBeenCalledOnce()
  expect(state.failDesktopBoot).not.toHaveBeenCalled()

  state.active = true
  reauth.sync()
  expect(state.failDesktopBoot).toHaveBeenCalledWith(WEBAPP_LAUNCH_REQUIRED)
})

// @vitest-environment jsdom
import { cloudSignInIpcSentinel, GatewayReauthRequiredError, unwrapCloudSignInIpc } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { isRemoteReauthFailure } from '@/components/boot-failure-reauth'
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

// A Cloud machine as the window's primary: its refused Nous login (Desktop's IPC message) stops the
// automatic redials as a sign-in verdict and shows the one Sign in again prompt, not a lost connection.
it("latches a Cloud machine's refused Nous login on the primary and offers the Nous sign-in", async () => {
  const { listenForCloudSignIn } = await import('@/lib/cloud-signin')
  const stop = listenForCloudSignIn(() => undefined)
  const reauth = createPrimaryReauthState({
    isBootCompleted: () => true,
    isCancelled: () => false,
    markBootCompleted: vi.fn()
  })
  let rejection: unknown

  try {
    unwrapCloudSignInIpc(cloudSignInIpcSentinel({ connectionId: 'owl', detail: 'x', reason: 'insufficient_scope' }))
  } catch (error) {
    rejection = error
  }

  const latched = reauth.recordFailure(rejection)

  expect(latched).toMatchObject({ connectionId: 'owl', name: 'CloudSignInRequiredError' })
  expect($notifications.get().map(n => [n.id, n.action?.label])).toEqual([['cloud-signin:owl', 'Sign in to Nous']])
  // Parked: every automatic redial reads this verdict and stays off until the user's own open.
  expect(reauth.getError()).toBeTruthy()
  expect(reauth.getCauseError()).toBe(latched)
  reauth.clear()
  expect(reauth.getError()).toBeNull()
  stop()
})

// #174323: main's gateway re-auth reaches the renderer as a plain object (an Error's fields do not cross
// the bridge); its message is still the sentence the overlay and the toast show.
it('shows the real message for the gateway re-auth preload throws, never [object Object]', () => {
  const message = 'The remote Hermes machine uses OAuth, but you are not signed in.'
  let rejection: unknown

  try {
    unwrapCloudSignInIpc({ hermesIpc: 'gateway-reauth', message })
  } catch (error) {
    rejection = error
  }

  const reauth = createPrimaryReauthState({
    isBootCompleted: () => true,
    isCancelled: () => false,
    markBootCompleted: vi.fn()
  })

  expect(reauth.recordFailure(rejection)).toBe(rejection)
  expect(reauth.getError()).toBe(message)
  expect(errorToasts()[0]?.detail).toBe(message)

  // With the session still shown as connected, only the sentence tells the overlay this is a re-auth.
  const config = { mode: 'remote', remoteAuthMode: 'oauth', remoteOauthConnected: true, remoteUrl: 'https://box:9119' }

  expect(isRemoteReauthFailure(config as never, reauth.getError())).toBe(true)
})

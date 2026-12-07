// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

// Only the main window mounts onboarding: a pop-out's "Sign in to Nous" asks the main window to run
// the Nous sign-in (electron/cloud-signin-window.ts) instead of starting a flow nothing renders.

const aux = vi.hoisted(() => ({ value: true }))
const startCloudNousSignIn = vi.hoisted(() => vi.fn())

vi.mock(import('@/store/windows'), async importOriginal => ({
  ...(await importOriginal()),
  isAuxiliaryWindow: () => aux.value
}))
vi.mock(import('@/store/onboarding'), async importOriginal => ({
  ...(await importOriginal()),
  startCloudNousSignIn
}))

const { CloudSignInRequiredError } = await import('@/lib/browser-transport')
const { listenForCloudSignIn, offerNousSignIn } = await import('@/lib/cloud-signin')
const { $notifications, clearNotifications } = await import('@/store/notifications')

afterEach(() => {
  clearNotifications()
  vi.clearAllMocks()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it("a pop-out's Sign in to Nous runs in the main window, which starts the Nous sign-in", () => {
  const requestCloudSignIn = vi.fn()
  let mainRuns: (() => void) | null = null
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    onCloudSignInRequested: (callback: () => void) => ((mainRuns = callback), () => undefined),
    requestCloudSignIn
  }

  aux.value = true
  offerNousSignIn(new CloudSignInRequiredError('owl', 'insufficient_scope'))
  $notifications.get()[0].action!.onClick()
  expect(requestCloudSignIn).toHaveBeenCalledOnce()
  expect(startCloudNousSignIn).not.toHaveBeenCalled()

  aux.value = false
  const stop = listenForCloudSignIn()
  mainRuns!()
  expect(startCloudNousSignIn).toHaveBeenCalledOnce()
  stop()
})

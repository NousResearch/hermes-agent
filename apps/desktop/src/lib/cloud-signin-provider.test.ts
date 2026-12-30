// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { listenForCloudSignIn } from '@/lib/cloud-signin'
import { $desktopOnboarding, startCloudNousSignIn } from '@/store/onboarding'

// Only a Nous sign-in is the Hermes Cloud sign-in signal. A Cloud sign-in the user abandoned before
// its provider launched leaves nothing behind, so a later sign-in to another provider never tells
// the windows a Nous sign-in succeeded.

afterEach(() => {
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

const settle = (id: string) => {
  const before = $desktopOnboarding.get()
  $desktopOnboarding.set({ ...before, flow: { provider: { id, name: id }, status: 'success' } as never })
  $desktopOnboarding.set(before)
}

it("an abandoned Cloud sign-in, then another provider's success, announces nothing", () => {
  const cloudSignInDone = vi.fn()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    cloudSignInDone,
    onCloudSignedIn: () => () => undefined,
    onCloudSignInRequested: () => () => undefined,
    takeCloudSignInRequest: async () => false
  }
  const stop = listenForCloudSignIn(() => undefined)

  ;(startCloudNousSignIn as (onSignedIn?: () => void) => void)(cloudSignInDone)
  // The user closed the overlay before the provider launched; later they sign in to another one.
  $desktopOnboarding.set({ ...$desktopOnboarding.get(), requested: false } as never)
  settle('openai-codex')
  expect(cloudSignInDone).not.toHaveBeenCalled()

  settle('nous')
  expect(cloudSignInDone).toHaveBeenCalledOnce()
  stop()
})

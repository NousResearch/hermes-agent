// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { localBootstrapNeeded } from './local-backend-probe'

afterEach(() => {
  delete window.document.documentElement.dataset.hermesDesktopHost
})

// Electron with no probe bridge fails closed: nothing may start the installer unseen.
it('needs the installer when the native probe is missing', async () => {
  await expect(localBootstrapNeeded()).resolves.toBe(true)
})

// A Webapp tab's `local` is the gateway serving the page: picking it never offers an install.
it('never needs the installer in a Webapp tab', async () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'

  await expect(localBootstrapNeeded()).resolves.toBe(false)
})

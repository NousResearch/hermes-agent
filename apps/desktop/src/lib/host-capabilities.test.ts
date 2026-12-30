// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { hostHas } from './host-capabilities'
import { isBrowserHostedDesktop } from './platform'

interface HostGlobals {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: unknown
}

const win = window as unknown as HostGlobals

function reset() {
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_UI_SURFACE__
  delete win.hermesDesktop
}

// Every way the renderer meets its host: before and after the bridge writes the marker.
const HOST_STATES: { browser: boolean; name: string; setup: () => void }[] = [
  {
    browser: true,
    name: 'browser marker',
    setup: () => (document.documentElement.dataset.hermesDesktopHost = 'browser')
  },
  { browser: true, name: 'gated host before the marker', setup: () => (win.__HERMES_AUTH_REQUIRED__ = true) },
  { browser: true, name: 'Webapp surface before the marker', setup: () => (win.__HERMES_UI_SURFACE__ = 'webapp') },
  {
    browser: false,
    name: 'electron marker',
    setup: () => (document.documentElement.dataset.hermesDesktopHost = 'electron')
  },
  {
    browser: false,
    name: 'Electron preload with a stale Webapp global',
    setup: () => {
      win.hermesDesktop = {}
      win.__HERMES_UI_SURFACE__ = 'webapp'
    }
  },
  { browser: false, name: 'no host signal', setup: () => undefined }
]

afterEach(reset)

describe('hostHas', () => {
  for (const state of HOST_STATES) {
    it(`gives browser and native capabilities to the right host: ${state.name}`, () => {
      state.setup()
      expect(isBrowserHostedDesktop()).toBe(state.browser)
      expect(hostHas('webappCopy')).toBe(state.browser)
      expect(hostHas('clipboardIpc')).toBe(!state.browser)
      // A session token must never ride a URL in a browser tab.
      expect(hostHas('urlTokenAuth')).toBe(!state.browser)
    })
  }

  it('follows the host marker written after import', () => {
    expect(hostHas('clipboardIpc')).toBe(true)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    expect(hostHas('clipboardIpc')).toBe(false)
    expect(hostHas('webappCopy')).toBe(true)
  })
})

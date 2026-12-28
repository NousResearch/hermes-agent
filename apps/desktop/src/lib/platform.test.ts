// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { isBrowserHostedDesktop, isWebKitEngine } from './platform'

type HostWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_SESSION_TOKEN__?: string
  __HERMES_UI_SURFACE__?: string
}

describe('isBrowserHostedDesktop', () => {
  beforeEach(() => {
    document.documentElement.removeAttribute('data-hermes-desktop-host')
    const win = window as HostWindow
    delete win.__HERMES_SESSION_TOKEN__
    delete win.__HERMES_AUTH_REQUIRED__
    delete win.__HERMES_UI_SURFACE__
  })

  it('recognizes the browser-hosted renderer marker', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    expect(isBrowserHostedDesktop()).toBe(true)
  })

  it('recognizes a gated host before the bridge marker is written', () => {
    ;(window as HostWindow).__HERMES_AUTH_REQUIRED__ = true
    expect(isBrowserHostedDesktop()).toBe(true)
  })

  // The Webapp surface is served without an injected token; the bridge still
  // installs for it, so the pre-marker check must agree.
  it('recognizes the tokenless Webapp surface before the bridge marker is written', () => {
    ;(window as HostWindow).__HERMES_UI_SURFACE__ = 'webapp'
    expect(isBrowserHostedDesktop()).toBe(true)
  })

  // Nothing serves this renderer to a browser with only an injected dashboard token, and such a page
  // has no gateway route (the ticket route is the Webapp's): it must not install a bridge that can
  // never connect.
  it('does not treat a bare injected session token as a browser host', () => {
    ;(window as HostWindow).__HERMES_SESSION_TOKEN__ = 'served-token'
    expect(isBrowserHostedDesktop()).toBe(false)
  })

  it('does not treat Electron as browser-hosted', () => {
    document.documentElement.dataset.hermesDesktopHost = 'electron'
    expect(isBrowserHostedDesktop()).toBe(false)
  })
})

describe('isWebKitEngine', () => {
  afterEach(() => vi.restoreAllMocks())

  it.each([
    [
      'Safari on a Mac',
      true,
      'Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15'
    ],
    [
      'Chrome on an iPhone',
      true,
      'iPhone; CPU iPhone OS 27_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/141.0 Mobile/15E148 Safari/604.1'
    ],
    [
      'Chrome',
      false,
      'Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36'
    ],
    [
      'the Electron app',
      false,
      'Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Hermes/1.0.0 Chrome/141.0.0.0 Electron/42.0.0 Safari/537.36'
    ],
    ['Firefox', false, 'X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0']
  ])('tells %s apart by engine', (_name, webkit, agent) => {
    vi.spyOn(navigator, 'userAgent', 'get').mockReturnValue(`Mozilla/5.0 (${agent}`)
    expect(isWebKitEngine()).toBe(webkit)
  })
})

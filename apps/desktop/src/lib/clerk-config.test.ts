// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

const setClerkBridge = (bridge?: { enabled: boolean; host: string; scheme: string }) => {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: bridge ? { clerk: bridge } : undefined
  })
}

afterEach(() => {
  vi.resetModules()
  setClerkBridge()
  document.documentElement.removeAttribute('data-hermes-desktop-host')
})

describe('clerk-config host detection', () => {
  it('enables browser Clerk for the installed browser host', async () => {
    setClerkBridge()
    document.documentElement.dataset.hermesDesktopHost = 'browser'

    const config = await import('./clerk-config')

    expect(config.clerkBrowserEnabled).toBe(true)
    expect(config.clerkEnabled).toBe(false)
  })

  it('does not treat an unmarked page without a bridge as a browser host', async () => {
    setClerkBridge()
    const config = await import('./clerk-config')

    expect(config.clerkBrowserEnabled).toBe(false)
    expect(config.clerkEnabled).toBe(false)
  })

  it('leaves browser Clerk off when the Electron bridge is present', async () => {
    setClerkBridge({ enabled: true, host: 'renderer', scheme: 'unitalk-app' })

    const config = await import('./clerk-config')

    expect(config.clerkEnabled).toBe(true)
    expect(config.clerkBrowserEnabled).toBe(false)
  })
})

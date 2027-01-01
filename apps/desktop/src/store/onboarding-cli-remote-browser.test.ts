// @vitest-environment jsdom
// @vitest-environment-options {"url": "http://gateway-box.example:8443/"}
import { afterEach, describe, expect, it, vi } from 'vitest'

import { makeOAuthProvider } from '@/test/oauth-provider'

import { $desktopOnboarding, cancelOnboardingFlow, startCliSignIn } from './onboarding'

afterEach(() => {
  cancelOnboardingFlow()
  delete document.documentElement.dataset.hermesDesktopHost
  vi.restoreAllMocks()
})

describe('a CLI sign-in from the Webapp on another computer', () => {
  it('opens the printed page, never the loopback page that lives on the gateway', async () => {
    // The Webapp names the gateway serving it `local`; this browser reached it over the network.
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const opened: string[] = []
    vi.spyOn(window, 'open').mockImplementation(url => {
      opened.push(String(url))

      return null
    })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        api: async ({ path }: { path: string }) =>
          path.endsWith('/start')
            ? { account: 'primary', expires_in: 900, flow: 'cli_login', poll_interval: 1, session_id: 's1' }
            : path.includes('/poll/')
              ? {
                  auth_url: 'https://claude.example/oauth/authorize?state=x',
                  callback_url: 'http://localhost:4567/callback?state=x',
                  status: 'pending'
                }
              : { ok: true }
      }
    })
    const claude = {
      ...makeOAuthProvider('claude-cli', 'Claude'),
      cli_login: { accounts: true },
      flow: 'external' as const
    }

    await startCliSignIn(claude, { requestGateway: async () => undefined as never, scope: { connectionId: 'local' } })
    await vi.waitFor(() => expect(opened.length).toBe(1), { timeout: 5000 })
    expect(opened).toEqual(['https://claude.example/oauth/authorize?state=x'])
    expect($desktopOnboarding.get().flow).toMatchObject({ opened: 'https://claude.example/oauth/authorize?state=x' })
  })
})

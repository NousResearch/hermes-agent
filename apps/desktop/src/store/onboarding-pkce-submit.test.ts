// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markOnboardingDecided } from '@/store/onboarding-presence'
import { makeOAuthProvider } from '@/test/oauth-provider'

import {
  $desktopOnboarding,
  cancelOnboardingFlow,
  type OnboardingContext,
  setOnboardingCode,
  startProviderOAuth,
  submitOnboardingCode
} from './onboarding'

markOnboardingDecided()

const EXPIRES_IN_SECONDS = 5

const provider = { ...makeOAuthProvider('example-pkce', 'Example Account'), flow: 'pkce' as const }

const ctx: OnboardingContext = {
  requestGateway: async method => {
    throw new Error(`unexpected gateway method: ${method}`)
  }
}

function installApi(submit: () => Promise<unknown>) {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: async ({ path }: { path: string }) => {
        if (path.endsWith('/start')) {
          return {
            auth_url: 'https://auth.example/authorize',
            expires_in: EXPIRES_IN_SECONDS,
            flow: 'pkce',
            poll_interval: 1,
            session_id: 'pkce-session'
          }
        }

        if (path.includes('/poll/')) {
          // Keep the loopback long-poll pending; only the expiry timer and the
          // manual submit may settle this flow.
          return new Promise(() => undefined)
        }

        if (path.endsWith('/submit')) {
          return submit()
        }

        throw new Error(`unexpected api path: ${path}`)
      },
      openExternal: async () => undefined
    }
  })
}

async function startAndSubmit(submit: () => Promise<unknown>) {
  installApi(submit)
  await startProviderOAuth(provider, ctx)
  expect($desktopOnboarding.get().flow.status).toBe('awaiting_user')
  setOnboardingCode('pasted-code')
  await submitOnboardingCode(ctx)
}

describe('manual PKCE code submit', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    cancelOnboardingFlow()
    vi.useRealTimers()
  })

  it('clears the expiry timer after an ok:false submit so "expired" never overwrites the real error', async () => {
    await startAndSubmit(async () => ({ message: 'invalid_grant', ok: false, status: 'error' }))

    const failed = $desktopOnboarding.get().flow
    expect(failed.status).toBe('error')
    expect(failed.status === 'error' && failed.detail).toBe('invalid_grant')

    await vi.advanceTimersByTimeAsync((EXPIRES_IN_SECONDS + 1) * 1000)

    expect($desktopOnboarding.get().flow).toEqual(failed)
  })

  it('clears the expiry timer after a thrown submit', async () => {
    await startAndSubmit(async () => {
      throw new Error('network down')
    })

    const failed = $desktopOnboarding.get().flow
    expect(failed.status === 'error' && failed.detail).toBe('network down')

    await vi.advanceTimersByTimeAsync((EXPIRES_IN_SECONDS + 1) * 1000)

    expect($desktopOnboarding.get().flow).toEqual(failed)
  })

  it('treats status "approved" as approved even on a race response with ok:false', async () => {
    const seen: string[] = []
    const stop = $desktopOnboarding.listen(state => seen.push(state.flow.status))

    try {
      await startAndSubmit(async () => ({ ok: false, status: 'approved' }))
    } finally {
      stop()
    }

    // Approval goes straight to success; the submit never reports "did not finish".
    expect(seen.slice(seen.indexOf('submitting'))[1]).toBe('success')
  })

  it('shows a cancelled submit as an error and keeps it after the expiry window', async () => {
    await startAndSubmit(async () => ({ message: 'cancelled', ok: false, status: 'cancelled' }))

    const failed = $desktopOnboarding.get().flow
    expect(failed.status).toBe('error')
    expect(failed.status === 'error' && failed.detail).toBe('cancelled')

    await vi.advanceTimersByTimeAsync((EXPIRES_IN_SECONDS + 1) * 1000)

    expect($desktopOnboarding.get().flow).toEqual(failed)
  })
})

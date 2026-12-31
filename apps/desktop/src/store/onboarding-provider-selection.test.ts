// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markOnboardingDecided } from '@/store/onboarding-presence'
import { makeOAuthProvider } from '@/test/oauth-provider'

import {
  $desktopOnboarding,
  type DesktopOnboardingState,
  type OnboardingContext,
  resetBootRaceWindowForTests,
  saveOnboardingApiKey,
  submitOnboardingCode
} from './onboarding'

markOnboardingDecided()

function baseState(overrides: Partial<DesktopOnboardingState> = {}): DesktopOnboardingState {
  return {
    configured: false,
    flow: { status: 'idle' },
    mode: 'oauth',
    providers: null,
    reason: null,
    requested: false,
    firstRunSkipped: false,
    manual: false,
    localEndpoint: false,
    freeTierReady: false,
    ...overrides
  }
}

function installApiMock(api: (request: { path: string }) => Promise<unknown>) {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api }
  })
}

function onboardingContext(requestGateway: OnboardingContext['requestGateway']): OnboardingContext {
  return { requestGateway }
}

afterEach(() => {
  window.localStorage.clear()
  $desktopOnboarding.set(baseState())
  resetBootRaceWindowForTests()
  vi.restoreAllMocks()
})

describe('provider-specific onboarding', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $desktopOnboarding.set(baseState())
  })

  it('does not persist the first provider row when Codex is missing from model options', async () => {
    const calls: { body?: unknown; path: string }[] = []

    installApiMock(async ({ body, path }: { body?: unknown; path: string }) => {
      calls.push({ body, path })

      if (path === '/api/providers/oauth/openai-codex/submit') {
        return { ok: true, status: 'approved' }
      }

      if (path.startsWith('/api/model/options')) {
        return {
          providers: [
            {
              name: 'Nous Portal',
              slug: 'nous',
              models: ['anthropic/claude-opus-4.8']
            }
          ]
        }
      }

      if (path.startsWith('/api/model/recommended-default?')) {
        return { provider: 'nous', model: 'anthropic/claude-opus-4.8', free_tier: false }
      }

      throw new Error(`unexpected api path: ${path}`)
    })

    const requestGateway: OnboardingContext['requestGateway'] = async (method, params) => {
      if (method === 'reload.env') {
        return {} as never
      }

      if (method === 'setup.status') {
        return { provider_configured: true } as never
      }

      if (method === 'setup.runtime_check') {
        expect(params).toEqual({ provider: 'openai-codex' })

        return { ok: true } as never
      }

      throw new Error(`unexpected gateway method: ${method}`)
    }

    $desktopOnboarding.set(
      baseState({
        flow: {
          status: 'awaiting_user',
          provider: makeOAuthProvider('openai-codex', 'OpenAI OAuth (ChatGPT)'),
          start: {
            auth_url: 'https://chatgpt.com/device',
            expires_in: 600,
            flow: 'pkce',
            session_id: 'codex-session'
          },
          code: 'fresh-code'
        },
        requested: true
      })
    )

    await submitOnboardingCode(onboardingContext(requestGateway))

    expect(calls.some(c => c.path === '/api/model/set')).toBe(false)
    expect(calls.some(c => c.path.startsWith('/api/model/recommended-default'))).toBe(false)
    expect($desktopOnboarding.get().configured).toBe(true)
  })
})

describe('API-key onboarding', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $desktopOnboarding.set(baseState())
  })

  afterEach(() => {
    window.localStorage.clear()
    $desktopOnboarding.set(baseState())
    vi.restoreAllMocks()
  })

  it('uses the option provider slug for OPENAI_API_KEY (openai-api) instead of the first provider row', async () => {
    const calls: { body?: unknown; path: string }[] = []

    installApiMock(async ({ body, path }: { body?: unknown; path: string }) => {
      calls.push({ body, path })

      if (path === '/api/env') {
        return { ok: true }
      }

      if (path.startsWith('/api/model/options')) {
        return {
          providers: [
            {
              name: 'Nous Portal',
              slug: 'nous',
              models: ['anthropic/claude-opus-4.8']
            },
            {
              name: 'OpenAI API',
              slug: 'openai-api',
              models: ['gpt-5.5']
            }
          ]
        }
      }

      if (path.startsWith('/api/model/recommended-default?')) {
        return { provider: 'openai-api', model: 'gpt-5.5', free_tier: null }
      }

      if (path === '/api/model/set') {
        return { ok: true, provider: 'openai-api', model: 'gpt-5.5', gateway_tools: [] }
      }

      throw new Error(`unexpected api path: ${path}`)
    })

    const requestGateway: OnboardingContext['requestGateway'] = async method => {
      if (method === 'reload.env') {
        return {} as never
      }

      if (method === 'setup.status') {
        return { provider_configured: true } as never
      }

      if (method === 'setup.runtime_check') {
        return { ok: true } as never
      }

      throw new Error(`unexpected gateway method: ${method}`)
    }

    const result = await saveOnboardingApiKey(
      'OPENAI_API_KEY',
      'sk-test',
      'OpenAI',
      onboardingContext(requestGateway),
      undefined,
      undefined,
      'openai-api'
    )

    expect(result.ok).toBe(true)
    expect(calls).toContainEqual({
      path: '/api/model/set',
      body: { scope: 'main', provider: 'openai-api', model: 'gpt-5.5' }
    })
  })

  it('persists a provider whose env key does not match its slug (GLM_API_KEY -> zai)', async () => {
    const calls: { body?: unknown; path: string }[] = []

    installApiMock(async ({ body, path }: { body?: unknown; path: string }) => {
      calls.push({ body, path })

      if (path === '/api/env') {
        return { ok: true }
      }

      if (path.startsWith('/api/model/options')) {
        return {
          providers: [
            { name: 'Nous Portal', slug: 'nous', models: ['anthropic/claude-opus-4.8'] },
            { name: 'Z.AI / GLM', slug: 'zai', models: ['glm-5'] }
          ]
        }
      }

      if (path.startsWith('/api/model/recommended-default?')) {
        return { provider: 'zai', model: 'glm-5', free_tier: null }
      }

      if (path === '/api/model/set') {
        return { ok: true, provider: 'zai', model: 'glm-5', gateway_tools: [] }
      }

      throw new Error(`unexpected api path: ${path}`)
    })

    const requestGateway: OnboardingContext['requestGateway'] = async method => {
      if (method === 'reload.env') {
        return {} as never
      }

      if (method === 'setup.status') {
        return { provider_configured: true } as never
      }

      if (method === 'setup.runtime_check') {
        return { ok: true } as never
      }

      throw new Error(`unexpected gateway method: ${method}`)
    }

    const result = await saveOnboardingApiKey(
      'GLM_API_KEY',
      'glm-test',
      'Z.AI / GLM',
      onboardingContext(requestGateway),
      undefined,
      undefined,
      'zai'
    )

    expect(result.ok).toBe(true)
    expect(calls).toContainEqual({
      path: '/api/model/set',
      body: { scope: 'main', provider: 'zai', model: 'glm-5' }
    })
    expect(calls.some(c => c.path === '/api/model/set' && (c.body as { provider?: string }).provider === 'nous')).toBe(
      false
    )
  })
})

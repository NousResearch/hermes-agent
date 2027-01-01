import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { GatewayServiceStatus, HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { resetGatewayAutostartOffer } from '@/store/gateway-autostart'
import { $desktopOnboarding, type DesktopOnboardingState, type OnboardingContext } from '@/store/onboarding'
import { $connection } from '@/store/session'
import { makeOAuthProvider } from '@/test/oauth-provider'
import type { OAuthProvider } from '@/types/hermes'

import { ApiKeyForm, FreeTierReadyPanel, Picker } from '.'

function setProviders(providers: OAuthProvider[]) {
  $desktopOnboarding.set({
    configured: false,
    flow: { status: 'idle' },
    mode: 'oauth',
    providers,
    reason: null,
    requested: false,
    firstRunSkipped: false,
    manual: false,
    localEndpoint: false,
    freeTierReady: false
  } satisfies DesktopOnboardingState)
}

const ctx: OnboardingContext = { requestGateway: async () => undefined as never }

afterEach(() => {
  cleanup()

  try {
    window.localStorage.clear()
  } catch {
    // jsdom localStorage should always be present; ignore if not.
  }

  $desktopOnboarding.set({
    configured: null,
    flow: { status: 'idle' },
    mode: 'oauth',
    providers: null,
    reason: null,
    requested: false,
    firstRunSkipped: false,
    manual: false,
    localEndpoint: false,
    freeTierReady: false
  })
})

describe('onboarding Picker', () => {
  it('features Nous Portal and hides other providers behind a disclosure', () => {
    setProviders([makeOAuthProvider('anthropic', 'Anthropic Claude'), makeOAuthProvider('nous', 'Nous Portal')])
    render(<Picker ctx={ctx} />)

    expect(screen.getByText('Nous Portal')).toBeTruthy()
    expect(screen.getByText('Recommended')).toBeTruthy()
    // Fireworks stays behind the disclosure with the other alternatives; only
    // Nous Portal is visible before the user expands the list.
    expect(screen.queryByText('Fireworks AI')).toBeNull()
    expect(screen.queryByText('Anthropic Account')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Other providers' }))

    expect(screen.getByText('Fireworks AI')).toBeTruthy()
    expect(screen.getByText('Anthropic Account')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Collapse' })).toBeTruthy()
  })

  it('shows every provider directly when Nous Portal is absent', () => {
    setProviders([
      makeOAuthProvider('anthropic', 'Anthropic Claude'),
      makeOAuthProvider('openai-codex', 'OpenAI Codex / ChatGPT')
    ])
    render(<Picker ctx={ctx} />)

    expect(screen.getByText('Fireworks AI')).toBeTruthy()
    expect(screen.getByText('Anthropic Account')).toBeTruthy()
    expect(screen.getByText('ChatGPT or Codex Subscription')).toBeTruthy()
    expect(screen.queryByText('Other sign-in options')).toBeNull()
    expect(screen.queryByText('Recommended')).toBeNull()
  })

  it('offers "choose later" on first run and persists the skip', () => {
    setProviders([makeOAuthProvider('nous', 'Nous Portal')])
    render(<Picker ctx={ctx} />)

    const skip = screen.getByRole('button', { name: "I'll choose a provider later" })

    fireEvent.click(skip)

    expect($desktopOnboarding.get().firstRunSkipped).toBe(true)
    expect(window.localStorage.getItem('hermes-onboarding-skipped-v1')).toBe('1')
  })

  it('keeps Nous Portal on top of the key form when the provider list failed to load', () => {
    // A failed/empty OAuth list drops the picker onto the key form with no way back.
    setProviders([])
    $desktopOnboarding.set({ ...$desktopOnboarding.get(), mode: 'apikey' })
    render(<Picker ctx={ctx} />)

    expect(screen.getByText('Nous Portal')).toBeTruthy()
    expect(screen.getByText('Recommended')).toBeTruthy()
    expect(screen.getByText('Fireworks AI')).toBeTruthy()
    cleanup()

    // The custom-endpoint form is a deliberate destination: no Nous row there.
    $desktopOnboarding.set({ ...$desktopOnboarding.get(), localEndpoint: true })
    render(<Picker ctx={ctx} />)
    expect(screen.queryByText('Nous Portal')).toBeNull()
  })

  it('hides "choose later" in manual (add-provider) mode', () => {
    setProviders([makeOAuthProvider('nous', 'Nous Portal')])
    $desktopOnboarding.set({ ...$desktopOnboarding.get(), manual: true })
    render(<Picker ctx={ctx} />)

    expect(screen.queryByRole('button', { name: "I'll choose a provider later" })).toBeNull()
  })

  it('orders plugin-supplied api_key providers after their anchor and preselects them without duplicating', () => {
    setProviders([
      makeOAuthProvider('nous', 'Nous Portal'),
      makeOAuthProvider('anthropic', 'Anthropic Account'),
      {
        ...makeOAuthProvider('google-ai-ultra', 'Google AI Ultra plan'),
        flow: 'pkce',
        sign_in_label: 'Sign in with Google (AI Ultra)'
      },
      {
        ...makeOAuthProvider('gemini', 'Google AI Studio API'),
        after: 'google-ai-ultra',
        description: 'Direct Gemini API — use your Google AI Studio API key',
        docs_url: 'https://aistudio.google.com/apikey',
        env_key: 'GOOGLE_API_KEY',
        flow: 'api_key'
      }
    ])
    render(<Picker ctx={ctx} />)

    fireEvent.click(screen.getByRole('button', { name: 'Other providers' }))

    const ultra = screen.getByText('Sign in with Google (AI Ultra)')
    const studio = screen.getByText('Google AI Studio API')
    const openRouter = screen.getByText('OpenRouter')
    expect(ultra.compareDocumentPosition(studio) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(studio.compareDocumentPosition(openRouter) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    fireEvent.click(studio)

    expect($desktopOnboarding.get().mode).toBe('apikey')
    expect(screen.getAllByRole('button', { name: /Google AI Studio API/ })).toHaveLength(1)
    expect(screen.getByText('Direct Gemini API — use your Google AI Studio API key')).toBeTruthy()
    expect((screen.getByRole('link', { name: /Get a key/ }) as HTMLAnchorElement).href).toBe(
      'https://aistudio.google.com/apikey'
    )
  })

  it('does not render a hardcoded Google AI Studio row when no plugin supplies it', () => {
    setProviders([makeOAuthProvider('nous', 'Nous Portal'), makeOAuthProvider('anthropic', 'Anthropic Account')])
    render(<Picker ctx={ctx} />)

    fireEvent.click(screen.getByRole('button', { name: 'Other providers' }))

    expect(screen.getByText('Fireworks AI')).toBeTruthy()
    expect(screen.queryByText('Google AI Studio API')).toBeNull()
  })
})

describe('ApiKeyForm manual local-model fallback', () => {
  it('reveals the model-name input only after the endpoint enumerates no models, then forwards the name', async () => {
    // First Connect: reachable endpoint, empty /v1/models — the wizard must ask
    // for a manual model name instead of dead-ending. Second Connect: the typed
    // name is forwarded as the 5th onSave argument.
    const onSave = vi
      .fn<
        (
          envKey: string,
          value: string,
          name: string,
          apiKey?: string,
          modelName?: string
        ) => Promise<{ message?: string; needsModelInput?: boolean; ok: boolean }>
      >()
      .mockResolvedValueOnce({
        ok: false,
        needsModelInput: true,
        message: "Connected, but it didn't enumerate any models at /v1/models."
      })
      .mockResolvedValueOnce({ ok: true })

    render(<ApiKeyForm canGoBack={false} initialEnvKey="OPENAI_BASE_URL" onBack={() => undefined} onSave={onSave} />)

    fireEvent.change(screen.getByPlaceholderText('http://127.0.0.1:8000/v1'), {
      target: { value: 'https://api.cohere.ai/compatibility/v1' }
    })

    // Hidden on the happy path — discovery hasn't failed yet.
    expect(screen.queryByPlaceholderText('Model name (e.g. command-a-plus-05-2026)')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))

    await waitFor(() => {
      expect(screen.getByPlaceholderText('Model name (e.g. command-a-plus-05-2026)')).toBeTruthy()
    })

    fireEvent.change(screen.getByPlaceholderText('Model name (e.g. command-a-plus-05-2026)'), {
      target: { value: 'command-a-plus-05-2026' }
    })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))

    await waitFor(() => {
      // apiKey is the (empty) local-key field, forwarded as-is for the local option.
      expect(onSave).toHaveBeenLastCalledWith(
        'OPENAI_BASE_URL',
        'https://api.cohere.ai/compatibility/v1',
        'Local / custom endpoint',
        '',
        'command-a-plus-05-2026'
      )
    })
  })
})

describe('FreeTierReadyPanel gateway autostart', () => {
  const originalDesktop = window.hermesDesktop
  const baseStatus: GatewayServiceStatus = {
    available: true,
    backend: 'launchd',
    installed: false,
    enabled: false,
    choice: null,
    managed: false,
    reason: null
  }

  afterEach(() => {
    window.hermesDesktop = originalDesktop
    $connection.set(null)
    resetGatewayAutostartOffer()
  })

  it('installs nothing when Begin is clicked before the offer renders, even after the slow read resolves', async () => {
    $connection.set({ connectionId: 'local', mode: 'local' } as HermesConnection)
    let settleRead!: (status: GatewayServiceStatus) => void
    const api = {
      get: vi.fn(() => new Promise<GatewayServiceStatus>(resolve => (settleRead = resolve))),
      set: vi.fn(async (enabled: boolean) => ({
        ...baseStatus,
        installed: enabled,
        enabled,
        choice: 'install' as const
      })),
      onChanged: vi.fn(() => () => undefined)
    }
    window.hermesDesktop = { ...originalDesktop, gatewayService: api }

    const onDismiss = vi.fn(async (after?: () => void) => {
      after?.()
    })

    const view = render(<FreeTierReadyPanel connectionId="local" leaving={false} onDismiss={onDismiss} />)
    await waitFor(() => expect(api.get).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: en.freeTier.begin }))
    view.unmount()
    expect(onDismiss).toHaveBeenCalledTimes(1)

    await act(async () => settleRead(baseStatus))
    await act(async () => undefined)
    expect(api.set).not.toHaveBeenCalled()
  })

  it('offers the pre-checked autostart checkbox on local gateways and applies it on Begin', async () => {
    $connection.set({ connectionId: 'local', mode: 'local' } as HermesConnection)
    const api = {
      get: vi.fn(async () => baseStatus),
      set: vi.fn(async (enabled: boolean) => ({
        ...baseStatus,
        installed: enabled,
        enabled,
        choice: enabled ? ('install' as const) : ('decline' as const)
      })),
      onChanged: vi.fn(() => () => undefined)
    }
    window.hermesDesktop = { ...originalDesktop, gatewayService: api }

    const onDismiss = vi.fn(async (after?: () => void) => {
      after?.()
    })

    render(<FreeTierReadyPanel connectionId="local" leaving={false} onDismiss={onDismiss} />)
    const box = await screen.findByRole('switch', { name: en.gatewayAutostart.title })
    expect(box.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(screen.getByRole('button', { name: en.freeTier.begin }))
    await waitFor(() => expect(api.set).toHaveBeenCalledWith(true))
  })
})

import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $desktopOnboarding, type DesktopOnboardingState, type OnboardingContext } from '@/store/onboarding'
import { makeOAuthProvider } from '@/test/oauth-provider'
import type { OAuthProvider } from '@/types/hermes'

import { FlowPanel } from './flow'
import { connectedAccountEmail, ProviderRow } from './providers'

afterEach(() => {
  cleanup()
  $desktopOnboarding.set({ ...$desktopOnboarding.get(), flow: { status: 'idle' } })
})

const ctx: OnboardingContext = {
  requestGateway: async method => {
    throw new Error(`unexpected gateway method: ${method}`)
  }
}

function pkceProvider(patch: Partial<OAuthProvider> = {}): OAuthProvider {
  return { ...makeOAuthProvider('example-pkce', 'Example Account'), ...patch }
}

function renderAwaiting(provider: OAuthProvider) {
  $desktopOnboarding.set({
    ...$desktopOnboarding.get(),
    flow: {
      code: '',
      provider,
      start: { auth_url: 'https://auth.example/authorize', expires_in: 600, flow: 'pkce', session_id: 's1' },
      status: 'awaiting_user'
    }
  } as DesktopOnboardingState)

  return render(<FlowPanel ctx={ctx} flow={$desktopOnboarding.get().flow} leaving={false} onBegin={vi.fn()} />)
}

describe('generic PKCE account card', () => {
  it('renders the plain provider row when no account-card metadata is declared', () => {
    const onSelect = vi.fn()
    const provider = pkceProvider()

    render(<ProviderRow onSelect={onSelect} provider={provider} />)

    const row = screen.getByRole('button', { name: /Example Account/ })
    expect(row.textContent).toContain('Opens your browser to sign in, then continues here')
    fireEvent.click(row)
    expect(onSelect).toHaveBeenCalledWith(provider)
  })

  it('uses the declared sign-in label before connecting and the subtitle plus email after', () => {
    const declared = { sign_in_label: 'Sign in with Example', subtitle: 'Using your Example plan' }

    const { unmount } = render(<ProviderRow onSelect={vi.fn()} provider={pkceProvider(declared)} />)
    expect(screen.getByText('Sign in with Example')).toBeTruthy()
    expect(screen.getByText('Opens your browser to sign in, then continues here')).toBeTruthy()
    expect(screen.queryByText('Using your Example plan')).toBeNull()
    unmount()

    render(
      <ProviderRow
        onSelect={vi.fn()}
        provider={pkceProvider({ ...declared, status: { email: 'user@example.com', logged_in: true } })}
      />
    )
    expect(screen.getByText('Example Account')).toBeTruthy()
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByText('user@example.com')).toBeTruthy()
    expect(screen.getByText('Using your Example plan')).toBeTruthy()
  })

  it('resolves the connected email from email, account_email, or an email-shaped source label', () => {
    expect(connectedAccountEmail({ status: { email: ' a@example.com ', logged_in: true } })).toBe('a@example.com')
    expect(connectedAccountEmail({ status: { account_email: 'b@example.com', logged_in: true } })).toBe('b@example.com')
    expect(connectedAccountEmail({ status: { logged_in: true, source_label: 'c@example.com' } })).toBe('c@example.com')
    expect(connectedAccountEmail({ status: { logged_in: true, source_label: 'device token' } })).toBeNull()
  })

  it('shows the plan notice and declared links beside the manual code paste field', () => {
    renderAwaiting(
      pkceProvider({
        links: [{ label: 'Example terms', url: 'https://legal.example/terms' }],
        plan_notice: 'Requests follow your Example plan terms.',
        split_sign_out: true
      })
    )

    expect(screen.getByPlaceholderText('Paste authorization code or callback URL')).toBeTruthy()
    expect(screen.getByText('Requests follow your Example plan terms.')).toBeTruthy()
    expect((screen.getByRole('link', { name: 'Example terms' }) as HTMLAnchorElement).href).toBe(
      'https://legal.example/terms'
    )
  })

  it('renders no notice or extra links when the provider declares none', () => {
    renderAwaiting(pkceProvider())

    expect(screen.getByPlaceholderText('Paste authorization code or callback URL')).toBeTruthy()
    expect(screen.getByText(/full callback URL from the browser's address bar/)).toBeTruthy()
    expect(screen.getAllByRole('link').map(link => link.textContent)).toEqual(['Re-open authorization page'])
  })
})

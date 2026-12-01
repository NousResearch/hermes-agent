import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PROVIDER_GROUPS } from '@/app/settings/constants'
import { makeOAuthProvider } from '@/test/oauth-provider'

import { ApiKeyForm, ProviderRow } from '.'

afterEach(() => {
  cleanup()
})

describe('Google AI Ultra plan and Gemini API key Desktop branding', () => {
  it.each(['google-ai-ultra', 'google-account'])(
    'renders compliant Google AI Ultra plain text row matching sibling provider rows for %s',
    id => {
      const onSelect = vi.fn()
      const provider = { ...makeOAuthProvider(id, 'Google AI Ultra plan'), flow: 'pkce' as const }
      const { container } = render(<ProviderRow onSelect={onSelect} provider={provider} />)

      const rowBtn = screen.getByRole('button', { name: /Sign in with Google \(AI Ultra\)/ })
      expect(rowBtn).toBeTruthy()
      expect(screen.getByText('Sign in with Google (AI Ultra)')).toBeTruthy()
      expect(rowBtn.textContent).toContain('Opens your browser to sign in, then continues here')
      expect(screen.queryByRole('button', { name: 'Continue with Google' })).toBeNull()
      expect(screen.queryByRole('link', { name: 'Unpaid Services Terms' })).toBeNull()

      const allText = (container.textContent ?? '').toLowerCase()

      expect(allText).not.toContain('solstice')
      expect(allText).not.toContain('oauth')
      expect(allText).not.toContain('connect with gemini')

      fireEvent.click(rowBtn)
      expect(onSelect).toHaveBeenCalledWith(provider)
    }
  )

  it('renders connected Google AI Ultra plan row with active indicator', () => {
    const onSelect = vi.fn()

    const provider = {
      ...makeOAuthProvider('google-ai-ultra', 'Google AI Ultra plan'),
      status: { logged_in: true }
    }

    const { container } = render(<ProviderRow onSelect={onSelect} provider={provider} />)

    expect(screen.getByText('Google AI Ultra plan')).toBeTruthy()
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByText('Using your Google AI Ultra plan')).toBeTruthy()

    const allText = (container.textContent ?? '').toLowerCase()

    expect(allText).not.toContain('solstice')
    expect(allText).not.toContain('oauth')
    expect(allText).not.toContain('connect with gemini')
  })

  it('uses Gemini API key wording in ApiKeyForm and removes deprecated Gemini 1.5 / 2.0 / 2.5 copy', () => {
    render(<ApiKeyForm canGoBack={false} onBack={() => undefined} onSave={async () => ({ ok: true })} />)

    expect(screen.getByRole('button', { name: /Gemini API key/ })).toBeTruthy()

    const googleGroup = PROVIDER_GROUPS.find(g => g.prefix === 'GOOGLE_')
    expect(googleGroup?.description).toBeTruthy()
    expect(googleGroup?.description).toContain('Gemini API key')
    expect(googleGroup?.description).not.toMatch(/1\.5|2\.0|2\.5/)
  })
})

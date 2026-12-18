import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SharedLink } from '@/api/shared-links'
import { I18nProvider } from '@/i18n'

const api = vi.hoisted(() => ({
  forgetSharedLinks: vi.fn(),
  listSharedLinks: vi.fn(),
  revokeSharedLinks: vi.fn(),
  verifySharedLinks: vi.fn()
}))

vi.mock('@/api/shared-links', async importOriginal => ({ ...(await importOriginal<object>()), ...api }))
vi.mock('@/store/confirm', () => ({ confirm: vi.fn(async () => true) }))

const { SharedLinksSettings } = await import('./shared-links-settings')

function link(id: string, extra: Partial<SharedLink> = {}): SharedLink {
  return {
    audience: 'anyone_with_link',
    created: '2026-12-01T00:00:00Z',
    files: 1,
    last_error: null,
    provider: 'hermes-share',
    provider_title: 'Session Share (GitHub gist)',
    remote_id: id,
    revoked: null,
    sessions: 1,
    shared_from: 'local',
    status: 'shared',
    url: `https://gist.example/${id}`,
    verified_at: null,
    verified_status: null,
    ...extra
  }
}

const inventory = (links: SharedLink[]) => ({ links, providers: [], recipient_copies_note: '' })

describe('SharedLinksSettings', () => {
  beforeEach(() => vi.clearAllMocks())
  afterEach(cleanup)

  it('keeps a link the provider could not delete selected, flags it, and retries only that one', async () => {
    api.listSharedLinks.mockResolvedValueOnce(inventory([link('aaaa1111'), link('bbbb2222')]))
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <SharedLinksSettings />
      </I18nProvider>
    )
    await screen.findByText('https://gist.example/aaaa1111')

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all live links' }))
    api.revokeSharedLinks.mockResolvedValueOnce({
      results: [
        { ok: true, provider: 'hermes-share', remote_id: 'aaaa1111' },
        { error: 'offline', ok: false, provider: 'hermes-share', remote_id: 'bbbb2222' }
      ]
    })
    api.listSharedLinks.mockResolvedValueOnce(
      inventory([
        link('aaaa1111', { status: 'revoked' }),
        link('bbbb2222', { last_error: 'GitHub could not be reached' })
      ])
    )
    await act(async () => fireEvent.click(screen.getByRole('button', { name: /Revoke 2/ })))

    expect((await screen.findByRole('alert')).textContent).toContain('1 of 2 could not be revoked')
    expect(screen.getByText('Last attempt failed: GitHub could not be reached')).toBeTruthy()
    expect(screen.getByRole('checkbox', { name: 'Select bbbb2222' }).getAttribute('aria-checked')).toBe('true')

    api.revokeSharedLinks.mockResolvedValueOnce({
      results: [{ ok: true, provider: 'hermes-share', remote_id: 'bbbb2222' }]
    })
    api.listSharedLinks.mockResolvedValueOnce(
      inventory([link('aaaa1111', { status: 'revoked' }), link('bbbb2222', { status: 'revoked' })])
    )
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Retry failed' })))

    expect(api.revokeSharedLinks).toHaveBeenLastCalledWith([
      { ok: false, error: 'offline', provider: 'hermes-share', remote_id: 'bbbb2222' }
    ])
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  })
})

import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { ProviderAccounts } from './provider-accounts'

it('selects an account by stable ID, renames it and restores Auto', async () => {
  const row = { id: 'abc123', label: 'Work', selected: false, kind: 'api_key' }
  const api = vi.fn(async ({ body }) => {
    if (body?.label) {
      row.label = body.label
    } else if (body) {
      row.selected = body.account === row.id
    }
    return { accounts: [{ ...row }], pinned: row.selected }
  })
  vi.stubGlobal('hermesDesktop', { api })
  try {
    render(<ProviderAccounts profile="team" provider="openrouter" />)
    await screen.findByText(/Work/)
    const select = screen.getByRole('combobox')
    fireEvent.change(select, { target: { value: row.id } })
    await waitFor(() => expect((select as HTMLSelectElement).value).toBe(row.id))
    fireEvent.click(screen.getByText('Rename'))
    fireEvent.change(screen.getByLabelText('Account name'), { target: { value: 'Team' } })
    fireEvent.click(screen.getByText('Save'))
    await screen.findByText(/Team/)
    fireEvent.change(select, { target: { value: 'auto' } })
    await waitFor(() => expect(row.selected).toBe(false))
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ profile: 'team', body: { account: row.id } }))
  } finally {
    vi.unstubAllGlobals()
  }
})

it('keeps the API key masked and posts it only to the scoped add endpoint', async () => {
  const api = vi.fn(async () => ({ accounts: [], pinned: false, keys: true }))
  vi.stubGlobal('hermesDesktop', { api })
  try {
    render(<ProviderAccounts profile={{ profile: 'team', connectionId: 'other' }} provider="openrouter" />)
    fireEvent.click(await screen.findByText('Add key'))
    const key = screen.getByLabelText('API key')
    expect(key.getAttribute('type')).toBe('password')
    fireEvent.change(key, { target: { value: 'synthetic-only' } })
    fireEvent.change(screen.getByLabelText('Account name'), { target: { value: 'Billing' } })
    fireEvent.click(screen.getByText('Save'))
    await waitFor(() => expect(screen.queryByLabelText('API key')).toBeNull())
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        profile: 'team',
        connectionId: 'other',
        path: '/api/credentials/pool',
        method: 'POST',
        body: { label: 'Billing', provider: 'openrouter', api_key: 'synthetic-only' }
      })
    )
  } finally {
    vi.unstubAllGlobals()
  }
})

it('offers a second device login even before the first account is pinned', async () => {
  const addLogin = vi.fn()
  vi.stubGlobal('hermesDesktop', { api: async () => ({ accounts: [], pinned: false, keys: false }) })
  try {
    render(<ProviderAccounts addLogin={addLogin} profile="team" provider="openai-codex" />)
    fireEvent.click(await screen.findByText('Add login'))
    expect(addLogin).toHaveBeenCalledOnce()
    expect(screen.queryByText('Add key')).toBeNull()
  } finally {
    vi.unstubAllGlobals()
  }
})

import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { ProviderAccounts } from './provider-accounts'

it('selects an account by stable ID, renames it and restores Auto', async () => {
  const row = { id: 'abc123', label: 'Work', selected: false, kind: 'api_key' }
  const api = vi.fn(async ({ body }) => {
    if (body?.label) row.label = body.label
    else if (body) row.selected = body.account === row.id
    return { accounts: [{ ...row }], pinned: row.selected }
  })
  vi.stubGlobal('hermesDesktop', { api })
  try {
    render(<ProviderAccounts provider="openrouter" profile="team" />)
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

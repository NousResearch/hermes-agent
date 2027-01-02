import { JsonRpcGatewayError } from '@hermes/shared'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

const { requestGateway, requestGatewayForAgent } = vi.hoisted(() => ({
  requestGateway: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

// The panel routes every RPC through the owner (connection, profile) socket (never the ambient
// gateway); the mock receives (method, params) after the connectionId + profile arguments.
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  requestGatewayForAgent: (...args: [null | string, string, string, Record<string, unknown>?, ...unknown[]]) => {
    requestGatewayForAgent(...args)

    return requestGateway(args[2], args[3] ?? {})
  }
}))

import { queryClient } from '@/lib/query-client'
import { $connection, $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { VaultSettings } from './vault-settings'

stubResizeObserver()

const renderVault = (route = '/settings?tab=vault') =>
  render(
    <MemoryRouter initialEntries={[route]}>
      <QueryClientProvider client={queryClient}>
        <VaultSettings />
      </QueryClientProvider>
    </MemoryRouter>
  )

const LOGIN_ITEM = {
  id: 'vault_abc123',
  revision: 3,
  kind: 'login',
  label: 'GitHub work',
  origin: 'https://github.com',
  created_at: '2026-08-01T12:00:00+00:00',
  identifier: 'me@example.com',
  identifier_type: 'email'
}

beforeEach(() => {
  requestGateway.mockReset()
  requestGatewayForAgent.mockReset()
  queryClient.clear()
  $connection.set(null)
  $gatewayState.set('open')
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.restoreAllMocks()
})

describe('VaultSettings in the redesign while the gateway is closed', () => {
  it('says the vault is offline and still shows the page below it', () => {
    $shellChoice.set(true)
    $gatewayState.set('closed')

    render(
      <MemoryRouter initialEntries={['/settings?tab=vault']}>
        <QueryClientProvider client={queryClient}>
          <VaultSettings after={<p>Advanced</p>} />
        </QueryClientProvider>
      </MemoryRouter>
    )

    expect(screen.getByText('Hermes is offline. Saved credentials appear once it reconnects.')).toBeTruthy()
    expect(screen.getByText('Advanced')).toBeTruthy()
    expect(requestGateway).not.toHaveBeenCalled()
  })
})

describe('VaultSettings search in the redesign', () => {
  const items = (count: number) => [
    LOGIN_ITEM,
    { ...LOGIN_ITEM, id: 'card', kind: 'payment', label: 'Travel card', origin: 'https://shop.example.com' },
    ...Array.from({ length: count - 2 }, (_, index) => ({
      ...LOGIN_ITEM,
      id: `more-${index}`,
      label: `Site ${index}`,
      origin: `https://site-${index}.example`
    }))
  ]

  const search = () => screen.queryByRole('textbox', { name: 'Search by name, username or site' })

  it('narrows a long list by text and kind, and recovers from no match', async () => {
    $shellChoice.set(true)
    requestGateway.mockResolvedValue({ items: items(6), sources: [] })
    renderVault()

    await screen.findByText('6 saved')
    fireEvent.change(search()!, { target: { value: 'github' } })
    expect(screen.getByText('1 of 6')).toBeTruthy()
    expect(screen.getByText('GitHub work')).toBeTruthy()
    expect(screen.queryByText('Travel card')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Payment card' }))
    expect(screen.getByText('No matching items')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Clear filters' }))
    expect(screen.getByText('6 saved')).toBeTruthy()
    expect(screen.getByText('Travel card')).toBeTruthy()
  })

  it('shows every item after a switch to the classic layout, which has no filter controls', async () => {
    $shellChoice.set(true)
    requestGateway.mockResolvedValue({ items: items(6), sources: [] })
    renderVault()

    await screen.findByText('6 saved')
    fireEvent.change(search()!, { target: { value: 'github' } })
    expect(screen.queryByText('Travel card')).toBeNull()

    act(() => $shellChoice.set(false))

    expect(search()).toBeNull()
    expect(screen.getByText('6 saved')).toBeTruthy()
    expect(screen.getByText('Travel card')).toBeTruthy()
  })

  it('leaves a short list without a search box', async () => {
    $shellChoice.set(true)
    requestGateway.mockResolvedValue({ items: items(5), sources: [] })
    renderVault()

    await screen.findByText('5 saved')
    expect(search()).toBeNull()
  })
})

describe('VaultSettings', () => {
  // Two connections both serving `default` (this device + a remote gateway): a bare profile
  // name would resolve onto the PRIMARY socket and the panel would show the other machine's
  // vault (#94811). The RPC must name the connection the panel claims to show.
  it('routes every vault RPC through the active connection, not a bare profile name', async () => {
    requestGateway.mockResolvedValue({ items: [] })
    $connection.set({ connectionId: 'this-device', mode: 'local' } as never)
    renderVault()

    await waitFor(() => expect(requestGateway).toHaveBeenCalledWith('vault.list', {}))
    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'this-device',
      expect.any(String),
      'vault.list',
      {},
      undefined,
      undefined,
      { spawnPriority: 'foreground' }
    )
  })

  it('opens the Add dialog pre-filled from deep-link query params (never secrets)', async () => {
    requestGateway.mockResolvedValue({ items: [] })
    renderVault('/settings?tab=vault&kind=login&label=github&origin=https://github.com')

    await waitFor(() => expect(screen.getByLabelText('Label')).toBeTruthy())
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('github')
    expect((screen.getByLabelText('Site origin') as HTMLInputElement).value).toBe('https://github.com')
    // The password field always starts empty — a secret can never arrive via link.
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('')
  })

  it('validates the origin before submitting a login item', async () => {
    requestGateway.mockResolvedValue({ items: [] })
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Add' }))
    fireEvent.change(screen.getByLabelText('Label'), { target: { value: 'x' } })
    fireEvent.change(screen.getByLabelText('Site origin'), { target: { value: 'not-a-url' } })
    fireEvent.change(screen.getByLabelText('Identifier'), { target: { value: 'me@example.com' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'pw' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(screen.getByText('Enter a valid URL like https://example.com.')).toBeTruthy())
    expect(requestGateway).not.toHaveBeenCalledWith('vault.add', expect.anything())
  })

  it('submits vault.add and refetches the list on success', async () => {
    requestGateway.mockImplementation(async (method: string) =>
      method === 'vault.list' ? { items: [] } : { id: 'vault_new' }
    )
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Add' }))
    fireEvent.change(screen.getByLabelText('Label'), { target: { value: 'GitHub work' } })
    fireEvent.change(screen.getByLabelText('Site origin'), { target: { value: 'https://github.com' } })
    fireEvent.change(screen.getByLabelText('Identifier'), { target: { value: 'me@example.com' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 's3cret' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('vault.add', {
        kind: 'login',
        label: 'GitHub work',
        origin: 'https://github.com',
        secret: {
          identifier_type: 'email',
          identifier: 'me@example.com',
          password: 's3cret'
        }
      })
    )
  })

  it('deletes an item through the confirm dialog', async () => {
    requestGateway.mockImplementation(async (method: string) =>
      method === 'vault.list' ? { items: [LOGIN_ITEM] } : { removed: true }
    )
    renderVault()

    await waitFor(() => expect(screen.getByText('GitHub work')).toBeTruthy())
    fireEvent.click(screen.getByRole('button', { name: 'Remove saved item' }))
    await waitFor(() => expect(screen.getByText('Delete this item?')).toBeTruthy())
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(requestGateway).toHaveBeenCalledWith('vault.remove', { id: 'vault_abc123' }))
  })

  it('edits a login with vault.update; a blank password keeps the saved one', async () => {
    requestGateway.mockImplementation(async (method: string) =>
      method === 'vault.list' ? { items: [LOGIN_ITEM] } : method === 'vault.update' ? { id: LOGIN_ITEM.id } : {}
    )
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    await waitFor(() => expect(screen.getByText('Edit saved item', { selector: 'h2' })).toBeTruthy())
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('GitHub work')
    expect((screen.getByLabelText('Site origin') as HTMLInputElement).value).toBe('https://github.com')
    expect((screen.getByLabelText('Identifier') as HTMLInputElement).value).toBe('me@example.com')
    // Secrets are never read back: the password starts blank and blank means "keep".
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('')

    fireEvent.change(screen.getByLabelText('Label'), { target: { value: 'GitHub personal' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('vault.update', {
        id: 'vault_abc123',
        expected_revision: LOGIN_ITEM.revision,
        label: 'GitHub personal',
        origin: 'https://github.com',
        secret: { identifier_type: 'email', identifier: 'me@example.com' }
      })
    )
    await waitFor(() => expect(screen.queryByText('Edit saved item', { selector: 'h2' })).toBeNull())
    expect(requestGateway).not.toHaveBeenCalledWith('vault.add', expect.anything())
  })

  it.each([undefined, null, 0])('sends a revision only when the gateway supplied one (%s)', async revision => {
    const { revision: _revision, ...legacy } = LOGIN_ITEM
    const item = revision === undefined ? legacy : { ...legacy, revision }
    requestGateway.mockImplementation(async (method: string) =>
      method === 'vault.list' ? { items: [item] } : method === 'vault.update' ? { id: item.id } : {}
    )
    renderVault()
    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Save changes' }))

    await waitFor(() => expect(screen.queryByText('Edit saved item', { selector: 'h2' })).toBeNull())
    const payload = requestGateway.mock.calls.find(([method]) => method === 'vault.update')?.[1]
    if (revision == null) {
      expect(payload).not.toHaveProperty('expected_revision')
    } else {
      expect(payload).toHaveProperty('expected_revision', 0)
    }
  })

  it('sends a new password only when one is typed', async () => {
    requestGateway.mockImplementation(async (method: string) =>
      method === 'vault.list' ? { items: [LOGIN_ITEM] } : method === 'vault.update' ? { id: LOGIN_ITEM.id } : {}
    )
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    fireEvent.change(await screen.findByLabelText('Password'), { target: { value: 'n3w-pw' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'vault.update',
        expect.objectContaining({
          secret: { identifier_type: 'email', identifier: 'me@example.com', password: 'n3w-pw' }
        })
      )
    )
  })

  it('keeps the original revision on a refused edit and refreshes the list', async () => {
    let lists = 0
    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.list') {
        return { items: [{ ...LOGIN_ITEM, revision: LOGIN_ITEM.revision + lists++ }] }
      }

      if (method === 'vault.update') {
        throw new JsonRpcGatewayError('Item changed', { code: 5195 })
      }

      return {}
    })
    renderVault()
    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    fireEvent.change(await screen.findByLabelText('Label'), { target: { value: 'Renamed' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

    expect(await screen.findByText('This item changed. Close and reopen it to edit the latest version.')).toBeTruthy()
    await waitFor(() => expect(lists).toBe(2))
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('Renamed')
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))
    await waitFor(() => {
      const updates = requestGateway.mock.calls.filter(([method]) => method === 'vault.update')
      expect(updates.map(([, params]) => params.expected_revision)).toEqual([LOGIN_ITEM.revision, LOGIN_ITEM.revision])
    })
  })

  it('explains an older backend without vault.update and keeps the dialog and the item', async () => {
    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.list') {
        return { items: [LOGIN_ITEM] }
      }

      if (method === 'vault.update') {
        throw new JsonRpcGatewayError('unknown method: vault.update', { code: -32601 })
      }

      return {}
    })
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    fireEvent.change(await screen.findByLabelText('Label'), { target: { value: 'Renamed' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

    await waitFor(() =>
      expect(
        screen.getByText(
          'This Hermes version can’t edit saved items yet. Update Hermes, or delete this item and add it again.'
        )
      ).toBeTruthy()
    )
    // Nothing was rewritten behind the user's back: the dialog keeps their draft and no fallback ran.
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('Renamed')
    expect(requestGateway).not.toHaveBeenCalledWith('vault.remove', expect.anything())
    expect(requestGateway).not.toHaveBeenCalledWith('vault.add', expect.anything())
  })

  // The user cancels an Edit whose save is still in flight and starts a new Add draft; the old save's
  // late answer must neither close that draft nor write its error into it.
  const cancelEditThenStartNewDraft = async () => {
    let settle: { reject: (err: Error) => void; resolve: (value: unknown) => void } | null = null
    requestGateway.mockImplementation((method: string) => {
      if (method === 'vault.list') {
        return Promise.resolve({ items: [LOGIN_ITEM] })
      }

      if (method === 'vault.update') {
        return new Promise((resolve, reject) => {
          settle = { reject, resolve }
        })
      }

      return Promise.resolve({})
    })
    renderVault()

    fireEvent.click(await screen.findByRole('button', { name: 'Edit saved item' }))
    fireEvent.change(await screen.findByLabelText('Label'), { target: { value: 'Renamed' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))
    await waitFor(() => expect(settle).not.toBeNull())

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByText('Edit saved item', { selector: 'h2' })).toBeNull())
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    fireEvent.change(await screen.findByLabelText('Label'), { target: { value: 'New draft' } })

    return settle!
  }

  it('a cancelled edit that saves late leaves the next draft open', async () => {
    const settle = await cancelEditThenStartNewDraft()

    await act(async () => settle.resolve({ id: LOGIN_ITEM.id }))
    await waitFor(() => expect(requestGateway.mock.calls.filter(([m]) => m === 'vault.list').length).toBeGreaterThan(1))
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('New draft')
  })

  it('a cancelled edit that fails late writes no error into the next draft', async () => {
    const settle = await cancelEditThenStartNewDraft()

    await act(async () => settle.reject(new Error('stale update failed')))
    await act(async () => {})
    expect(screen.queryByText('stale update failed', { selector: 'p.text-destructive' })).toBeNull()
    expect((screen.getByLabelText('Label') as HTMLInputElement).value).toBe('New draft')
  })

  it('unlocks a password manager from Settings; the master password leaves only via vault.unlock', async () => {
    const sources = [
      {
        name: 'onepassword',
        display_name: '1Password',
        enabled: true,
        needs_unlock: true,
        unlocked: false,
        installed: true
      },
      {
        name: 'bitwarden',
        display_name: 'Bitwarden',
        enabled: false,
        needs_unlock: true,
        unlocked: false,
        installed: false
      }
    ]

    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.list') {
        // A locked manager lists nothing; an external item has no delete affordance once it shows.
        const items = [{ ...LOGIN_ITEM, id: 'op:xyz', label: 'GitHub via 1Password', backend: 'onepassword' }]

        return { items: sources[0].unlocked ? items : [] }
      }

      if (method === 'vault.sources') {
        return { sources: sources.map(source => ({ ...source })) }
      }

      if (method === 'vault.unlock') {
        sources[0] = { ...sources[0], unlocked: true }

        return { unlocked: true }
      }

      return {}
    })
    renderVault()

    await waitFor(() => expect(screen.getByRole('switch', { name: '1Password' })).toBeTruthy())
    // A manager that isn't installed has nothing to switch (detection is automatic); the installed one can be unlocked.
    expect(screen.queryByRole('switch', { name: 'Bitwarden' })).toBeNull()
    expect(screen.getByRole('switch', { name: '1Password' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Unlock' }))
    await waitFor(() => expect(screen.getByText('Unlock 1Password')).toBeTruthy())

    fireEvent.change(screen.getByPlaceholderText('Master password'), { target: { value: 'correct horse' } })
    fireEvent.click(
      screen.getByRole('button', { name: 'Unlock' }).closest('form')!.querySelector('button[type=submit]')!
    )

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('vault.unlock', { name: 'onepassword', password: 'correct horse' })
    )
    await waitFor(() => expect(screen.getByText('Unlocked')).toBeTruthy())
    expect(screen.queryByPlaceholderText('Master password')).toBeNull()
    expect(screen.getByRole('button', { name: 'Lock' })).toBeTruthy()
    expect(screen.getByText(/until you select Lock or Hermes stops running.*1Password sessions can expire sooner/)).toBeTruthy()
    await waitFor(() => expect(screen.getByText('GitHub via 1Password')).toBeTruthy())
    expect(screen.queryByRole('button', { name: 'Remove saved item' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Edit saved item' })).toBeNull()
  })

  it('refreshes password-manager detection when the page is reopened', async () => {
    let installed = false
    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.sources') {
        return {
          sources: [
            {
              name: 'onepassword',
              display_name: '1Password',
              enabled: false,
              needs_unlock: true,
              unlocked: false,
              installed
            }
          ]
        }
      }

      return { items: [] }
    })

    const first = renderVault()
    await screen.findByText('Not detected')
    first.unmount()

    installed = true
    renderVault()

    await waitFor(() => expect(screen.getByRole('switch', { name: '1Password' })).toBeTruthy())
    expect(requestGateway.mock.calls.filter(([method]) => method === 'vault.sources')).toHaveLength(2)
  })

  it('refreshes password-manager detection after remounting while the gateway is closed', async () => {
    let installed = false
    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.sources') {
        return {
          sources: [
            {
              name: 'onepassword',
              display_name: '1Password',
              enabled: false,
              needs_unlock: true,
              unlocked: false,
              installed
            }
          ]
        }
      }

      return { items: [] }
    })

    const first = renderVault()
    await screen.findByText('Not detected')
    first.unmount()

    installed = true
    $gatewayState.set('closed')
    renderVault()
    act(() => $gatewayState.set('open'))

    await waitFor(() => expect(screen.getByRole('switch', { name: '1Password' })).toBeTruthy())
    expect(requestGateway.mock.calls.filter(([method]) => method === 'vault.sources')).toHaveLength(2)
  })

  it('shows a manager locked elsewhere without reopening the page', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      let unlocked = true
      requestGateway.mockImplementation(async (method: string) => {
        if (method === 'vault.sources') {
          return {
            sources: [
              { name: 'bitwarden', display_name: 'Bitwarden', enabled: true, needs_unlock: true, unlocked, installed: true }
            ]
          }
        }

        // Refetching the list after the lock fails: the rows it showed must not linger.
        if (!unlocked) {
          throw new Error('vault.list failed')
        }

        return { items: [{ ...LOGIN_ITEM, id: 'bw:1', label: 'From Bitwarden', backend: 'bitwarden' }] }
      })
      renderVault()
      await screen.findByText('Unlocked')
      await screen.findByText('From Bitwarden')

      unlocked = false
      await act(() => vi.advanceTimersByTimeAsync(31_000))

      await waitFor(() => expect(screen.getByRole('button', { name: 'Unlock' })).toBeTruthy())
      // Its logins leave the list too: the vault no longer reads them.
      await waitFor(() => expect(screen.queryByText('From Bitwarden')).toBeNull())
    } finally {
      vi.useRealTimers()
    }
  })
  it('keeps browser-profile and plugin logins while a password manager is locked', async () => {
    requestGateway.mockImplementation(async (method: string) => {
      if (method === 'vault.sources') {
        return {
          sources: [
            {
              name: 'bitwarden',
              display_name: 'Bitwarden',
              enabled: true,
              needs_unlock: true,
              unlocked: false,
              installed: true
            }
          ]
        }
      }

      return {
        items: [
          { ...LOGIN_ITEM, id: 'bw:1', label: 'From Bitwarden', backend: 'bitwarden' },
          { ...LOGIN_ITEM, id: 'chrome:1', label: 'From Chrome', backend: 'chrome' }
        ]
      }
    })
    renderVault()

    await screen.findByText('From Chrome')
    expect(screen.queryByText('From Bitwarden')).toBeNull()
  })
})

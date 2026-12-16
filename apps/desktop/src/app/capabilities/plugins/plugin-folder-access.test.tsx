import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PluginRecord } from '@/contrib/plugins-store'
import { queryClient } from '@/lib/query-client'

import { PluginFolderAccess } from './plugin-folder-access'

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const grants = [{ grantedAt: 'x', id: 'f1', name: 'Vault', path: '/home/me/Vault' }]

const door = {
  grants: vi.fn(async () => [...grants]),
  op: vi.fn(),
  request: vi.fn(),
  revoke: vi.fn(async () => {
    grants.length = 0

    return { ok: true, removed: 1 }
  })
}

afterEach(() => {
  cleanup()
  queryClient.clear()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('PluginFolderAccess', () => {
  it('shows each granted folder and revokes it for that plugin', async () => {
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { pluginFiles: door }
    render(
      <QueryClientProvider client={queryClient}>
        <PluginFolderAccess name="Plexus" plugin={{ id: 'plexus' } as PluginRecord} />
      </QueryClientProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'Revoke access to /home/me/Vault' }))

    expect(door.revoke).toHaveBeenCalledWith('plexus', 'f1')
    await waitFor(() => expect(screen.queryByText('/home/me/Vault')).toBeNull())
  })

  it('shows what each folder keeps out and which route the limits bind, never a claim an older shell cannot back', async () => {
    grants.splice(0, grants.length, { grantedAt: 'x', id: 'f1', name: 'Vault', path: '/home/me/Vault' })
    const exclusions = vi.fn(async () => ({
      excluded: [
        { isDirectory: true, path: '.ssh', reason: 'sensitive' },
        { isDirectory: false, path: 'deep/.npmrc', reason: 'sensitive' }
      ],
      ok: true,
      truncated: false
    }))
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { pluginFiles: { ...door, exclusions } }
    const view = render(
      <QueryClientProvider client={queryClient}>
        <PluginFolderAccess name="Plexus" plugin={{ id: 'plexus' } as PluginRecord} />
      </QueryClientProvider>
    )

    expect(await screen.findByText('.ssh/')).toBeTruthy()
    expect(screen.getByText('deep/.npmrc')).toBeTruthy()
    expect(exclusions).toHaveBeenCalledWith('plexus', 'f1')
    expect(screen.getByText(/The plugin's own code is not sandboxed/)).toBeTruthy()
    exclusions.mockResolvedValue({ excluded: [], ok: true, truncated: true })
    await queryClient.invalidateQueries()
    expect(await screen.findByText(/Only part of this folder/)).toBeTruthy()
    expect(screen.queryByText(/Nothing inside is kept out|No excluded paths/)).toBeNull()
    view.unmount()
    queryClient.clear()

    // An older shell has no exclusions read: no "nothing kept out" claim, the scope line stays.
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { pluginFiles: door }
    render(
      <QueryClientProvider client={queryClient}>
        <PluginFolderAccess name="Plexus" plugin={{ id: 'plexus' } as PluginRecord} />
      </QueryClientProvider>
    )

    expect(await screen.findByText('/home/me/Vault')).toBeTruthy()
    expect(screen.queryByText(/No excluded paths/)).toBeNull()
    expect(screen.getByText(/The plugin's own code is not sandboxed/)).toBeTruthy()
  })

  it('retries the individual exclusion scan after both transport and folder failures', async () => {
    grants.splice(0, grants.length, { grantedAt: 'x', id: 'f1', name: 'Vault', path: '/home/me/Vault' })
    const exclusions = vi
      .fn()
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce({ ok: false })
      .mockResolvedValue({ excluded: [], ok: true, truncated: true })
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { pluginFiles: { ...door, exclusions } }
    render(
      <QueryClientProvider client={queryClient}>
        <PluginFolderAccess name="Plexus" plugin={{ id: 'plexus' } as PluginRecord} />
      </QueryClientProvider>
    )
    await screen.findByText('Could not check what this folder keeps out.')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(exclusions).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Retry' }).hasAttribute('disabled')).toBe(false))
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText(/Only part of this folder/)).toBeTruthy()
    expect(exclusions).toHaveBeenLastCalledWith('plexus', 'f1')
  })

  it('a failed read says so and can be retried, instead of looking like no access', async () => {
    grants.splice(0, grants.length, { grantedAt: 'x', id: 'f1', name: 'Vault', path: '/home/me/Vault' })
    door.grants.mockRejectedValueOnce(new Error('EACCES: grants.json'))
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { pluginFiles: door }
    render(
      <QueryClientProvider client={queryClient}>
        <PluginFolderAccess name="Plexus" plugin={{ id: 'plexus' } as PluginRecord} />
      </QueryClientProvider>
    )

    expect(await screen.findByText('Could not load the folders shared with Plexus.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByText('/home/me/Vault')).toBeTruthy()
  })
})

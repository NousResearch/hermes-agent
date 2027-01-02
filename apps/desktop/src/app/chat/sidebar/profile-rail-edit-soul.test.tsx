import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import { getProfileSoul, updateProfileSoul } from '@/hermes'
import { en } from '@/i18n/en'
import { $connectionsRegistry } from '@/store/connections'
import { _resetFleetRosterForTests } from '@/store/fleet-roster'

import { ProfileRail } from './profile-switcher'

// Right-click → Edit SOUL.md on another gateway's square. A SOUL.md written to the
// active gateway instead would change a different agent of the same name.

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<object>()),
  getProfileSoul: vi.fn(),
  updateProfileSoul: vi.fn()
}))

vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({ initialValue, onChange }: { initialValue: string; onChange: (value: string) => void }) => (
    <textarea aria-label="SOUL.md" defaultValue={initialValue} onChange={event => onChange(event.target.value)} />
  )
}))

const REMOTE = { connectionId: 'gateway-a', connectionKind: 'remote', connectionLabel: 'Gateway A' } as const

const roster: DesktopAgentRoster = {
  agents: [
    { ...REMOTE, handle: 'hermes-gateway-a', profile: 'default' },
    { ...REMOTE, handle: 'scout', profile: 'scout' }
  ],
  sources: [{ connectionId: 'gateway-a', kind: 'remote', label: 'Gateway A', reachable: true }]
}

afterEach(() => {
  cleanup()
  _resetFleetRosterForTests()
  $connectionsRegistry.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('explains a missing SOUL.md and saves it to the gateway and profile that own the square', async () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { getAgentRoster: async () => roster }
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'gateway-a', kind: 'remote', label: 'Gateway A', url: 'https://gateway-a.example.com' }
    ],
    lastUsed: 'local',
    launchMode: 'primary',
    primary: 'local',
    version: 2
  } as DesktopConnectionsRegistry)
  vi.mocked(getProfileSoul).mockResolvedValue({ content: '', exists: false })
  vi.mocked(updateProfileSoul).mockResolvedValue({ ok: true })

  render(
    <MemoryRouter>
      <ProfileRail />
    </MemoryRouter>
  )
  fireEvent.contextMenu(await screen.findByRole('button', { name: 'scout · Gateway A' }))
  fireEvent.click(await screen.findByRole('menuitem', { name: en.profiles.editSoul }))

  const owner = { connectionId: 'gateway-a', profile: 'scout' }
  expect(await screen.findByText(en.profiles.soulMissing)).toBeTruthy()
  expect(getProfileSoul).toHaveBeenLastCalledWith('scout', owner)
  // Opening the editor must not create the file.
  expect(updateProfileSoul).not.toHaveBeenCalled()

  fireEvent.change(await screen.findByLabelText('SOUL.md'), { target: { value: '# Scout' } })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: en.profiles.saveSoul })))

  expect(updateProfileSoul).toHaveBeenCalledExactlyOnceWith('scout', '# Scout', owner)
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('locks a SOUL.md it could not read until Retry loads it', async () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { getAgentRoster: async () => roster }
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'gateway-a', kind: 'remote', label: 'Gateway A', url: 'https://gateway-a.example.com' }
    ],
    lastUsed: 'local',
    launchMode: 'primary',
    primary: 'local',
    version: 2
  } as DesktopConnectionsRegistry)
  vi.mocked(updateProfileSoul).mockClear()
  vi.mocked(getProfileSoul).mockReset().mockRejectedValueOnce(new Error('Could not read SOUL.md: EACCES'))

  render(
    <MemoryRouter>
      <ProfileRail />
    </MemoryRouter>
  )
  fireEvent.contextMenu(await screen.findByRole('button', { name: 'scout · Gateway A' }))
  fireEvent.click(await screen.findByRole('menuitem', { name: en.profiles.editSoul }))

  expect(await screen.findByText('Could not read SOUL.md: EACCES')).toBeTruthy()
  expect(screen.queryByLabelText('SOUL.md')).toBeNull()
  const saveButton = screen.getByRole('button', { name: en.profiles.saveSoul }) as HTMLButtonElement
  expect(saveButton.disabled).toBe(true)

  vi.mocked(getProfileSoul).mockResolvedValue({ content: '# Persona', exists: true })
  fireEvent.click(screen.getByRole('button', { name: en.common.retry }))

  expect(((await screen.findByLabelText('SOUL.md')) as HTMLTextAreaElement).value).toBe('# Persona')
  expect(saveButton.disabled).toBe(false)
  expect(updateProfileSoul).not.toHaveBeenCalled()
})

it('asks before Cancel drops an edited SOUL.md', async () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { getAgentRoster: async () => roster }
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'gateway-a', kind: 'remote', label: 'Gateway A', url: 'https://gateway-a.example.com' }
    ],
    lastUsed: 'local',
    launchMode: 'primary',
    primary: 'local',
    version: 2
  } as DesktopConnectionsRegistry)
  vi.mocked(getProfileSoul).mockReset().mockResolvedValue({ content: '# Persona', exists: true })

  render(
    <MemoryRouter>
      <ProfileRail />
    </MemoryRouter>
  )
  fireEvent.contextMenu(await screen.findByRole('button', { name: 'scout · Gateway A' }))
  fireEvent.click(await screen.findByRole('menuitem', { name: en.profiles.editSoul }))
  fireEvent.change(await screen.findByLabelText('SOUL.md'), { target: { value: '# Mine' } })
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))

  fireEvent.click(await screen.findByRole('button', { name: en.previewDraft.discardConfirm }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { listAllProfileSessions, type SessionInfo } from '@/hermes'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { stubMenuDomApis } from '@/test/jsdom'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn()
}))
vi.mock('@/themes/context', () => ({
  useTheme: () => ({
    availableThemes: [],
    clearThemePreview: vi.fn(),
    mode: 'dark',
    previewTheme: vi.fn(),
    resolvedMode: 'dark',
    setMode: vi.fn(),
    setTheme: vi.fn(),
    themeName: 'nous'
  })
}))
vi.mock('../settings/use-settings-search', () => ({
  useSettingsSearchCatalog: () => ({
    configEntries: [],
    credentialEntries: [],
    pluginEntries: [],
    settingEntries: [],
    subpageEntries: []
  })
}))

stubMenuDomApis()
afterEach(() => {
  cleanup()
  closeCommandPalette()
  vi.clearAllMocks()
})

function Location() {
  const location = useLocation()

  return (
    <output data-testid="location">
      {location.pathname}
      {location.search}
    </output>
  )
}

it('offers to go to a pasted id of a chat started in the app', async () => {
  const id = `local-${'0a'.repeat(32)}`
  vi.mocked(listAllProfileSessions).mockResolvedValue({ limit: 200, offset: 0, sessions: [], total: 0 })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  $commandPaletteOpen.set(true)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CommandPalette />
        <Location />
      </MemoryRouter>
    </QueryClientProvider>
  )

  fireEvent.change(screen.getByRole('combobox'), { target: { value: id } })
  const row = await waitFor(() => {
    const found = screen.getByRole('dialog').querySelector(`[data-value$="goto-${id}"]`)
    expect(found).not.toBeNull()

    return found!
  })
  fireEvent.click(row)
  await waitFor(() => expect(screen.getByTestId('location').textContent).toContain(id))
  client.clear()
})

it('lists only archived rows, not live pin backfill, and opens the selected archive id', async () => {
  const row = (id: string, profile: string, archived: boolean, pinned: boolean): SessionInfo => ({
    archived,
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 2,
    model: null,
    output_tokens: 0,
    pinned,
    preview: '',
    profile,
    source: 'desktop',
    started_at: 1,
    title: 'Atlas planning',
    tool_call_count: 0
  })

  // The all-profile archived endpoint intentionally appends active pins. Equal
  // titles across profiles must not hide the genuinely archived conversations.
  const live = row('live-pin', 'default', false, true)
  const archived = row('archived-research', 'research', true, false)
  const archivedPin = row('archived-pin', 'work', true, true)
  vi.mocked(listAllProfileSessions).mockImplementation(async (_limit, _min, archive) => ({
    limit: 200,
    offset: 0,
    sessions: archive === 'only' ? [live, archived, archivedPin] : [live],
    total: archive === 'only' ? 2 : 1
  }))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  $commandPaletteOpen.set(true)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CommandPalette />
        <Location />
      </MemoryRouter>
    </QueryClientProvider>
  )

  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'Atlas' } })
  const palette = screen.getByRole('dialog')
  await waitFor(() => expect(palette.querySelector('[data-value$="archived-archived-pin"]')).not.toBeNull())
  const archiveGroup = screen.getByText('Archived chats', { selector: '[cmdk-group-heading]' }).closest('[cmdk-group]')!
  expect([...archiveGroup.querySelectorAll('[cmdk-item]')].map(item => item.getAttribute('data-value'))).toEqual([
    'Atlas planning\u0001archived-archived-research',
    'Atlas planning\u0001archived-archived-pin'
  ])
  expect(palette.querySelectorAll('[data-value$="pinned-live-pin"]')).toHaveLength(1)
  expect(palette.querySelector('[data-value$="archived-live-pin"]')).toBeNull()
  fireEvent.click(archiveGroup.querySelector('[data-value$="archived-archived-research"]')!)
  await waitFor(() =>
    expect(screen.getByTestId('location').textContent).toContain('tab=sessions&session=archived-research')
  )
  expect($commandPaletteOpen.get()).toBe(false)
  client.clear()
})

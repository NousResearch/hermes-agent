import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { listAllProfileSessions, type SessionInfo } from '@/hermes'
import { $portalPinnedSortKey } from '@/store/agent-sidebar-preferences'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { $pinnedOrder } from '@/store/pinned-order'
import { $pinnedSessionIds } from '@/store/pinned-sessions'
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
  $portalPinnedSortKey.set('manual')
  $pinnedSessionIds.set([])
  $pinnedOrder.set([])
  vi.clearAllMocks()
})

const row = (id: string, title: string, last_active: number): SessionInfo => ({
  archived: false,
  ended_at: null,
  id,
  input_tokens: 0,
  is_active: false,
  last_active,
  message_count: 2,
  model: null,
  output_tokens: 0,
  pinned: true,
  preview: '',
  profile: 'default',
  source: 'desktop',
  started_at: last_active,
  title,
  tool_call_count: 0
})

async function pinnedLabels() {
  const palette = screen.getByRole('dialog')
  await waitFor(() => expect(palette.querySelector('[data-value$="pinned-zulu"]')).not.toBeNull())
  const group = screen.getByText('Pinned', { selector: '[cmdk-group-heading]' }).closest('[cmdk-group]')!

  return [...group.querySelectorAll('[cmdk-item]')].map(item => item.getAttribute('data-value')?.split('\u0001')[0])
}

it('orders the palette Pinned group with the same key as the sidebar', async () => {
  vi.mocked(listAllProfileSessions).mockImplementation(async () => ({
    limit: 200,
    offset: 0,
    sessions: [row('zulu', 'Zulu', 300), row('alpha', 'Alpha', 100), row('middle', 'Middle', 200)],
    total: 3
  }))
  $pinnedSessionIds.set(['zulu', 'alpha', 'middle'])
  $pinnedOrder.set(['zulu', 'alpha', 'middle'])
  $portalPinnedSortKey.set('manual')
  $commandPaletteOpen.set(true)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )

  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'l' } })
  expect(await pinnedLabels()).toEqual(['Zulu', 'Alpha', 'Middle'])
  // The palette follows the same store the sidebar's header control writes.
  act(() => $portalPinnedSortKey.set('name'))
  await waitFor(() => {
    const group = screen.getByText('Pinned', { selector: '[cmdk-group-heading]' }).closest('[cmdk-group]')!
    const labels = [...group.querySelectorAll('[cmdk-item]')].map(item =>
      item.getAttribute('data-value')?.split('\u0001')[0]
    )
    expect(labels).toEqual(['Alpha', 'Middle', 'Zulu'])
  })
  client.clear()
})

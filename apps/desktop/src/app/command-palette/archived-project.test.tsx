import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { $projectTree } from '@/store/project-tree'
import { stubMenuDomApis } from '@/test/jsdom'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn(async () => ({ limit: 200, offset: 0, sessions: [], total: 0 }))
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
  $projectTree.set([])
})

it('leaves the folder of an archived project out of the project rows', async () => {
  const auto = { isAuto: true, repos: [], sessionCount: 1 }
  $projectTree.set([
    { ...auto, id: '/work/docs', label: 'docs', path: '/work/docs' },
    { ...auto, id: '/work/retired', inArchivedProject: true, label: 'retired', path: '/work/retired' }
  ])
  $commandPaletteOpen.set(true)
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )

  const palette = screen.getByRole('dialog')
  // The rows are drawn just after the palette opens.
  await waitFor(() => expect(palette.querySelector('[data-value$="project-/work/docs"]')).not.toBeNull())
  expect(palette.querySelector('[data-value$="project-/work/retired"]')).toBeNull()
})

// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { createRef } from 'react'
import { MemoryRouter, useSearchParams } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import {
  $commandPaletteOpen,
  $commandPalettePage,
  $settingsSearchAgent,
  closeCommandPalette
} from '@/store/command-palette'
import { $shellChoice } from '@/store/shell-variant'

import { ConfigSettings } from './config-settings'
import { SECTIONS } from './constants'
import { SettingsOwnerContext } from './profile-scope'
import { RARE_FIELDS } from './rare-fields'

const DEFAULTS = {
  code_execution: { mode: 'project' },
  desktop: { repo_scan_enabled: true, repo_scan_exclude_paths: [], repo_scan_roots: [] },
  file_read_max_chars: 100000,
  terminal: { cwd: '.', env_passthrough: [], persistent_shell: true }
}

const getHermesConfigRecord = vi.fn()
const getHermesConfigDefaults = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: () => 'default',
  getElevenLabsVoices: () => Promise.resolve({ available: false }),
  getHermesConfigDefaults: () => getHermesConfigDefaults(),
  getHermesConfigRecord: () => getHermesConfigRecord(),
  getHermesConfigSchema: () => Promise.resolve({ fields: {} }),
  saveHermesConfig: () => Promise.resolve({ ok: true }),
  setApiRequestProfile: () => {}
}))

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  $shellChoice.set(true)
  getHermesConfigDefaults.mockResolvedValue(DEFAULTS)
  getHermesConfigRecord.mockResolvedValue(DEFAULTS)
})

afterEach(() => {
  cleanup()
  closeCommandPalette()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

const row = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)

function Page({ owner }: { owner?: { connectionId: string; profile: string } }) {
  const [params] = useSearchParams()

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <output data-testid="field">{params.get('field') ?? ''}</output>
      <ConfigSettings
        activeSectionId="workspace"
        agentLayout={Boolean(owner)}
        importInputRef={createRef()}
        subpage={owner ? undefined : (params.get('page') ?? 'projects')}
      />
    </SettingsOwnerContext.Provider>
  )
}

const open = (query = '', owner?: { connectionId: string; profile: string }) =>
  render(
    <MemoryRouter initialEntries={[`/settings?tab=config:workspace${query}`]}>
      <QueryClientProvider client={new QueryClient()}>
        <Page owner={owner} />
      </QueryClientProvider>
    </MemoryRouter>
  )

it('leaves untouched rare settings out, with their tabs, and names how many in one line', async () => {
  open()

  await waitFor(() => expect(row('desktop.repo_scan_enabled')).toBeTruthy())
  expect(row('desktop.repo_scan_roots')).toBeNull()
  // Shell and Files hold nothing else, so neither tab opens onto an empty page.
  expect(screen.queryByRole('tab', { name: /shell/i })).toBeNull()
  // Two here, two behind each dropped tab.
  expect(globalThis.document.querySelector('[data-slot="rare-fields-note"]')?.textContent).toContain('6')
})

it('keeps a changed rare setting on the page, also once it is edited back to its default', async () => {
  getHermesConfigRecord.mockResolvedValue({ ...DEFAULTS, desktop: { ...DEFAULTS.desktop, repo_scan_roots: ['/work'] } })
  open()

  const field = await screen.findByDisplayValue('/work')
  fireEvent.change(field, { target: { value: '' } })
  fireEvent.blur(field)

  await waitFor(() => expect((field as HTMLInputElement).value).toBe(''))
  expect(field.isConnected).toBe(true)
  expect(row('desktop.repo_scan_exclude_paths')).toBeNull()
})

it('shows the setting a search result opened, and keeps it after the link is consumed', async () => {
  open('&page=shell&field=terminal.persistent_shell')

  await waitFor(() => expect(row('terminal.persistent_shell')).toBeTruthy())
  await waitFor(() => expect(screen.getByTestId('field').textContent).toBe(''))
  expect(row('terminal.persistent_shell')).toBeTruthy()
  expect(row('terminal.env_passthrough')).toBeNull()
})

it('hides nothing when the defaults cannot be read, and never opens a subpage empty', async () => {
  getHermesConfigDefaults.mockRejectedValue(new Error('older backend'))
  open()
  await waitFor(() => expect(row('desktop.repo_scan_roots')).toBeTruthy())
  cleanup()

  getHermesConfigDefaults.mockResolvedValue(DEFAULTS)
  open('&page=shell')
  await waitFor(() => expect(row('terminal.persistent_shell')).toBeTruthy())
})

it('searches the settings of the agent whose page the line is on', async () => {
  const owner = { connectionId: 'studio', profile: 'research' }
  open('', owner)

  fireEvent.click(await screen.findByRole('button', { name: 'Search settings' }))
  expect($commandPaletteOpen.get()).toBe(true)
  expect($commandPalettePage.get()).toBe('settings')
  expect($settingsSearchAgent.get()).toEqual(owner)
})

it('lists only settings that search can find', () => {
  const searchable = new Set(SECTIONS.flatMap(section => section.keys))

  expect([...RARE_FIELDS].filter(key => !searchable.has(key))).toEqual([])
})

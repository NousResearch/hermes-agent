// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { createRef } from 'react'
import { MemoryRouter, useSearchParams } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { $shellChoice } from '@/store/shell-variant'
import type { ConfigFieldSchema } from '@/types/hermes'

import { AgentConfigFields } from './agent-config-fields'
import { ConfigSettings } from './config-settings'
import { SECTIONS } from './constants'
import { SettingsOwnerContext } from './profile-scope'
import { RARE_FIELDS, useRareFields } from './rare-fields'
import { RareFieldsNote, RareFieldsNotePage } from './rare-fields-note'

const DEFAULTS = {
  code_execution: { mode: 'project' },
  desktop: { repo_scan_enabled: true, repo_scan_exclude_paths: [], repo_scan_roots: [] },
  file_read_max_chars: 100000,
  timezone: '',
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
  $shellChoice.set(null)
  vi.clearAllMocks()
})

const row = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)

function Page({ owner }: { owner?: { connectionId: string; profile: string } }) {
  const [params, setParams] = useSearchParams()
  const section = params.get('section') ?? 'workspace'

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <output data-testid="field">{params.get('field') ?? ''}</output>
      <ConfigSettings
        activeSectionId={section}
        agentLayout={Boolean(owner)}
        importInputRef={createRef()}
        subpage={owner ? undefined : (params.get('page') ?? (section === 'chat' ? 'behavior' : 'projects'))}
      />
      <button onClick={() => setParams({ section: 'chat' })}>to chat</button>
      <button onClick={() => setParams({ section: 'workspace' })}>to workspace</button>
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
  expect(screen.getByRole('tab', { name: /projects/i, selected: true })).toBeTruthy()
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

it('shows the left-out settings and tabs until the reader leaves the section', async () => {
  open()
  fireEvent.click(await screen.findByRole('button', { name: 'Show' }))

  expect(row('desktop.repo_scan_roots')).toBe(globalThis.document.activeElement)
  expect(globalThis.document.querySelector('[data-slot="rare-fields-note"]')).toBeNull()

  // The dropped tabs are back, and it holds from one to the next.
  fireEvent.click(screen.getByRole('tab', { name: /shell/i }))
  await waitFor(() => expect(row('terminal.env_passthrough')).toBeTruthy())
  fireEvent.click(screen.getByRole('tab', { name: /projects/i }))
  await waitFor(() => expect(row('desktop.repo_scan_roots')).toBeTruthy())

  fireEvent.click(screen.getByRole('button', { name: 'to chat' }))
  await waitFor(() => expect(row('timezone')).toBeTruthy())
  fireEvent.click(screen.getByRole('button', { name: 'to workspace' }))
  await waitFor(() => expect(row('desktop.repo_scan_enabled')).toBeTruthy())
  expect(row('desktop.repo_scan_roots')).toBeNull()
})

it("opens the fold an agent page keeps them in, and shows a linked subpage's settings", async () => {
  const owner = { connectionId: 'studio', profile: 'research' }
  open('', owner)
  fireEvent.click(await screen.findByRole('button', { name: 'Show' }))
  expect(row('terminal.persistent_shell')?.closest('details')?.open).toBe(true)
  // The first one on the page, above the fold.
  expect(row('code_execution.mode')).toBe(globalThis.document.activeElement)
  cleanup()

  open('&page=shell', owner)
  await waitFor(() => expect(row('terminal.persistent_shell')).toBeTruthy())
  expect(row('file_read_max_chars')).toBeNull()
})

const BACKENDS = {
  agent: { max_turns: 90 },
  terminal: {
    backend: 'local',
    daytona_image: 'shipped',
    docker_image: 'shipped',
    modal_image: 'shipped',
    timeout: 180
  }
}

const entry = (key: string): [string, ConfigFieldSchema] => [key, { type: 'string' }]

/** The terminal page's rows for the backend in use, across re-renders of one visit. */
function useBackendRows(backend: string) {
  const fields = ['backend', 'timeout', 'docker_image', 'modal_image', 'daytona_image'].map(key =>
    entry(`terminal.${key}`)
  )

  return useRareFields({
    config: { ...BACKENDS, terminal: { ...BACKENDS.terminal, backend } },
    connectionId: null,
    enabled: true,
    fields,
    scope: undefined,
    sectionId: 'advanced',
    subpage: 'terminal',
    target: null
  }).visible.map(([key]) => key)
}

it('shows only the image of the backend in use, and follows a switch at once', async () => {
  getHermesConfigDefaults.mockResolvedValue(BACKENDS)
  const client = new QueryClient()

  const rows = renderHook(({ backend }) => useBackendRows(backend), {
    initialProps: { backend: 'local' },
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  })

  await waitFor(() => expect(rows.result.current).toEqual(['terminal.backend', 'terminal.timeout']))

  for (const backend of ['docker', 'modal', 'daytona']) {
    rows.rerender({ backend })
    expect(rows.result.current).toEqual(['terminal.backend', 'terminal.timeout', `terminal.${backend}_image`])
  }
})

it('puts that image under the backend picker on an agent page, not in the Advanced fold', () => {
  const { container } = render(
    <AgentConfigFields
      backendImage="terminal.docker_image"
      fields={['terminal.backend', 'agent.max_turns', 'terminal.timeout', 'terminal.docker_image'].map(entry)}
      renderField={([key]) => (
        <div data-setting key={key}>
          {key}
        </div>
      )}
      sectionId="advanced"
    />
  )

  const outsideFold = [...container.querySelectorAll('[data-setting]')].filter(node => !node.closest('details'))
  expect(outsideFold.map(node => node.textContent)).toEqual([
    'terminal.backend',
    'terminal.docker_image',
    'agent.max_turns'
  ])
})

it('draws the line after a fold its fields sit in, not inside it', () => {
  const { container } = render(
    <MemoryRouter>
      <RareFieldsNotePage>
        <details>
          <RareFieldsNote count={1} onShow={() => {}} />
        </details>
      </RareFieldsNotePage>
    </MemoryRouter>
  )

  const note = container.querySelector('[data-slot="rare-fields-note"]')
  expect(note?.closest('details')).toBeNull()
  expect(note?.textContent).toContain('1')
})

it('never hides a safety switch', () => {
  const safety = SECTIONS.find(section => section.id === 'safety')?.keys ?? []

  expect(safety).toContain('security.redact_secrets')
  expect(safety.filter(key => RARE_FIELDS.has(key))).toEqual([])
})

it('lists only settings that search can find', () => {
  const searchable = new Set(SECTIONS.flatMap(section => section.keys))

  expect([...RARE_FIELDS].filter(key => !searchable.has(key))).toEqual([])
})

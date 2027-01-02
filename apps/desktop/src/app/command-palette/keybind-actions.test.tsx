// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'
import type * as HermesApi from '@/hermes'
import { getHermesConfigRecord, listAllProfileSessions } from '@/hermes'
import { en } from '@/i18n/en'
import { allKeybindActions, type KeybindActionMeta, KEYBINDS_AREA } from '@/lib/keybinds/actions'
import { comboTokens } from '@/lib/keybinds/combo'
import { registerBuiltinActionRunner } from '@/lib/keybinds/plugin-actions'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { $bindings, resetBinding, setBinding } from '@/store/keybinds'
import { $sessions } from '@/store/session'
import { onSwitcherTabDown, openOrAdvanceSwitcher, switcherActive } from '@/store/session-switcher'
import { stubMenuDomApis } from '@/test/jsdom'
import type { SessionInfo } from '@/types/hermes'

import { keybindActionRows } from './keybind-actions'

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
void getHermesConfigRecord
void listAllProfileSessions
let stopRunner: (() => void) | undefined

afterEach(() => {
  cleanup()
  closeCommandPalette()
  stopRunner?.()
  stopRunner = undefined
  resetBinding('session.archive')
  resetBinding('session.undoArchive')
  window.localStorage.clear()
  vi.clearAllMocks()
})

function renderPalette() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  $commandPaletteOpen.set(true)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )

  return client
}

const findRow = async (id: string) => {
  let row: Element | null = null

  await waitFor(() => {
    row = screen.getByRole('dialog').querySelector(`[data-value$="${id}"]`)
    expect(row).not.toBeNull()
  })

  return row!
}

it('lists a Keyboard Shortcuts action when its name is typed and runs it when selected', async () => {
  const ran: string[] = []
  const opener = window.document.body.appendChild(window.document.createElement('button'))
  opener.focus()
  stopRunner = registerBuiltinActionRunner(id => {
    // The palette is gone by the time the action runs, so it cannot take focus back, and actions
    // that go by focus ("Close tab") see what was focused before it opened.
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(window.document.activeElement).toBe(opener)
    ran.push(id)

    return id === 'session.archive'
  })
  const client = renderPalette()

  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'archive current' } })

  const row = await findRow('keybind-session.archive')
  expect(row.textContent).toContain(en.keybinds.actions['session.archive'])

  fireEvent.click(row)

  // jsdom plays no exit animation, so the palette retires on its 1 s fallback.
  await waitFor(() => expect(ran).toEqual(['session.archive']), { timeout: 5000 })
  expect($commandPaletteOpen.get()).toBe(false)
  opener.remove()
  client.clear()
})

it('steps to the next session without leaving the session switcher waiting for a key-up', () => {
  const next = allKeybindActions().find(action => action.id === 'session.next')!
  $sessions.set([{ id: 'one' }, { id: 'two' }] as SessionInfo[])
  stopRunner = registerBuiltinActionRunner(() => {
    onSwitcherTabDown()
    openOrAdvanceSwitcher(1)

    return true
  })

  keybindActionRows([next], en, new Set())[0].run()
  expect(switcherActive()).toBe(false)
  $sessions.set([])
})

it('finds a row the palette already has by its Keyboard Shortcuts name, without a second row', async () => {
  const client = renderPalette()

  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'open settings' } })

  await findRow('nav-settings')
  expect(screen.getByRole('dialog').querySelector('[data-value$="keybind-nav.settings"]')).toBeNull()
  client.clear()
})

it('shows the live shortcut beside each action, following a user rebind', async () => {
  setBinding('session.archive', ['alt+shift+a'])
  const client = renderPalette()

  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'archive' } })

  const rebind = await findRow('keybind-session.archive')
  expect(rebind.querySelector('[data-slot="kbd-group"]')?.getAttribute('aria-label')).toBe(
    comboTokens('alt+shift+a').join(' ')
  )

  const undo = await findRow('keybind-session.undoArchive')
  expect(undo.querySelector('[data-slot="kbd-group"]')?.getAttribute('aria-label')).toBe(comboTokens('mod+z').join(' '))
  expect($bindings.get()['session.archive']).toEqual(['alt+shift+a'])
  client.clear()
})

it('skips actions the palette already lists and runs a contributed action through its own handler', () => {
  const archive = allKeybindActions().find(action => action.id === 'session.archive')!
  const fresh = allKeybindActions().find(action => action.id === 'session.new')!
  const chordOnly = allKeybindActions().filter(action =>
    ['nav.commandPalette', 'session.slot.1', 'view.tabSlot.9', 'profile.switch.18'].includes(action.id)
  )
  expect(chordOnly).toHaveLength(4)
  const rows = keybindActionRows([archive, fresh, ...chordOnly], en, new Set(['session.new']))

  expect(rows.map(row => row.action)).toEqual(['session.archive'])
  expect(rows[0].label).toBe('Archive current session')

  let ran = 0
  const ctx = createPluginContext('demo')
  const dispose = ctx.register({
    id: 'new-thing',
    area: KEYBINDS_AREA,
    data: {
      id: 'demo.newThing',
      category: 'view',
      defaults: [],
      label: 'Demo: new thing',
      run: () => void (ran += 1)
    }
  })
  const meta: KeybindActionMeta = {
    id: 'demo.newThing',
    category: 'view',
    defaults: [],
    label: 'Demo: new thing'
  }

  keybindActionRows([meta], en, new Set())[0].run()
  expect(ran).toBe(1)
  dispose()
})

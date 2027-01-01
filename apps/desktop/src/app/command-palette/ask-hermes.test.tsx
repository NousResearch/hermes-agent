/** "Ask Hermes" is the answer when nothing matches, and never gets in the way of a match. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type * as HermesApi from '@/hermes'
import { $hermesQuestions } from '@/store/ask-hermes'
import { closeCommandPalette, openCommandPalette, openCommandPalettePage } from '@/store/command-palette'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import { SettingsPageSearchResults } from '../settings/settings-page-search'

import { PALETTE_AREA } from './contrib'

import { CommandPalette } from './index'

const listSessions = vi.hoisted(() => vi.fn())
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: listSessions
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

const doc = window.document
const rows = () => [...doc.querySelectorAll('[cmdk-item]')]
const marked = () => doc.querySelector('[cmdk-item][aria-selected="true"]')
const asked = () => $hermesQuestions.get().map(question => question.text)
const ran = vi.fn()
let dispose: () => void

beforeEach(() => {
  stubMenuDomApis()
  $shellChoice.set(true)
  listSessions.mockImplementation(async () => ({ sessions: [] }))
  dispose = registry.registerMany([
    { area: PALETTE_AREA, data: { id: 'test.zebra', label: 'Zebra', run: ran }, id: 'test.zebra' }
  ])
})

afterEach(() => {
  vi.unstubAllGlobals()
  closeCommandPalette()
  cleanup()
  dispose()
  ran.mockClear()
  $hermesQuestions.set([])
})

async function openPalette(open: () => void = openCommandPalette) {
  open()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )
  await vi.waitFor(() => expect(rows().length).toBeGreaterThan(1))

  const box = screen.getByRole<HTMLInputElement>('combobox')
  // Real scheduling, as in enter-after-typing.test.tsx.
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', false)

  return {
    enter: (init: KeyboardEventInit = {}) =>
      box.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Enter', ...init })),
    type: (text: string) => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(box, text)
      box.dispatchEvent(new Event('input', { bubbles: true }))
    }
  }
}

it('is the only row, and what Enter chooses, when nothing matches', async () => {
  const { enter, type } = await openPalette()
  type('where is the read-aloud voice')
  await vi.waitFor(() => expect(marked()?.textContent).toBe('Ask Hermes: “where is the read-aloud voice”'))
  expect(rows()).toHaveLength(1)

  enter()
  expect(asked()).toEqual(['where is the read-aloud voice'])
})

it('stays last under a match, also when Enter comes before the match is listed', async () => {
  const { enter, type } = await openPalette()
  type('no such thing')
  await vi.waitFor(() => expect(marked()?.textContent).toContain('Ask Hermes'))

  type('zebra')
  enter()

  expect(ran).toHaveBeenCalledOnce()
  expect(asked()).toEqual([])
  expect(rows().at(-1)?.textContent).toContain('Ask Hermes')
})

it('does not take Enter for a chat that is still loading, held down or not', async () => {
  const answers: ((page: unknown) => void)[] = []
  listSessions.mockImplementation(() => new Promise(resolve => answers.push(resolve)))
  const { enter, type } = await openPalette()
  type('quarterly budget')
  await vi.waitFor(() => expect(rows().at(-1)?.textContent).toContain('Ask Hermes'))
  enter()
  expect(asked()).toEqual([])

  listSessions.mockImplementation(async () => ({ sessions: [] }))
  answers.forEach(answer => answer({ sessions: [] }))
  await vi.waitFor(() => expect(marked()?.textContent).toContain('Ask Hermes'))
  enter({ repeat: true })
  expect(asked()).toEqual([])

  enter()
  expect(asked()).toEqual(['quarterly budget'])
})

it('can be chosen when a list never answers, as when its machine is off', async () => {
  listSessions.mockImplementation(() => new Promise(() => {}))
  const { enter, type } = await openPalette()
  type('quarterly budget')
  await vi.waitFor(() => expect(marked()?.textContent).toContain('Ask Hermes'), { timeout: 10_000 })
  enter()
  expect(asked()).toEqual(['quarterly budget'])
}, 15_000)

it('is offered in the Settings search, but not on a page that picks one thing', async () => {
  const settings = await openPalette(() => openCommandPalettePage('settings'))
  settings.type('no such setting')
  await vi.waitFor(() => expect(marked()?.textContent).toContain('Ask Hermes'))
  closeCommandPalette()
  cleanup()

  const theme = await openPalette(() => openCommandPalettePage('theme'))
  theme.type('no such theme')
  await vi.waitFor(() => expect(rows()).toHaveLength(0))
})

it('is offered under the results of a Settings page search', () => {
  render(
    <MemoryRouter>
      <SettingsPageSearchResults entries={[]} query="stop showing thinking" />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: 'Ask Hermes: “stop showing thinking”' }))

  expect(asked()).toEqual(['stop showing thinking'])
})

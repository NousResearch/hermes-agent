/** Enter runs the row on top of the list, whichever rows were listed before the last letter. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type * as HermesApi from '@/hermes'
import { closeCommandPalette, openCommandPalette } from '@/store/command-palette'
import { stubMenuDomApis } from '@/test/jsdom'

import { PALETTE_AREA } from './contrib'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn(async () => ({ sessions: [] }))
}))
const previewTheme = vi.hoisted(() => vi.fn())
vi.mock('@/themes/context', () => ({
  useTheme: () => ({
    availableThemes: [],
    clearThemePreview: vi.fn(),
    mode: 'dark',
    previewTheme,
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
const ran = vi.fn()
/** Lets React finish the rows that follow the text. */
const settle = () => new Promise(resolve => setTimeout(resolve, 30))
let dispose: () => void

beforeEach(() => {
  stubMenuDomApis()
  dispose = registry.registerMany(
    ['Zebra one', 'Zebra two', 'Zeppelin'].map(label => ({
      area: PALETTE_AREA,
      data: { id: `test.${label}`, label, run: () => ran(label) },
      id: `test.${label}`
    }))
  )
})

afterEach(() => {
  vi.unstubAllGlobals()
  closeCommandPalette()
  cleanup()
  dispose()
  ran.mockClear()
  previewTheme.mockClear()
})

/** Mounts the open palette and returns ways to type and press a key as a browser does. */
async function openPalette() {
  openCommandPalette()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )
  await vi.waitFor(() => expect(rows().length).toBeGreaterThan(1))

  const box = screen.getByRole<HTMLInputElement>('combobox')
  // Real scheduling: `act` would run React's follow-up render together with cmdk's effects.
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', false)

  const press = (key: string) =>
    box.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key }))

  const type = (text: string) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(box, box.value + text)
    box.dispatchEvent(new Event('input', { bubbles: true }))
  }

  return { press, type }
}

// "z" drops the row marked on opening, "zep" the one marked for "ze", "zebra t" the one for "zebra ".
it.each(['z', 'zep', 'zebra', 'zebra t'])('typing "%s" marks the top row, and Enter runs it', async query => {
  const { press, type } = await openPalette()

  for (const letter of query) {
    type(letter)
    await settle()
  }

  expect(rows()[0]?.textContent?.toLowerCase()).toContain(query)
  expect(marked()).toBe(rows()[0])

  press('Enter')
  expect(ran).toHaveBeenCalledExactlyOnceWith(rows()[0]?.textContent)
})

it('runs the row for the typed text when Enter comes before that row is listed', async () => {
  const { press, type } = await openPalette()
  type('zeppelin')
  press('Enter')

  expect(ran).toHaveBeenCalledExactlyOnceWith('Zeppelin')
})

it.each([
  ['the row that came late to the top', 0, 'Zebra'],
  ['the row picked with the arrows', 1, 'Zebra two']
])('Enter runs %s', async (_name, downs, expected) => {
  const { press, type } = await openPalette()
  type('zebra')
  await settle()

  for (let i = 0; i < downs; i += 1) {
    press('ArrowDown')
    await settle()
  }

  const disposeLate = registry.registerMany([
    { area: PALETTE_AREA, data: { id: 'test.late', label: 'Zebra', run: () => ran('Zebra') }, id: 'test.late' }
  ])

  await vi.waitFor(() => expect(rows()[0]?.textContent).toBe('Zebra'))
  await settle()
  press('Enter')
  disposeLate()

  expect(ran).toHaveBeenCalledExactlyOnceWith(expected)
})

it('keeps a picked row through two late rows, and takes the top row once the picked one is gone', async () => {
  const add = (label: string) =>
    registry.registerMany([
      { area: PALETTE_AREA, data: { id: `test.${label}`, label, run: () => ran(label) }, id: `test.${label}` }
    ])

  const undo = [add('Open report'), add('Copy report')]
  const { press, type } = await openPalette()
  type('report')
  await settle()
  const first = rows()[0]?.textContent
  press('ArrowDown')
  await settle()

  undo.push(add('Report review'))
  await vi.waitFor(() => expect(rows()[0]?.textContent).toBe('Report review'))
  await settle()
  press('ArrowUp')
  await settle()
  expect(marked()?.textContent).toBe(first)

  undo.push(add('Report'))
  await vi.waitFor(() => expect(rows()[0]?.textContent).toBe('Report'))
  await settle()
  expect(marked()?.textContent).toBe(first)

  undo[first === 'Open report' ? 0 : 1]!()
  undo[3]!()
  await vi.waitFor(() => expect(rows()[0]?.textContent).toBe('Report review'))
  await settle()
  undo.push(add('Report'))
  await vi.waitFor(() => expect(rows()[0]?.textContent).toBe('Report'))
  await settle()
  press('Enter')
  undo.forEach(off => off())

  expect(ran).toHaveBeenCalledExactlyOnceWith('Report')
})

it('previews a color mode when it is picked, not when its page opens', async () => {
  const { press, type } = await openPalette()
  type('change color mode')
  await settle()
  press('Enter')
  await vi.waitFor(() => expect(marked()?.textContent).toContain('Light'))
  await settle()
  expect(previewTheme).not.toHaveBeenCalled()

  press('ArrowDown')
  await settle()
  expect(previewTheme).toHaveBeenLastCalledWith('nous', 'dark')
  press('ArrowUp')
  await settle()
  expect(previewTheme).toHaveBeenLastCalledWith('nous', 'light')
})

it('marks the first row of a page opened with the arrows', async () => {
  const { press } = await openPalette()

  for (let left = rows().length; left > 0 && marked()?.textContent !== 'Change theme'; left -= 1) {
    press('ArrowDown')
    await settle()
  }

  press('Enter')
  await vi.waitFor(() => expect(rows().length).toBeLessThan(10))
  await settle()

  expect(marked()).toBe(rows()[0])
})

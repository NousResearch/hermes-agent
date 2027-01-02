import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { en } from '@/i18n/en'
import { $appQuestion } from '@/store/app-question'
import {
  $commandPaletteOpen,
  closeCommandPalette,
  openCommandPalette,
  openCommandPalettePage
} from '@/store/command-palette'
import { stubMenuDomApis } from '@/test/jsdom'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn(async () => ({ limit: 200, offset: 0, sessions: [], total: 0 }))
}))

stubMenuDomApis()
afterEach(() => {
  cleanup()
  closeCommandPalette()
})

const copy = en.commandCenter
const field = () => screen.getByRole('combobox')
const placeholder = () => field().getAttribute('placeholder')
const escape = (from: HTMLElement = field()) => fireEvent.keyDown(from, { key: 'Escape' })

function renderPalette() {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

it('steps back one page per Escape and closes only from the first list', async () => {
  renderPalette()
  act(() => openCommandPalette())

  // Two pages deep, so one press taking two steps shows too.
  fireEvent.click(await screen.findByText(copy.changeTheme))
  fireEvent.click(await screen.findByText(copy.installTheme.title))
  expect(placeholder()).toBe(copy.installTheme.placeholder)

  fireEvent.change(field(), { target: { value: 'mono' } })
  escape()
  expect($commandPaletteOpen.get()).toBe(true)
  expect(placeholder()).toBe(en.settings.appearance.themeDesc)
  expect(field()).toHaveProperty('value', '')

  // From the Back button too: Escape is the dialog's, wherever focus is in it.
  const back = screen.getByRole('button', { name: new RegExp(copy.back) })
  back.focus()
  escape(back)
  expect($commandPaletteOpen.get()).toBe(true)
  expect(placeholder()).toBe(copy.searchPlaceholder)
  expect(field().matches(':focus')).toBe(true)

  escape()
  expect($commandPaletteOpen.get()).toBe(false)
})

it('closes on one Escape from the page it was opened on', async () => {
  renderPalette()
  act(() => openCommandPalettePage('theme'))

  // A page entered from there still steps back to it.
  fireEvent.click(await screen.findByText(copy.installTheme.title))
  escape()
  expect(placeholder()).toBe(en.settings.appearance.themeDesc)

  escape()
  expect($commandPaletteOpen.get()).toBe(false)
})

it('steps back again once Back has left the page it was opened on', async () => {
  renderPalette()
  act(() => openCommandPalettePage('theme'))

  fireEvent.click(screen.getByRole('button', { name: new RegExp(copy.back) }))
  fireEvent.click(await screen.findByText(copy.changeTheme))
  expect(placeholder()).toBe(en.settings.appearance.themeDesc)

  escape()
  expect($commandPaletteOpen.get()).toBe(true)
  expect(placeholder()).toBe(copy.searchPlaceholder)
})

it('waits for the question whether to quit when something opens it meanwhile', async () => {
  $appQuestion.set({ id: 1, keep: () => undefined })
  renderPalette()
  act(() => openCommandPalette())
  expect(screen.queryByRole('combobox')).toBeNull()

  act(() => $appQuestion.set(null))
  expect(await screen.findByRole('combobox')).toBeTruthy()
})

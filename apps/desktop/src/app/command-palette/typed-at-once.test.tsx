/**
 * Letters typed right after ⌘K reach the palette's box, all of them and in order, and never the
 * message being written, whatever the chat behind it does with focus meanwhile.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { focusComposerInput, onComposerFocusRequest } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { FindBar } from '@/components/find-bar'
import { registry } from '@/contrib/registry'
import type * as HermesApi from '@/hermes'
import { en } from '@/i18n/en'
import { IS_MAC } from '@/lib/keybinds/combo'
import { type PluginAppActionId, runPluginAppAction } from '@/lib/keybinds/plugin-actions'
import { $commandPaletteOpen, closeCommandPalette, openCommandPalettePage } from '@/store/command-palette'
import { closeFindBar } from '@/store/find-in-page'
import { SESSION_SEARCH_FOCUS_EVENT } from '@/store/layout'
import { stubMenuDomApis } from '@/test/jsdom'

import { PALETTE_AREA } from './contrib'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn(async () => ({ sessions: [] }))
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

const deps = {
  archiveSelectedSession: vi.fn(),
  openNewSessionTab: vi.fn(),
  requestGateway: vi.fn(),
  startFreshSession: vi.fn(),
  toggleCommandCenter: vi.fn(),
  toggleSelectedPin: vi.fn()
}

const doc = window.document
const box = () => doc.querySelector<HTMLInputElement>('[cmdk-input]')

function App() {
  useKeybinds(deps)

  return (
    <>
      <CommandPalette />
      <FindBar />
    </>
  )
}

let composer: HTMLElement
let stopFocusRequests: () => void

/** One key as the browser delivers it: to whatever has focus, which inserts it unless prevented. */
function press(key: string, init: KeyboardEventInit = {}): void {
  const target = doc.activeElement ?? doc.body
  const event = new KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    code: `Key${key.toUpperCase()}`,
    key,
    ...init
  })

  if (!target.dispatchEvent(event) || key.length > 1 || event.ctrlKey || event.metaKey) {
    return
  }

  if (target === composer) {
    composer.append(key)
  } else if (target instanceof HTMLInputElement) {
    const start = target.selectionStart ?? 0
    const end = target.selectionEnd ?? 0
    const value = target.value.slice(0, start) + key + target.value.slice(end)

    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(target, value)
    target.setSelectionRange(start + 1, start + 1)
    target.dispatchEvent(new Event('input', { bubbles: true }))
  }
}

const pressShortcut = () => press('k', IS_MAC ? { metaKey: true } : { ctrlKey: true })
const frame = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve)))

beforeEach(() => {
  stubMenuDomApis()
  composer = doc.createElement('div')
  composer.dataset.slot = RICH_INPUT_SLOT
  composer.tabIndex = 0
  // jsdom has no editing: say what a browser would.
  Object.defineProperty(composer, 'isContentEditable', { value: true })
  doc.body.append(composer)
  stopFocusRequests = onComposerFocusRequest(({ typeChar }) => {
    composer.append(typeChar ?? '')
    focusComposerInput(composer)
  })
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <App />
      </MemoryRouter>
    </QueryClientProvider>
  )
  composer.focus()
  // Real scheduling: `act` would run everything the shortcut leaves for later.
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', false)
})

afterEach(() => {
  closeCommandPalette()
  vi.unstubAllGlobals()
  cleanup()
  stopFocusRequests()
  composer.remove()
})

it('has its box focused before the shortcut ends, so the next letter cannot go elsewhere', () => {
  pressShortcut()
  press('g')
  press('o')

  expect(doc.activeElement).toBe(box())
  expect(box()?.value).toBe('go')
  expect(composer.textContent).toBe('')
})

it('focuses a seeded page synchronously with the caret at the end', () => {
  openCommandPalettePage('settings', 'seed')

  expect(doc.activeElement).toBe(box())
  expect(box()?.value).toBe('seed')
  expect(box()?.selectionStart).toBe(4)
  expect(box()?.selectionEnd).toBe(4)

  press('x')
  expect(box()?.value).toBe('seedx')
})

it('keeps Tab and Shift+Tab inside the modal palette', () => {
  openCommandPalettePage('settings')

  const back = doc.querySelector<HTMLButtonElement>('[role="dialog"] button')
  expect(back).not.toBeNull()
  expect(doc.activeElement).toBe(box())

  press('Tab', { code: 'Tab' })
  expect(doc.activeElement).toBe(back)

  press('Tab', { code: 'Tab', shiftKey: true })
  expect(doc.activeElement).toBe(box())

  box()?.focus()
  press('Tab', { code: 'Tab', shiftKey: true })
  expect(doc.activeElement).toBe(back)
})

it('backs out of a nested page on Escape and closes the root palette on the next Escape', async () => {
  pressShortcut()
  fireEvent.click(await screen.findByText(en.commandCenter.changeTheme))

  const dialog = doc.querySelector<HTMLElement>('[role="dialog"]')
  expect(dialog?.querySelector('button')).not.toBeNull()

  press('Escape', { code: 'Escape' })

  expect($commandPaletteOpen.get()).toBe(true)
  await vi.waitFor(() => expect(dialog?.querySelector('button')).toBeNull())

  press('Escape', { code: 'Escape' })

  expect($commandPaletteOpen.get()).toBe(false)
})

it('keeps the fixed palette outside a layout-contained portal host', () => {
  pressShortcut()

  const host = doc.querySelector<HTMLElement>('[data-slot="command-palette-portal"]')
  const dialog = doc.querySelector<HTMLElement>('[role="dialog"]')
  expect(host).not.toBeNull()
  expect(dialog?.parentElement).toBe(host)
  expect(host?.style.contain).not.toContain('layout')
})

it('keeps what is typed when the chat behind it asks for focus, and gives focus back on Escape', async () => {
  pressShortcut()
  await vi.waitFor(() => expect(doc.activeElement).toBe(box()))
  press('g')
  focusComposerInput(composer)
  await frame()
  press('o')

  expect(box()?.value).toBe('go')

  press('Escape', { code: 'Escape' })
  await vi.waitFor(() => expect(doc.activeElement).toBe(composer), { timeout: 3000 })
  expect(composer.textContent).toBe('')
})

it('loses no letter in any order of keys, focus requests and frames', async () => {
  let state = 7
  // A fixed generator: the same orders on every run.
  const pick = (max: number) => (state = (state * 48271) % 2147483647) % max

  for (let round = 0; round < 25; round += 1) {
    const order: string[] = []
    let typed = ''
    composer.textContent = ''
    focusComposerInput(composer)
    pressShortcut()

    for (let step = 0; step < 8; step += 1) {
      const next = pick(5)

      if (next < 3) {
        const letter = 'abcdefghij'[pick(10)]!
        order.push(letter)
        typed += letter
        press(letter)
      } else if (next === 3) {
        order.push('<focus request>')
        focusComposerInput(composer)
      } else {
        order.push('<frame>')
        await frame()
      }
    }

    expect({ draft: composer.textContent, order, query: box()?.value }).toEqual({ draft: '', order, query: typed })

    closeCommandPalette()
    expect($commandPaletteOpen.get()).toBe(false)
    await vi.waitFor(() => expect(doc.querySelector('[role="dialog"][data-state="open"]')).toBeNull())
    // As the closing palette does: focus is the chat's again.
    composer.focus()
  }
})

it.each<[PluginAppActionId, string]>([
  ['view.findInPage', 'Find in page'],
  ['session.focusSearch', 'Search chats']
])("a plugin's palette row for %s ends with focus in that search", async (action, label) => {
  const chats = doc.createElement('input')
  const focusChats = () => chats.focus()
  chats.setAttribute('aria-label', 'Search chats')
  doc.body.append(chats)
  window.addEventListener(SESSION_SEARCH_FOCUS_EVENT, focusChats)

  const dispose = registry.register({
    area: PALETTE_AREA,
    data: { id: 'test.search', label: 'Zebra', run: () => void runPluginAppAction('test', action) },
    id: 'test.search'
  })

  try {
    pressShortcut()
    ;[...'zebra'].forEach(letter => press(letter))
    await vi.waitFor(() => expect(doc.querySelector('[cmdk-item]')?.textContent).toContain('Zebra'))
    press('Enter', { code: 'Enter' })
    press('g')
    await vi.waitFor(() => expect(box()).toBeNull(), { timeout: 3000 })
    await frame()

    expect(doc.activeElement?.getAttribute('aria-label')).toBe(label)
    expect((doc.activeElement as HTMLInputElement).value).toBe('g')
    expect(composer.textContent).toBe('')
  } finally {
    dispose()
    closeFindBar()
    window.removeEventListener(SESSION_SEARCH_FOCUS_EVENT, focusChats)
    chats.remove()
  }
})

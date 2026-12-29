import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render } from '@testing-library/react'
import { startTransition, useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { stubMenuDomApis } from '@/test/jsdom'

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

stubMenuDomApis()
afterEach(() => {
  cleanup()
  closeCommandPalette()
})

let fillChat: () => void
let onFilling: (() => void) | undefined

/** Stands in for a chat still adding its history: a long transition, in many small steps. */
function BusyChat() {
  const [rows, setRows] = useState(0)
  fillChat = () => startTransition(() => setRows(100))

  return (
    <>
      {Array.from({ length: rows }, (_, index) => (
        <SlowRow key={index} />
      ))}
      {rows > 0 && <output data-testid="chat-filled" />}
    </>
  )
}

function SlowRow() {
  onFilling?.()
  onFilling = undefined

  const end = performance.now() + 6

  while (performance.now() < end) {
    // Hold the thread, as a rendered message does.
  }

  return null
}

it('lists its rows before background work in the chat finishes', async () => {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <BusyChat />
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )

  // Real scheduling: `act` would flush every lane together and hide the order.
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', false)

  const chatFilledFirst = new Promise<boolean>(resolve => {
    const observer = new MutationObserver(() => {
      if (window.document.querySelector('[cmdk-item]')) {
        observer.disconnect()
        resolve(window.document.querySelector('[data-testid="chat-filled"]') !== null)
      }
    })

    observer.observe(window.document.body, { childList: true, subtree: true })
  })

  // Open with that work already under way, between two of its steps.
  onFilling = () => setTimeout(() => $commandPaletteOpen.set(true))
  fillChat()

  await expect(chatFilledFirst).resolves.toBe(false)
  vi.unstubAllGlobals()
})

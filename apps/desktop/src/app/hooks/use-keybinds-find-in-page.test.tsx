import { renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { isMacPlatform } from '@/lib/platform'
import { $commandPaletteOpen, $commandPalettePage } from '@/store/command-palette'
import { $findInPage } from '@/store/find-in-page'
import { resetBinding, setBinding } from '@/store/keybinds'

import { useKeybinds } from './use-keybinds'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

const deps = {
  archiveSelectedSession: vi.fn(),
  openNewSessionTab: vi.fn(),
  requestGateway: vi.fn(),
  startFreshSession: vi.fn(),
  toggleCommandCenter: vi.fn(),
  toggleSelectedPin: vi.fn()
}

function pressFind(target: EventTarget, init: KeyboardEventInit = {}): KeyboardEvent {
  const event = new KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    code: 'KeyF',
    ctrlKey: !isMacPlatform(),
    key: 'f',
    metaKey: isMacPlatform(),
    ...init
  })

  ;(target as HTMLElement).dispatchEvent(event)

  return event
}

function mount(route: string) {
  return renderHook(() => useKeybinds(deps), {
    wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter initialEntries={[route]}>{children}</MemoryRouter>
  })
}

function inputFor(wrapper: HTMLDivElement, value: string): HTMLInputElement {
  wrapper.dataset.slot = 'settings-page-search'
  const input = window.document.createElement('input')
  input.value = value
  wrapper.append(input)
  window.document.body.append(wrapper)

  return input
}

beforeEach(() => {
  setBinding('view.findInPage', ['mod+f'])
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $findInPage.set({ active: false, matchCount: 0, matchOrdinal: 0, query: '', focusRequest: 0 })
})

afterEach(() => {
  resetBinding('view.findInPage')
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $findInPage.set({ active: false, matchCount: 0, matchOrdinal: 0, query: '', focusRequest: 0 })
  window.document.body.replaceChildren()
})

describe('⌘F / Ctrl+F on Settings', () => {
  it('focuses and selects the page search field when the page has one', () => {
    const { unmount } = mount('/settings?tab=appearance')
    const input = inputFor(window.document.createElement('div'), 'settings')

    const event = pressFind(input)
    unmount()

    expect(event.defaultPrevented).toBe(true)
    expect(window.document.activeElement).toBe(input)
    expect(input.selectionStart).toBe(0)
    expect(input.selectionEnd).toBe('settings'.length)
    expect($commandPaletteOpen.get()).toBe(false)
  })

  it('opens the settings palette on a Settings page without page search', () => {
    const { unmount } = mount('/settings?tab=billing')
    const event = pressFind(window.document.body)
    unmount()

    expect(event.defaultPrevented).toBe(true)
    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($findInPage.get().active).toBe(false)
  })

  it('keeps the find bar for chats', () => {
    const { unmount } = mount('/')
    const event = pressFind(window.document.body)
    unmount()

    expect(event.defaultPrevented).toBe(true)
    expect($findInPage.get().active).toBe(true)
    expect($commandPaletteOpen.get()).toBe(false)
  })
})

describe('main-process Ctrl+F IPC', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    window.hermesDesktop = originalDesktop
  })

  function mountWithIpc(route: string) {
    let request: (() => void) | undefined

    window.hermesDesktop = {
      onOpenFindBarRequested: (callback: () => void) => {
        request = callback

        return () => {
          request = undefined
        }
      }
    } as unknown as typeof window.hermesDesktop

    const view = mount(route)

    return { ...view, fireIpc: () => request?.() }
  }

  it('focuses the Settings page search exactly like the chord', () => {
    const { fireIpc, unmount } = mountWithIpc('/settings?tab=appearance')
    const input = inputFor(window.document.createElement('div'), 'settings')

    fireIpc()
    unmount()

    expect(window.document.activeElement).toBe(input)
    expect(input.selectionStart).toBe(0)
    expect(input.selectionEnd).toBe('settings'.length)
    expect($commandPaletteOpen.get()).toBe(false)
    expect($findInPage.get().active).toBe(false)
  })

  it('hands the key to a focused file editor instead of opening the bar too', () => {
    const { fireIpc, unmount } = mountWithIpc('/')
    const editor = window.document.createElement('div')
    editor.setAttribute('data-code-editor', '')
    const text = window.document.createElement('textarea')
    editor.append(text)
    window.document.body.append(editor)
    const onKeyDown = vi.fn()
    text.addEventListener('keydown', onKeyDown)

    text.focus()
    fireIpc()
    unmount()

    expect(onKeyDown).toHaveBeenCalledOnce()
    expect($findInPage.get().active).toBe(false)
  })

  it('opens the settings palette on a Settings page without page search', () => {
    const { fireIpc, unmount } = mountWithIpc('/settings?tab=billing')

    fireIpc()
    unmount()

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($findInPage.get().active).toBe(false)
  })

  it('keeps the find bar for chats', () => {
    const { fireIpc, unmount } = mountWithIpc('/')

    fireIpc()
    unmount()

    expect($findInPage.get().active).toBe(true)
    expect($commandPaletteOpen.get()).toBe(false)
  })
})

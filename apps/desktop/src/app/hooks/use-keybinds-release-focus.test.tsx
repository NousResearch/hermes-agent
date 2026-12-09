import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as ComposerFocus from '../chat/composer/focus'

const { requestComposerFocus } = vi.hoisted(() => ({ requestComposerFocus: vi.fn() }))

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

vi.mock('../chat/composer/focus', async importOriginal => ({
  ...(await importOriginal<typeof ComposerFocus>()),
  requestComposerFocus
}))

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  requestComposerFocus.mockClear()
})

afterEach(() => {
  cleanup()
  window.document.body.innerHTML = ''
  vi.restoreAllMocks()
})

async function releaseFrom(html: string) {
  const { useKeybinds } = await import('./use-keybinds')
  const { releaseTypingFocus } = await import('@/components/ui/keyboard-first')

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  window.document.body.insertAdjacentHTML('beforeend', html)
  window.document.querySelector<HTMLElement>('[data-testid="closed-menu-trigger"]')?.focus()

  // The release defers a frame; a frame queued after it runs once it has.
  await act(async () => {
    releaseTypingFocus()
    await new Promise(resolve => requestAnimationFrame(() => resolve(undefined)))
  })
}

it('hands typing back to the composer when a toolbar menu closes', async () => {
  await releaseFrom('<button data-testid="closed-menu-trigger" type="button">Model</button>')

  expect(requestComposerFocus).toHaveBeenCalledWith('active')
})

it('leaves focus in an open dialog whose menu closed (the compact controls sheet)', async () => {
  await releaseFrom(
    '<div role="dialog" data-state="open"><button data-testid="closed-menu-trigger" type="button">Model</button></div>'
  )

  expect(requestComposerFocus).not.toHaveBeenCalled()
})

it('still hands typing back while a dialog is animating closed', async () => {
  await releaseFrom(
    '<div role="dialog" data-state="closed"><button data-testid="closed-menu-trigger" type="button">Run</button></div>'
  )

  expect(requestComposerFocus).toHaveBeenCalledWith('active')
})

it('preserves the actual printable key when a non-slash glyph hits physical Slash outside the composer', async () => {
  const { useKeybinds } = await import('./use-keybinds')

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  // Playwright keyboard.type('?') and non-US layouts (e.g. AZERTY '!') can hit
  // physical Slash without shiftKey; comboFromEvent falls back to '/', which must
  // forward the real typed glyph rather than rewriting it into '/'.
  for (const [key, code, expected] of [
    ['?', 'Slash', '?'],
    ['!', 'Slash', '!'],
    ['/', 'Slash', '/'],
    ['Enter', 'Enter', undefined]
  ] as const) {
    requestComposerFocus.mockClear()
    await act(async () => {
      window.document.body.dispatchEvent(
        new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code, key, shiftKey: false })
      )
    })
    expect(requestComposerFocus).toHaveBeenCalledWith('active', { typeChar: expected })
  }
})

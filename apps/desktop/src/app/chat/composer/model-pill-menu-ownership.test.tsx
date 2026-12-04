import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { DropdownMenuItem, DropdownMenuSearch } from '@/components/ui/dropdown-menu'
import { useShortViewport } from '@/lib/short-viewport'
import { $touchPointer } from '@/lib/touch-interaction'

import { requestModelMenuToggle } from './focus'
import { $composerModelMenuOpen, ModelPill, useComposerModelMenuOpen } from './model-pill'
import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE, useComposerScope } from './scope'
import { shortHeightCollapse } from './short-height'
import type { ChatBarState } from './types'

let short = false
const listeners = new Set<() => void>()

const MAIN: ComposerScope = { ...MAIN_COMPOSER_SCOPE, target: 'main' }
const TILE: ComposerScope = { ...MAIN_COMPOSER_SCOPE, target: 'tile:neighbour' }

const MODEL: ChatBarState['model'] = {
  canSwitch: true,
  model: 'gpt-6.1-sol-900k',
  modelMenuContent: (
    <>
      <DropdownMenuSearch placeholder="Find a model" />
      <DropdownMenuItem onSelect={event => event.preventDefault()}>Model settings</DropdownMenuItem>
    </>
  ),
  provider: 'openai-codex'
}

/** One composer's control row, collapsed exactly as the ChatBar collapses it. */
function ShortHeightComposer() {
  const scope = useComposerScope()
  const minimal = shortHeightCollapse(useShortViewport(), useComposerModelMenuOpen(scope.target))

  return minimal ? null : <ModelPill compact disabled={false} model={MODEL} />
}

function setShort(next: boolean) {
  short = next
  act(() => listeners.forEach(listener => listener()))
}

afterEach(() => {
  cleanup()
  $touchPointer.set(false)
  $composerModelMenuOpen.set(new Set())
  listeners.clear()
  short = false
  vi.unstubAllGlobals()
})

function stubLayoutHeight() {
  vi.stubGlobal('matchMedia', (query: string) => ({
    get matches() {
      return query === '(max-height: 30rem)' && short
    },
    media: query,
    addEventListener: (_type: string, listener: () => void) => {
      if (query === '(max-height: 30rem)') {
        listeners.add(listener)
      }
    },
    removeEventListener: (_type: string, listener: () => void) => listeners.delete(listener)
  }))
}

it('keeps a menu opened by the hotkey mounted when the viewport turns short', async () => {
  stubLayoutHeight()
  const surface = window.document.createElement('div')

  surface.dataset.composerTarget = 'main'
  window.document.body.append(surface)

  try {
    render(
      <ComposerScopeProvider value={MAIN}>
        <ShortHeightComposer />
      </ComposerScopeProvider>
    )
    const pill = screen.getByRole('button', { name: /^Model ·/ })

    expect($composerModelMenuOpen.get().has('main')).toBe(false)
    await act(async () => {
      requestModelMenuToggle()
      await new Promise(resolve => setTimeout(resolve, 0))
    })
    expect(await screen.findByText('Model settings')).toBeTruthy()
    // The hotkey claims the menu for its composer, so the collapse rule below can see it at all.
    expect($composerModelMenuOpen.get().has('main')).toBe(true)

    setShort(true)

    expect(pill.isConnected).toBe(true)
    expect(screen.getByText('Model settings')).toBeTruthy()
  } finally {
    surface.remove()
  }
})

it('collapses only the composer whose own menu is closed', async () => {
  stubLayoutHeight()
  render(
    <>
      <ComposerScopeProvider value={MAIN}>
        <ShortHeightComposer />
      </ComposerScopeProvider>
      <ComposerScopeProvider value={TILE}>
        <ShortHeightComposer />
      </ComposerScopeProvider>
    </>
  )

  const [open, neighbour] = screen.getAllByRole('button', { name: /^Model ·/ })
  fireEvent.pointerDown(open, { button: 0, pointerType: 'mouse' })
  expect(await screen.findByText('Model settings')).toBeTruthy()

  setShort(true)

  expect(open.isConnected).toBe(true)
  expect(screen.getByText('Model settings')).toBeTruthy()
  expect(neighbour.isConnected).toBe(false)
})

it('unmounting one pill leaves another composer’s menu open', async () => {
  stubLayoutHeight()

  const { rerender } = render(
    <>
      <ComposerScopeProvider key="main" value={MAIN}>
        <ShortHeightComposer />
      </ComposerScopeProvider>
      <ComposerScopeProvider key="tile" value={TILE}>
        <ShortHeightComposer />
      </ComposerScopeProvider>
    </>
  )

  const [, neighbour] = screen.getAllByRole('button', { name: /^Model ·/ })
  fireEvent.pointerDown(neighbour, { button: 0, pointerType: 'mouse' })
  expect(await screen.findByText('Model settings')).toBeTruthy()

  rerender(
    <ComposerScopeProvider key="tile" value={TILE}>
      <ShortHeightComposer />
    </ComposerScopeProvider>
  )

  expect(screen.getByText('Model settings')).toBeTruthy()
  expect($composerModelMenuOpen.get().has('tile:neighbour')).toBe(true)
})

it('folds a closed touch model picker away on a short viewport', () => {
  $touchPointer.set(true)
  stubLayoutHeight()
  render(
    <ComposerScopeProvider value={MAIN}>
      <ShortHeightComposer />
    </ComposerScopeProvider>
  )

  const picker = screen.getByRole('button', { name: /^Model ·/ })
  expect(picker.textContent).toContain('GPT-6.1-sol-900k')

  setShort(true)
  expect(picker.isConnected).toBe(false)
  expect(screen.queryByRole('button', { name: /^Model ·/ })).toBeNull()

  setShort(false)
  expect(screen.getByRole('button', { name: /^Model ·/ }).textContent).toContain('GPT-6.1-sol-900k')
})

it('keeps an already-open touch model menu mounted across short-viewport collapse and folds it once closed', async () => {
  $touchPointer.set(true)
  stubLayoutHeight()
  render(
    <ComposerScopeProvider value={MAIN}>
      <ShortHeightComposer />
    </ComposerScopeProvider>
  )

  const picker = screen.getByRole('button', { name: /^Model ·/ })
  expect(picker.textContent).toContain('GPT-6.1-sol-900k')

  fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'touch' })
  const search = await screen.findByPlaceholderText('Find a model')
  expect(window.document.activeElement).not.toBe(search)

  act(() => search.focus())
  setShort(true)

  expect(picker.isConnected).toBe(true)
  expect(picker.getAttribute('aria-expanded')).toBe('true')
  expect(window.document.activeElement).toBe(search)
  expect(picker.textContent).toBe('')
  expect(screen.getByText('Model settings')).toBeTruthy()

  fireEvent.keyDown(search, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
  expect(picker.isConnected).toBe(false)
  expect(screen.queryByRole('button', { name: /^Model ·/ })).toBeNull()

  setShort(false)
  expect(screen.getByRole('button', { name: /^Model ·/ }).textContent).toContain('GPT-6.1-sol-900k')
})

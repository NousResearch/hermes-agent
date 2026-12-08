// @vitest-environment jsdom
// ⌘K page rows: Enter opens the page full-width, Shift/Alt+Enter docks it beside the chat.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CONNECTIONS_ROUTE, NEW_CHAT_ROUTE, PROFILES_ROUTE, SETTINGS_ROUTE } from '@/app/routes'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { $routeTiles, closeRouteTile } from '@/store/route-tiles'

import { openPalettePage } from './index'

const navigate = vi.fn()

beforeEach(() => {
  window.localStorage.clear()
  $layoutTree.set(null)
  $routeTiles.set([])
  navigate.mockClear()
})

afterEach(() => {
  for (const tile of $routeTiles.get()) {
    closeRouteTile(tile.path)
  }

  $layoutTree.set(null)
})

describe('⌘K page rows', () => {
  it('plain Enter navigates full-width', () => {
    openPalettePage(navigate, SETTINGS_ROUTE, undefined, NEW_CHAT_ROUTE)

    expect(navigate).toHaveBeenCalledWith(SETTINGS_ROUTE, undefined)
    expect($routeTiles.get()).toEqual([])
  })

  it('Shift+Enter and Alt+Enter from chat dock the pages in a right split without navigating', () => {
    openPalettePage(navigate, PROFILES_ROUTE, { shiftKey: true }, NEW_CHAT_ROUTE)
    openPalettePage(navigate, CONNECTIONS_ROUTE, { altKey: true }, NEW_CHAT_ROUTE)

    expect(navigate).not.toHaveBeenCalled()
    expect($routeTiles.get()).toEqual([
      { dir: 'right', path: PROFILES_ROUTE },
      { dir: 'right', path: CONNECTIONS_ROUTE }
    ])
  })

  it('Shift+Enter from an overlay returns to chat so the split is visible', () => {
    openPalettePage(navigate, PROFILES_ROUTE, { shiftKey: true }, SETTINGS_ROUTE)

    expect(navigate).toHaveBeenCalledWith(NEW_CHAT_ROUTE)
    expect($routeTiles.get()).toEqual([{ dir: 'right', path: PROFILES_ROUTE }])
  })
})

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { readWindowKey, writeWindowKey } from './window-storage'

const KEY = 'hermes.desktop.sessionTiles.v2'

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
})

afterEach(() => window.history.replaceState(null, '', '/'))

describe('a window keeps its own tabs (#178649)', () => {
  it('a refresh brings back this window’s set, not the one another window saved after it', () => {
    writeWindowKey(KEY, 'mine')
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBe('mine')

    // Closing every tab is a set too.
    writeWindowKey(KEY, null)
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBeNull()

    // The next launch has no copy of its own: it opens with the saved set.
    window.sessionStorage.clear()
    expect(readWindowKey(KEY)).toBe('another window')
  })

  it.each(['?peer=1', '?win=hud', '?win=secondary'])('an extra window (%s) never replaces the saved set', search => {
    window.localStorage.setItem(KEY, 'main window')
    window.history.replaceState(null, '', `/${search}`)
    writeWindowKey(KEY, 'extra')

    expect(window.localStorage.getItem(KEY)).toBe('main window')
    expect(readWindowKey(KEY)).toBe('extra')
  })
  // Each surface as a window loads it, from a fresh module graph (a launch or a refresh).
  const surfaces = {
    'chat tabs': {
      key: KEY,
      open: async () => (await import('@/store/session-states')).$sessionTiles.get().map(tile => tile.storedSessionId),
      saved: (id: string): unknown => ({ __window__: [{ storedSessionId: id }] })
    },
    'page tabs': {
      key: 'hermes.desktop.routeTiles.v1',
      open: async () => (await import('@/store/route-tiles')).$routeTiles.get().map(tile => tile.path),
      saved: (id: string): unknown => [{ path: id }]
    },
    layout: {
      key: 'hermes.desktop.layoutTree.v2.portal',
      open: async () => {
        const { createLayoutPersistence, LAYOUT_KEYS } = await import('./layout-persistence')

        return createLayoutPersistence({ mode: 'advanced', shell: 'portal' }, true)
          .atom<string[]>(LAYOUT_KEYS.tree, () => [])
          .get()
      },
      saved: (id: string): unknown => [id]
    }
  }

  it.each(
    Object.entries(surfaces).flatMap(([name, surface]) => [
      { ...surface, before: ['mine'], name: `${name}, some open` },
      { ...surface, before: [], name: `${name}, none open` }
    ])
  )('a window that changed nothing keeps what it opened with ($name)', async ({ before, key, open, saved }) => {
    const load = () => {
      vi.resetModules()

      return open()
    }

    const launchSet = before.length ? JSON.stringify(saved('mine')) : null

    if (launchSet) {
      window.localStorage.setItem(key, launchSet)
    }

    expect(await load()).toEqual(before)

    window.localStorage.setItem(key, JSON.stringify(saved('theirs')))
    const shared = window.localStorage.getItem(key)
    expect(await load()).toEqual(before)
    // Looking is not saving: the next launch still opens with the set saved last.
    expect(window.localStorage.getItem(key)).toBe(shared)

    // A new window has no copy of its own: it opens with that set.
    window.sessionStorage.clear()
    expect(await load()).toEqual(['theirs'])
  }, 60_000)
})

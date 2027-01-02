// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { allPaneIds, group, type LayoutNode, split } from './model'
import { applyLayoutPreset, deleteUserPreset, saveLayoutPresetTree } from './presets'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree } from './store'

// #94260: a named layout preset is GEOMETRY. Saving cloned the live tree, so a
// preset carried `session-tile:<storedSessionId>` (from ANY profile — the
// layout tree and its presets are global) and `preview-tile:*` /
// `route-tile:*`. Applying it remounted those conversations (`session.resume` →
// agent init), the tile WS dropped, the gateway `ws_orphan_reap`ed the runtime
// and the UI kept RPCing the dead id. These are the save / apply / load-heal
// paths for that defect.

const USER_KEY = 'hermes.desktop.layoutPresets.v2'

const LIVE_TILE = 'session-tile:20260823_233759_0fc103'
const FOREIGN_TILE = 'session-tile:20260823_193634_728a24'
const OTHER_FOREIGN_TILE = 'session-tile:20260823_193532_a7dbd9'

/** The shape `user-jrl` had in the field report: live tiles cloned into a
 *  saved deck, two of them from named profiles. */
function dirtyDeck() {
  return split(
    'row',
    [
      group(['sessions', 'preview'], { active: 'sessions', id: 'grp-sessions' }),
      group(['workspace', FOREIGN_TILE, OTHER_FOREIGN_TILE], { active: FOREIGN_TILE, id: 'grp-main' }),
      group(['preview-tile:undefined', 'route-tile:skills'], { active: 'preview-tile:undefined', id: 'grp-ghost' })
    ],
    [1, 3.4, 1],
    'spl-root'
  )
}

const storedPresets = () =>
  JSON.parse(window.localStorage.getItem(USER_KEY) ?? 'null') as Record<
    string,
    { name: string; resting?: string[]; tree: LayoutNode }
  >

it.each([
  ['Work (6)', 'Work 6'],
  ['배치 1', '화면 1']
])('keeps %s when saving %s under the same slug', (first, second) => {
  const original = group(['workspace'])
  const a = saveLayoutPresetTree(first, original)!
  const b = saveLayoutPresetTree(second, group(['sessions']))!

  try {
    expect(b).not.toBe(a)
    expect(storedPresets()[a].name).toBe(first)
    expect(allPaneIds(storedPresets()[a].tree)).toEqual(['workspace'])
    expect(allPaneIds(storedPresets()[b].tree)).toEqual(['sessions'])
    deleteUserPreset(a)
    expect(saveLayoutPresetTree(second, original)).toBe(b)
  } finally {
    deleteUserPreset(a)
    deleteUserPreset(b)
  }
})

describe('two windows open since before the other one saved', () => {
  const chat = group(['workspace'])
  const names = () => Object.values(storedPresets()).map(preset => preset.name)

  const openWindow = async () => {
    vi.resetModules()

    return import('./presets')
  }

  it('keeps every layout the other window saved, also under a generated id', async () => {
    const [a, b] = [await openWindow(), await openWindow()]
    a.saveLayoutPresetTree('Work (6)', chat)
    const work6 = a.saveLayoutPresetTree('Work 6', chat)!
    const before = storedPresets()

    // The id "Work 6 2" would get is the one "Work 6" already has.
    b.saveLayoutPresetTree('Work 6 2', group(['sessions']))
    expect(names()).toEqual(['Work (6)', 'Work 6', 'Work 6 2'])
    expect(storedPresets()).toMatchObject(before)

    // Its exact name is an update, not a second one.
    expect(b.saveLayoutPresetTree('Work 6', group(['sessions']))).toBe(work6)
    expect(names()).toEqual(['Work (6)', 'Work 6', 'Work 6 2'])
  })

  it('does not bring back or take away what the other window deleted or saved', async () => {
    const seed = await openWindow()
    const id = seed.saveLayoutPresetTree('Work (6)', chat)!
    const [a, b] = [await openWindow(), await openWindow()]
    a.deleteUserPreset(id)
    b.saveLayoutPresetTree('Later', chat)
    expect(names()).toEqual(['Later'])

    // The card still on screen names a layout that is gone; its id is another one's now.
    a.saveLayoutPresetTree('Mine', chat)
    b.refreshUserPresets()
    a.deleteUserPreset('user-mine')
    a.saveLayoutPresetTree('mine!', chat)
    b.deleteUserPreset('user-mine')
    expect(names()).toEqual(['Later', 'mine!'])
  })

  it('follows the other window, and leaves an entry it cannot read alone', async () => {
    const [a, b] = [await openWindow(), await openWindow()]
    const id = a.saveLayoutPresetTree('Shared', chat)!
    b.refreshUserPresets()
    expect(b.isUserPreset(id)).toBe(true)

    const newer = { name: 'From a newer version', tree: { type: 'spiral' } }
    window.localStorage.setItem(USER_KEY, JSON.stringify({ ...storedPresets(), 'user-new': newer }))
    a.deleteUserPreset(id)
    b.saveLayoutPresetTree('New', chat)
    expect(b.isUserPreset(id)).toBe(false)
    expect(storedPresets()['user-new']).toEqual(newer)
    expect(names()).toEqual(['From a newer version', 'New'])
  })

  const refusing = (change: () => void) => {
    const full = vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new Error('quota')
    })

    change()
    full.mockRestore()
  }

  it('drops a refused save once the other window deleted or saved that layout', async () => {
    const [a, b] = [await openWindow(), await openWindow()]
    const gone = a.saveLayoutPresetTree('Gone', chat)!
    refusing(() => b.saveLayoutPresetTree('Gone', group(['sessions'])))
    a.deleteUserPreset(gone)
    b.saveLayoutPresetTree('Work (6)', chat)
    expect(names()).toEqual(['Work (6)'])

    // The other window saves the same name, under another id.
    refusing(() => b.saveLayoutPresetTree('Work_6', group(['sessions'])))
    a.saveLayoutPresetTree('Work-6', chat)
    a.saveLayoutPresetTree('Work_6', chat)
    b.saveLayoutPresetTree('Later', chat)
    expect(names()).toEqual(['Work (6)', 'Work-6', 'Work_6', 'Later'])
    expect(Object.values(storedPresets())[2].tree).toMatchObject({ panes: ['workspace'] })
  })

  it('a delete storage refuses did not happen, and is not repeated later', async () => {
    const [a, b] = [await openWindow(), await openWindow()]
    const id = a.saveLayoutPresetTree('Kept', chat)!
    b.refreshUserPresets()
    refusing(() => b.deleteUserPreset(id))
    a.deleteUserPreset(id)
    a.saveLayoutPresetTree('Kept', chat)
    b.saveLayoutPresetTree('Later', chat)
    expect(names()).toEqual(['Kept', 'Later'])
  })

  it('holds a layout storage refuses until a later save, beside what came in meanwhile', async () => {
    const [a, b] = [await openWindow(), await openWindow()]

    const full = vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new Error('quota')
    })

    b.saveLayoutPresetTree('Work 6', chat)
    full.mockRestore()
    a.saveLayoutPresetTree('Work (6)', chat)
    b.refreshUserPresets()
    expect(b.isUserPreset('user-work-6-2')).toBe(true)
    b.saveLayoutPresetTree('Later', chat)
    expect(names()).toEqual(['Work (6)', 'Work 6', 'Later'])

    // Unreadable: this window keeps its list.
    window.localStorage.setItem(USER_KEY, '{')
    b.refreshUserPresets()
    expect(b.isUserPreset('user-later')).toBe(true)
  })
})

beforeEach(() => {
  window.localStorage.clear()
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
})

afterEach(() => {
  deleteUserPreset('user-jrl')
  deleteUserPreset('user-rest')
  vi.resetModules()
})

describe('user layout presets stay geometry-only (#94260)', () => {
  it('saves geometry, not the session tabs open at save time', () => {
    const id = saveLayoutPresetTree('JRL', dirtyDeck())

    expect(id).toBe('user-jrl')

    expect(allPaneIds(storedPresets()['user-jrl'].tree)).toEqual(['sessions', 'preview', 'workspace'])
  })

  it('drops resting records for the live tiles it strips', () => {
    saveLayoutPresetTree('Rest', dirtyDeck(), [FOREIGN_TILE, 'sessions'])

    expect(storedPresets()['user-rest'].resting).toEqual(['sessions'])
  })

  it('applies a dirty snapshot without resurrecting its baked-in tiles', () => {
    $layoutTree.set(group(['workspace', LIVE_TILE], { active: 'workspace', id: 'grp-live' }))

    applyLayoutPreset('user-jrl', dirtyDeck())

    const ids = allPaneIds($layoutTree.get()!)

    // Nothing from the snapshot's tiles comes back…
    expect(ids).not.toContain(FOREIGN_TILE)
    expect(ids).not.toContain(OTHER_FOREIGN_TILE)
    expect(ids).not.toContain('preview-tile:undefined')
    expect(ids).not.toContain('route-tile:skills')
    // …the preset's geometry does…
    expect(ids).toContain('sessions')
    // …and the tile that was ALREADY open is adopted, so no tab is lost.
    expect(ids).toContain(LIVE_TILE)
  })

  it('leaves the live layout alone when a preset is only a tile snapshot', () => {
    const live = group(['workspace'], { active: 'workspace', id: 'grp-live' })

    $layoutTree.set(live)
    applyLayoutPreset('user-tiles-only', group([FOREIGN_TILE, 'preview-tile:undefined'], { id: 'only-tiles' }))

    expect($layoutTree.get()).toBe(live)
  })

  it('heals a preset stored by an older build and rewrites the healed copy', async () => {
    window.localStorage.setItem(USER_KEY, JSON.stringify({ 'user-jrl': { name: 'JRL', tree: dirtyDeck() } }))

    vi.resetModules()

    await import('./presets')

    const healed = storedPresets()['user-jrl'] as { name: string; tree: LayoutNode }

    expect(healed.name).toBe('JRL')
    expect(allPaneIds(healed.tree)).toEqual(['sessions', 'preview', 'workspace'])
  })

  it('drops a stored preset that was nothing but tiles', async () => {
    window.localStorage.setItem(
      USER_KEY,
      JSON.stringify({
        'user-ghosts': { name: 'Ghosts', tree: group([FOREIGN_TILE, 'preview-tile:undefined'], { id: 'only-tiles' }) }
      })
    )

    vi.resetModules()

    await import('./presets')

    expect(window.localStorage.getItem(USER_KEY)).toBe('{}')
  })
})

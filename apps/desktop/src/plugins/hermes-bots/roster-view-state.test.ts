/**
 * Roster view state — the two facts this module exists to guarantee:
 *
 *   * "Bots only" (how group chats are switched off) and a collapsed section
 *     survive a relaunch, so the user stops re-picking them;
 *   * a damaged or unreadable store degrades to the default view instead of
 *     throwing in a render path, and a failed write never takes the roster
 *     down with it.
 */

import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { store } = vi.hoisted(() => ({
  store: { failGet: false, failSet: false, map: new Map<string, unknown>() }
}))

vi.mock('./shared', () => ({
  getPluginCtx: () => ({
    storage: {
      get: (key: string, fallback: unknown) => {
        if (store.failGet) {
          throw new Error('storage unavailable')
        }

        return store.map.has(key) ? store.map.get(key) : fallback
      },
      set: (key: string, value: unknown) => {
        if (store.failSet) {
          throw new Error('quota exceeded')
        }

        store.map.set(key, structuredClone(value))
      }
    }
  })
}))

import {
  DEFAULT_ROSTER_VIEW,
  loadRosterViewState,
  normalizeRosterViewState,
  ROSTER_VIEW_KEY,
  saveRosterViewState,
  useRosterViewState
} from './roster-view-state'

beforeEach(() => {
  store.failGet = false
  store.failSet = false
  store.map.clear()
})

describe('normalizeRosterViewState', () => {
  it('falls back to the default view for anything that is not a record', () => {
    for (const junk of [null, undefined, 'bots', 42, [], true]) {
      expect(normalizeRosterViewState(junk)).toEqual(DEFAULT_ROSTER_VIEW)
    }
  })

  it('never selects a filter it does not know', () => {
    // A downgrade, a hand-edited key, a future kind: hiding rows the user did
    // not choose to hide is the one outcome to avoid, so `all` it is.
    expect(normalizeRosterViewState({ kind: 'sections' }).kind).toBe('all')
    expect(normalizeRosterViewState({ kind: 7 }).kind).toBe('all')
    expect(normalizeRosterViewState({ kind: 'bots' }).kind).toBe('bots')
    expect(normalizeRosterViewState({ kind: 'groups' }).kind).toBe('groups')
  })

  it('keeps only non-empty, unique section keys', () => {
    const state = normalizeRosterViewState({
      collapsed: ['group-chats', '  ', 'group-chats', 7, null, ' section:sec-1 ', 'section:sec-1'],
      kind: 'bots'
    })

    expect(state.collapsed).toEqual(['group-chats', 'section:sec-1'])
  })

  it('treats a non-array collapse list as nothing collapsed', () => {
    expect(normalizeRosterViewState({ collapsed: 'group-chats', kind: 'all' }).collapsed).toEqual([])
  })

  it('caps the remembered collapses', () => {
    const many = Array.from({ length: 500 }, (_, index) => `section:${index}`)

    expect(normalizeRosterViewState({ collapsed: many, kind: 'all' }).collapsed).toHaveLength(200)
  })

  it('returns a fresh object, never the shared default', () => {
    const first = loadRosterViewState()
    const second = loadRosterViewState()

    expect(first).not.toBe(second)
    expect(first.collapsed).not.toBe(second.collapsed)
    expect(DEFAULT_ROSTER_VIEW.collapsed).toEqual([])
  })
})

describe('load and save', () => {
  it('round-trips the view through plugin storage', () => {
    saveRosterViewState({ collapsed: ['group-chats'], kind: 'bots' })

    expect(store.map.has(ROSTER_VIEW_KEY)).toBe(true)
    expect(loadRosterViewState()).toEqual({ collapsed: ['group-chats'], kind: 'bots' })
  })

  it('normalizes before writing, so junk never lands in storage', () => {
    saveRosterViewState({ collapsed: [' ', 'gateway:local'], kind: 'nope' as never })

    expect(store.map.get(ROSTER_VIEW_KEY)).toEqual({ collapsed: ['gateway:local'], kind: 'all' })
  })

  it('reads the default view when storage throws', () => {
    store.failGet = true

    expect(loadRosterViewState()).toEqual(DEFAULT_ROSTER_VIEW)
  })

  it('swallows a failed write', () => {
    store.failSet = true

    expect(() => saveRosterViewState({ collapsed: [], kind: 'bots' })).not.toThrow()
  })
})

describe('useRosterViewState', () => {
  it('starts from the stored view', () => {
    saveRosterViewState({ collapsed: ['group-chats'], kind: 'bots' })

    const { result } = renderHook(() => useRosterViewState())

    expect(result.current.kind).toBe('bots')
    expect([...result.current.collapsed]).toEqual(['group-chats'])
  })

  it('persists a filter change, which is how group chats stay switched off', () => {
    const { result } = renderHook(() => useRosterViewState())

    act(() => result.current.setKind('bots'))

    expect(result.current.kind).toBe('bots')
    expect(loadRosterViewState()).toEqual({ collapsed: [], kind: 'bots' })
  })

  it('persists a collapse toggle both ways', () => {
    const { result } = renderHook(() => useRosterViewState())

    act(() => result.current.toggleSection('group-chats'))
    expect(loadRosterViewState().collapsed).toEqual(['group-chats'])

    act(() => result.current.toggleSection('group-chats'))
    expect(loadRosterViewState().collapsed).toEqual([])
  })

  it('does not rewrite storage on mount', () => {
    // An unreadable store would otherwise have defaults overwrite a real view.
    saveRosterViewState({ collapsed: ['group-chats'], kind: 'groups' })
    const set = vi.spyOn(store.map, 'set')

    renderHook(() => useRosterViewState())

    expect(set).not.toHaveBeenCalled()
    expect(loadRosterViewState()).toEqual({ collapsed: ['group-chats'], kind: 'groups' })
  })
})

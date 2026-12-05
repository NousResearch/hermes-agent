import { describe, expect, it } from 'vitest'

import {
  EMPTY_ROW_SELECTION,
  extendRange,
  selectRow,
  sidebarRowKey,
  type SidebarRowSelection,
  toggleRow
} from './selection'

// The rendered order of one sidebar scope: Pinned above Recents, flattened.
// A collapsed "Yesterday" bucket means `b` is simply absent from this list.
const VISIBLE = ['pinned', 'a', 'c', 'd', 'e']

const selectionAt = (anchor: string, ...selected: string[]): SidebarRowSelection => ({
  anchor,
  selected: new Set(selected)
})

const keys = (selection: SidebarRowSelection) => [...selection.selected].sort()

describe('sidebar row selection', () => {
  it('extends forward from the anchor, inclusive', () => {
    const next = extendRange(selectionAt('a'), VISIBLE, 'd')

    expect(keys(next)).toEqual(['a', 'c', 'd'])
    expect(next.anchor).toBe('a')
  })

  it('extends backward from the anchor, inclusive', () => {
    const next = extendRange(selectionAt('e'), VISIBLE, 'a')

    expect(keys(next)).toEqual(['a', 'c', 'd', 'e'])
    expect(next.anchor).toBe('e')
  })

  it('spans sections in flat visible order', () => {
    const next = extendRange(selectionAt('pinned'), VISIBLE, 'c')

    expect(keys(next)).toEqual(['a', 'c', 'pinned'])
  })

  it('never selects collapsed/hidden rows: the range is over the visible list only', () => {
    // `b` exists between a and c in the session data but its date bucket is
    // collapsed, so it is not in VISIBLE and a range across it skips it.
    const next = extendRange(selectionAt('a'), VISIBLE, 'c')

    expect(keys(next)).toEqual(['a', 'c'])
    expect(next.selected.has('b')).toBe(false)
  })

  it('replaces the selection with the range (file-manager semantics)', () => {
    // A ⌘-toggled member outside the new range does not survive it.
    const next = extendRange(selectionAt('a', 'a', 'e'), VISIBLE, 'c')

    expect(keys(next)).toEqual(['a', 'c'])
  })

  it('toggles a row in', () => {
    const next = toggleRow(selectRow('a'), 'c')

    expect(keys(next)).toEqual(['a', 'c'])
    expect(next.anchor).toBe('c')
  })

  it('toggles a row out', () => {
    const next = toggleRow(selectionAt('c', 'a', 'c', 'd'), 'c')

    expect(keys(next)).toEqual(['a', 'd'])
    expect(next.anchor).toBe('c')
  })

  it('shift-click with no anchor selects just the clicked row', () => {
    const next = extendRange(EMPTY_ROW_SELECTION, VISIBLE, 'd')

    expect(keys(next)).toEqual(['d'])
    expect(next.anchor).toBe('d')
  })

  it('shift-click whose anchor scrolled/collapsed out selects just the clicked row', () => {
    const next = extendRange(selectionAt('b', 'b'), VISIBLE, 'd')

    expect(keys(next)).toEqual(['d'])
    expect(next.anchor).toBe('d')
  })

  it('a plain click resets any multi-selection to just that row', () => {
    const multi = selectionAt('a', 'a', 'c', 'd')
    const next = selectRow('e')

    expect(keys(next)).toEqual(['e'])
    expect(next.anchor).toBe('e')
    expect(multi.selected.size).toBe(3)
  })

  it('escape clears back to none', () => {
    expect(EMPTY_ROW_SELECTION.anchor).toBeNull()
    expect(EMPTY_ROW_SELECTION.selected.size).toBe(0)
  })

  it('keys rows by (profile, id) so profile twins never share a selection', () => {
    expect(sidebarRowKey({ id: 's1', profile: 'work' })).toBe('work::s1')
    expect(sidebarRowKey({ id: 's1' })).toBe('::s1')
    expect(sidebarRowKey({ id: 's1', profile: 'work' })).not.toBe(sidebarRowKey({ id: 's1' }))
  })
})

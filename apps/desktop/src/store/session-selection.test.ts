import { beforeEach, describe, expect, it } from 'vitest'

import {
  $selectedSessionIds,
  $selectionModeActive,
  clearSessionSelection,
  enterSelectionMode,
  forgetSessionRowOrder,
  registerSessionRowOrder,
  selectSessionRange
} from './session-selection'

beforeEach(() => {
  clearSessionSelection()
  forgetSessionRowOrder('recents')
  forgetSessionRowOrder('pinned')
})

describe('selectSessionRange', () => {
  it('selects the contiguous run between the anchor and the target in row order, either direction', () => {
    registerSessionRowOrder('recents', ['a', 'b', 'c', 'd', 'e'])

    enterSelectionMode('b')
    selectSessionRange('d')
    expect($selectedSessionIds.get()).toEqual(['b', 'c', 'd'])

    enterSelectionMode('d')
    selectSessionRange('a')
    expect($selectedSessionIds.get()).toEqual(['a', 'b', 'c', 'd'])
  })

  it('never spans two lists: an anchor in another list degrades to toggling the clicked row', () => {
    registerSessionRowOrder('pinned', ['p1', 'p2'])
    registerSessionRowOrder('recents', ['a', 'b', 'c'])

    enterSelectionMode('p1')
    selectSessionRange('c')

    expect($selectedSessionIds.get()).toEqual(['p1', 'c'])
    expect($selectionModeActive.get()).toBe(true)
  })
})

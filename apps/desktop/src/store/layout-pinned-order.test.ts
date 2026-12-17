import { beforeEach, describe, expect, it } from 'vitest'

import { $pinnedSessionIds, bumpPinnedSessionToTop, setPinnedSessionOrder } from './layout'

beforeEach(() => {
  $pinnedSessionIds.set([])
})

describe('setPinnedSessionOrder', () => {
  it('applies a full reorder', () => {
    $pinnedSessionIds.set(['a', 'b', 'c'])
    setPinnedSessionOrder(['c', 'b', 'a'])

    expect($pinnedSessionIds.get()).toEqual(['c', 'b', 'a'])
  })

  it('reorders a subset in place, leaving unresolved pins alone', () => {
    // The dragged list only contains pins whose session actually loaded. A pin
    // whose row hasn't arrived is absent from the drag but must keep its slot
    // — requiring the two lists to match length discarded the whole reorder.
    $pinnedSessionIds.set(['loaded1', 'unresolved', 'loaded2'])
    setPinnedSessionOrder(['loaded2', 'loaded1'])

    expect($pinnedSessionIds.get()).toEqual(['loaded2', 'unresolved', 'loaded1'])
  })

  it('ignores ids that are not pinned', () => {
    $pinnedSessionIds.set(['a', 'b'])
    setPinnedSessionOrder(['b', 'stranger', 'a'])

    expect($pinnedSessionIds.get()).toEqual(['b', 'a'])
  })

  it('is a no-op when the drag names nothing pinned', () => {
    const before = ['a', 'b']
    $pinnedSessionIds.set(before)
    setPinnedSessionOrder(['ghost'])

    expect($pinnedSessionIds.get()).toBe(before)
  })
})

describe('bumpPinnedSessionToTop', () => {
  it('moves a replied pin to the front, keeping the rest in order', () => {
    $pinnedSessionIds.set(['a', 'b', 'c', 'd'])
    bumpPinnedSessionToTop(['c'])

    expect($pinnedSessionIds.get()).toEqual(['c', 'a', 'b', 'd'])
  })

  it('matches a pin stored under any identity of the chat', () => {
    $pinnedSessionIds.set(['a', 'root', 'c'])
    bumpPinnedSessionToTop(['tip', 'tip', 'root'])

    expect($pinnedSessionIds.get()).toEqual(['root', 'a', 'c'])
  })

  it('leaves the list alone for an unpinned chat or a pin already first', () => {
    const before = ['a', 'b']
    $pinnedSessionIds.set(before)
    bumpPinnedSessionToTop(['ghost', undefined, null])
    bumpPinnedSessionToTop(['a'])

    expect($pinnedSessionIds.get()).toBe(before)
  })
})

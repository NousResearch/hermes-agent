import { describe, expect, it } from 'vitest'

import { group, split } from '../model'

import { allFixedAbsorberIndex, fixedTrackSize, type TrackContext } from './track-model'

describe('allFixedAbsorberIndex', () => {
  it('picks the last uncapped track', () => {
    // terminal (uncapped height) + logs (uncapped) → logs absorbs
    const growable = [0, 1]
    const max = (i: number) => (i === 0 ? '80vh' : undefined)

    expect(allFixedAbsorberIndex(growable, max)).toBe(1)
  })

  it('skips a capped last track and picks an earlier uncapped one', () => {
    // uncapped tool panel + capped files rail at the end of a column
    const growable = [0, 1]
    const max = (i: number) => (i === 1 ? '20rem' : undefined)

    expect(allFixedAbsorberIndex(growable, max)).toBe(0)
  })

  it('refuses to absorb when every fixed track is capped (review/files rail)', () => {
    // Default right rail: review | preview | files — all declare maxWidth.
    // Promoting any of them to grow-1 dropped the clamp and ballooned ⌘G/⌘J.
    const growable = [0, 1, 2]
    const max = () => '20rem'

    expect(allFixedAbsorberIndex(growable, max)).toBe(-1)
  })
})

describe('fixedTrackSize', () => {
  const sizes: Record<string, object> = {
    workspace: { placement: 'main' },
    terminal: { width: '380px' },
    files: { width: '380px' }
  }

  const ctx: TrackContext = {
    overrides: {},
    paneFor: id => ({ area: 'panes', data: sizes[id], id, render: () => null }),
    paneGone: () => false
  }

  it('leaves the chat column flexible with a tool docked under the chat', () => {
    expect(fixedTrackSize(split('column', [group(['workspace']), group(['terminal'])]), 'row', ctx)).toBeNull()
    expect(fixedTrackSize(split('column', [group(['files']), group(['terminal'])]), 'row', ctx)).toBe('380px')
  })
})

import { describe, expect, it } from 'vitest'

import type { Contribution } from '@/contrib/types'

import { group, split } from '../model'

import { fixedTrackSize, MINIMIZED_TRACK, type TrackContext } from './track-model'

function makeContext(widths: Record<string, string>, hidden: ReadonlySet<string> = new Set()): TrackContext {
  const panes = new Map<string, Contribution>(
    Object.entries(widths).map(([id, width]) => [
      id,
      { area: 'panes', data: { width }, id, render: () => null, title: id }
    ])
  )

  return {
    overrides: {},
    paneFor: id => panes.get(id),
    paneGone: id => hidden.has(id)
  }
}

describe('fixedTrackSize with minimized groups', () => {
  it('sizes a row-minimized group as the narrow vertical rail along row', () => {
    const rail = group(['plugin'], { id: 'rail', minimized: true })
    const row = split('row', [group(['workspace'], { id: 'main' }), rail], [1, 1], 'root')
    const ctx = makeContext({ plugin: '22rem' })

    expect(fixedTrackSize(rail, 'row', ctx, 'row')).toBe(MINIMIZED_TRACK)
    expect(fixedTrackSize(row, 'row', ctx, 'row')).toBeNull()
  })

  it('keeps a column-minimized group at its normal width when measured on row', () => {
    const col = split(
      'column',
      [group(['overview'], { id: 'top' }), group(['plugin'], { id: 'bottom', minimized: true })],
      [1, 1],
      'right-col'
    )
    const ctx = makeContext({ overview: '23.75rem', plugin: '22rem' }, new Set(['overview']))

    expect(fixedTrackSize(col, 'row', ctx, 'row')).toBe('22rem')
    expect(fixedTrackSize(col, 'column', ctx, 'column')).toBe(MINIMIZED_TRACK)
  })

  it('does not collapse an unsized column-minimized group to 28px horizontally', () => {
    const col = split(
      'column',
      [group(['hidden'], { id: 'top' }), group(['plugin'], { id: 'bottom', minimized: true })],
      [1, 1],
      'right-col'
    )
    const ctx = makeContext({ hidden: '23.75rem' }, new Set(['hidden']))

    expect(fixedTrackSize(col, 'row', ctx, 'row')).toBeNull()
    expect(fixedTrackSize(col, 'column', ctx, 'column')).toBe(MINIMIZED_TRACK)
  })

  it('does not clamp a row-minimized group to 28px tall along column', () => {
    const innerRow = split('row', [group(['plugin'], { id: 'rail', minimized: true })], [1], 'inner')
    const ctx = makeContext({ plugin: '22rem' })

    expect(fixedTrackSize(innerRow, 'column', ctx, 'column')).toBeNull()
    expect(fixedTrackSize(innerRow, 'row', ctx, 'row')).toBe(MINIMIZED_TRACK)
  })
})

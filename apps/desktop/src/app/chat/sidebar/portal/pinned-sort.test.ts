import { describe, expect, it } from 'vitest'

import { makeSessionInfo } from '@/test/session-info'

import { sortPinnedSessions } from './pinned-sort'

const session = (id: string, title: string, last_active = 0) =>
  makeSessionInfo({ id, last_active, started_at: last_active, title })

const ids = (rows: readonly { id: string }[]) => rows.map(row => row.id)

describe('sortPinnedSessions', () => {
  it('keeps the hand-built pin order for manual', () => {
    const pinned = [session('z', 'Zulu'), session('a', 'Alpha')]

    expect(ids(sortPinnedSessions(pinned, 'manual'))).toEqual(['z', 'a'])
  })

  it('ranks by title on name — case and accents fold, numbers read naturally', () => {
    const pinned = [
      session('beta10', 'beta 10'),
      session('alpha-accent', 'álpha'),
      session('beta2', 'beta 2'),
      session('alpha', 'Alpha')
    ]

    expect(ids(sortPinnedSessions(pinned, 'name', { locale: 'en' }))).toEqual([
      'alpha',
      'alpha-accent',
      'beta2',
      'beta10'
    ])
  })

  it('orders titles by the threaded UI locale', () => {
    const pinned = [session('z', 'zebra'), session('a-umlaut', 'äpple')]

    // Swedish puts ä after z; English folds it next to a.
    expect(ids(sortPinnedSessions(pinned, 'name', { locale: 'sv' }))).toEqual(['z', 'a-umlaut'])
    expect(ids(sortPinnedSessions(pinned, 'name', { locale: 'en' }))).toEqual(['a-umlaut', 'z'])
  })

  it('ranks updated by live turn activity when present, else by the row clock', () => {
    const stale = session('stale', 'Stale', 100)
    const fresh = session('fresh', 'Fresh', 200)
    const turns = new Map([[stale, 300]])

    expect(ids(sortPinnedSessions([fresh, stale], 'updated'))).toEqual(['fresh', 'stale'])
    expect(ids(sortPinnedSessions([fresh, stale], 'updated', { turns }))).toEqual(['stale', 'fresh'])
  })
})

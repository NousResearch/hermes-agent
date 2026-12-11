import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'

import {
  forgetArchivedSession,
  rememberArchivedSession,
  resetArchiveUndoHistory,
  takeLastArchivedSession,
  undoLastArchive
} from './archive-undo'

function row(id: string): SessionInfo {
  return { id } as SessionInfo
}

describe('archive undo history', () => {
  beforeEach(() => {
    resetArchiveUndoHistory()
  })

  it('restores the most recently archived chat first', () => {
    rememberArchivedSession({ sessionId: 'older' })
    rememberArchivedSession({ row: row('newer'), sessionId: 'newer' })

    const restore = vi.fn()

    expect(undoLastArchive(restore)).toBe(true)
    expect(restore).toHaveBeenLastCalledWith('newer', row('newer'))

    expect(undoLastArchive(restore)).toBe(true)
    expect(restore).toHaveBeenLastCalledWith('older', undefined)

    // Nothing pending: an idle ⌘Z is a clean no-op.
    expect(undoLastArchive(restore)).toBe(false)
    expect(restore).toHaveBeenCalledTimes(2)
  })

  it('keeps a bounded stack and moves a re-archive to the front', () => {
    for (let index = 0; index < 12; index += 1) {
      rememberArchivedSession({ sessionId: `s-${index}` })
    }

    rememberArchivedSession({ sessionId: 's-5' })

    const seen: string[] = []

    for (let entry = takeLastArchivedSession(); entry; entry = takeLastArchivedSession()) {
      seen.push(entry.sessionId)
    }

    expect(seen).toHaveLength(10)
    expect(seen[0]).toBe('s-5')
    expect(seen).not.toContain('s-0')
    expect(seen).not.toContain('s-1')
  })

  it('forgets a chat restored by another path', () => {
    rememberArchivedSession({ sessionId: 'manual' })
    forgetArchivedSession('manual')

    expect(takeLastArchivedSession()).toBeUndefined()
  })
})

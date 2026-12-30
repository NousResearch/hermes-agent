import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { rememberArchivedSession, resetArchiveUndoHistory } from '@/store/archive-undo'
import { setSelectedStoredSessionId } from '@/store/session'

import { archiveSessionActions } from './archive-session-actions'

describe('archiveSessionActions', () => {
  beforeEach(() => {
    resetArchiveUndoHistory()
    setSelectedStoredSessionId(null)
  })

  it('archives whichever session is selected, and does nothing without one', () => {
    const archiveSession = vi.fn()
    const { archiveSelectedSession } = archiveSessionActions(archiveSession, vi.fn())

    archiveSelectedSession()
    expect(archiveSession).not.toHaveBeenCalled()

    setSelectedStoredSessionId('s-1')
    archiveSelectedSession()
    expect(archiveSession).toHaveBeenCalledWith('s-1')
  })

  it('undo restores the newest archived row through unarchiveSession', () => {
    const unarchiveSession = vi.fn()
    const { undoArchivedSession } = archiveSessionActions(vi.fn(), unarchiveSession)

    // Nothing archived: ⌘Z is a clean no-op.
    undoArchivedSession()
    expect(unarchiveSession).not.toHaveBeenCalled()

    rememberArchivedSession({ sessionId: 'older' })
    rememberArchivedSession({ row: { id: 'newest' } as SessionInfo, sessionId: 'newest' })

    undoArchivedSession()

    expect(unarchiveSession).toHaveBeenCalledWith('newest', { id: 'newest' })
  })
})

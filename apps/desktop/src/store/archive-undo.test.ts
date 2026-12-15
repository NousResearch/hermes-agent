import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'

import {
  $archiveUndoPending,
  forgetArchivedSession,
  rememberArchivedSession,
  resetArchiveUndoHistory,
  takeLastArchivedSession,
  undoLastArchive
} from './archive-undo'

function row(id: string, connectionId?: string): SessionInfo {
  return { connection_id: connectionId, id } as SessionInfo
}

describe('archive undo history', () => {
  beforeEach(() => {
    resetArchiveUndoHistory()
  })

  it('restores the most recently archived chat first', async () => {
    rememberArchivedSession({ sessionId: 'older' })
    rememberArchivedSession({ row: row('newer'), sessionId: 'newer' })

    const restore = vi.fn()

    expect(undoLastArchive(restore)).toBe(true)
    expect(restore).toHaveBeenLastCalledWith('newer', row('newer'))

    await vi.waitFor(() => expect($archiveUndoPending.get()).toBe(true))
    expect(undoLastArchive(restore)).toBe(true)
    await vi.waitFor(() => expect(restore).toHaveBeenLastCalledWith('older', undefined))
    await vi.waitFor(() => expect($archiveUndoPending.get()).toBe(false))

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
    expect(new Set(seen).size).toBe(seen.length)
    expect(seen).not.toContain('s-0')
    expect(seen).not.toContain('s-1')
  })

  it('keeps same-id copies from distinct gateways apart', () => {
    rememberArchivedSession({ row: row('shared', 'local'), sessionId: 'shared' })
    rememberArchivedSession({ row: row('shared', 'remote-b'), sessionId: 'shared' })

    expect(takeLastArchivedSession()?.row?.connection_id).toBe('remote-b')
    expect(takeLastArchivedSession()?.row?.connection_id).toBe('local')
  })

  it('retires only the matching gateway/profile copy', () => {
    rememberArchivedSession({ row: row('shared', 'local'), sessionId: 'shared' })
    rememberArchivedSession({ row: row('shared', 'remote-b'), sessionId: 'shared' })

    forgetArchivedSession('shared', row('shared', 'remote-b'))

    expect(takeLastArchivedSession()?.row?.connection_id).toBe('local')
    expect(takeLastArchivedSession()).toBeUndefined()
  })

  it('keeps a failed restore on the stack so it can be retried', async () => {
    rememberArchivedSession({ sessionId: 'flaky' })

    const restore = vi
      .fn()
      .mockImplementationOnce(() => {
        throw new Error('network down')
      })
      .mockResolvedValueOnce(true)

    expect(undoLastArchive(restore)).toBe(true)
    expect(restore).toHaveBeenCalledTimes(1)
    // The failed entry survived, so the retry targets the same chat instead of
    // silently restoring whatever was archived before it.
    expect($archiveUndoPending.get()).toBe(true)

    expect(undoLastArchive(restore)).toBe(true)
    await vi.waitFor(() => expect($archiveUndoPending.get()).toBe(false))
    expect(restore).toHaveBeenCalledTimes(2)
    expect(takeLastArchivedSession()).toBeUndefined()
  })

  it('forgets a chat restored by another path', () => {
    rememberArchivedSession({ sessionId: 'manual' })
    forgetArchivedSession('manual')

    expect(takeLastArchivedSession()).toBeUndefined()
    expect($archiveUndoPending.get()).toBe(false)
  })
})

/** @vitest-environment jsdom */
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { rememberChat, shareChatReturn } from '@/app/chat/sidebar/chat-return'
import { stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

const stat = vi.hoisted(() => vi.fn())
const confirmInScope = vi.hoisted(() => vi.fn())
const owners = vi.hoisted(() => new Map<string, { connectionId?: string; profile: string }>())

vi.mock('@/lib/desktop-fs', () => ({ desktopFsGatewayApi: stat }))
vi.mock('@/store/confirm', () => ({ confirmInScope }))
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<object>()),
  ambientOwnerConnectionId: () => 'local',
  sessionFileOwnerScope: (id: string) => owners.get(id) ?? null
}))

const {
  attachLibraryItemToDraft,
  attachLibraryPicksToDraft,
  largeLibrarySource,
  libraryChipSource,
  libraryRevisionsCurrent
} = await import('./library-attach')

const YESTERDAY = Date.UTC(2026, 11, 14, 12)

const sheet: ArtifactRecord = {
  href: 'file:///work/q4.xlsx',
  id: 'a1',
  kind: 'file',
  label: 'q4.xlsx',
  profile: 'default',
  sessionId: 'older-chat',
  sessionTitle: 'Q4 numbers',
  timestamp: YESTERDAY,
  value: '/work/q4.xlsx'
}

const chat = (profile: string, connectionId = 'local'): IndexedChat =>
  ({
    connectionId,
    key: 'k',
    lastActive: YESTERDAY,
    marker: null,
    profile,
    sessionId: 'older-chat',
    title: 'Q4'
  }) as IndexedChat

describe('Attach to draft from the Library', () => {
  beforeEach(() => {
    stat.mockReset()
    confirmInScope.mockReset()
    owners.clear()
    owners.set('draft-chat', { profile: 'default' })
    $connection.set({ profile: 'default' } as never)
    $selectedStoredSessionId.set('draft-chat')
    stashSessionDraft('draft-chat', 'compare with last quarter', [])
  })

  it('keeps the unsent text, refuses another profile, and asks before attaching a changed file', async () => {
    // Another profile's file never reaches this draft, and its gateway is never asked.
    expect(await attachLibraryItemToDraft(sheet, chat('work'))).toBe(false)
    expect(stat).not.toHaveBeenCalled()

    // The path now holds a revision written after yesterday's chat: declining leaves the draft as it was.
    stat.mockResolvedValue({ mtimeMs: YESTERDAY + 3_600_000, stamp: 'today' })
    confirmInScope.mockResolvedValue(false)
    expect(await attachLibraryItemToDraft(sheet, chat('default'))).toBe(false)
    expect(confirmInScope).toHaveBeenCalledTimes(1)
    expect(takeSessionDraft('draft-chat').attachments).toEqual([])

    // The unchanged revision attaches as a reference chip pinned to its stamp, beside the text.
    stat.mockResolvedValue({ mtimeMs: YESTERDAY - 60_000, stamp: 'yesterday' })
    expect(await attachLibraryItemToDraft(sheet, chat('default'))).toBe(true)
    expect(confirmInScope).toHaveBeenCalledTimes(1)
    expect(stat).toHaveBeenLastCalledWith('stat', '/work/q4.xlsx', {
      owner: { connectionId: 'local', profile: 'default' },
      sessionId: 'older-chat'
    })

    const draft = takeSessionDraft('draft-chat')
    expect(draft.text).toBe('compare with last quarter')
    expect(draft.attachments).toHaveLength(1)
    expect(draft.attachments[0]).toMatchObject({
      kind: 'file',
      libraryRevision: { stamp: 'yesterday' },
      refText: '@file:/work/q4.xlsx'
    })
    // No local path: the send never reads or uploads this machine's copy.
    expect(draft.attachments[0]?.path).toBeUndefined()
  })

  it('rejects a changed destination before stat and a chat switch during stat', async () => {
    stat.mockResolvedValue({ mtimeMs: YESTERDAY, stamp: 'same' })
    await attachLibraryItemToDraft(sheet, chat('default'))
    const { attachments } = takeSessionDraft('draft-chat')
    owners.set('draft-chat', { profile: 'other' })
    expect(await libraryRevisionsCurrent(attachments)).toBe(false)
    await expect(libraryChipSource(attachments[0]!, 'draft-chat')).rejects.toThrow('default profile')
    expect(stat).toHaveBeenCalledTimes(1)

    owners.set('draft-chat', { profile: 'default' })
    stat.mockImplementationOnce(async () => {
      $selectedStoredSessionId.set('another-chat')

      return { mtimeMs: YESTERDAY, stamp: 'same' }
    })
    expect(await libraryRevisionsCurrent(attachments)).toBe(false)
    expect(stat).toHaveBeenCalledTimes(2)
  })

  it('fills the split Chats returns to, not the main chat, and refuses if it closed meanwhile', async () => {
    const tile = { ownerProfile: 'default', storedSessionId: 'split-chat' }
    owners.set('split-chat', { profile: 'default' })
    stashSessionDraft('split-chat', 'compare these', [])
    $sessionTiles.set([tile] as never)
    const stop = shareChatReturn({ current: { ...rememberChat('/draft-chat'), tile } })

    try {
      stat.mockResolvedValue({ mtimeMs: YESTERDAY, stamp: 'same' })
      expect(await attachLibraryItemToDraft(sheet, chat('default'))).toBe(true)
      expect(takeSessionDraft('split-chat')).toMatchObject({
        attachments: [{ label: 'q4.xlsx' }],
        text: 'compare these'
      })
      expect(takeSessionDraft('draft-chat').attachments).toEqual([])

      stashSessionDraft('split-chat', '', [])
      stat.mockImplementationOnce(async () => {
        $sessionTiles.set([])

        return { mtimeMs: YESTERDAY, stamp: 'same' }
      })
      expect(await attachLibraryItemToDraft(sheet, chat('default'))).toBe(false)
      expect(takeSessionDraft('draft-chat').attachments).toEqual([])
    } finally {
      stop()
      $sessionTiles.set([])
    }
  })

  it('keeps two chats’ same relative path as two distinct chips', async () => {
    stat.mockResolvedValue({ mtimeMs: YESTERDAY - 60_000, stamp: 'same' })

    const picks = [
      {
        chat: { ...chat('default'), sessionId: 'split-a' } as IndexedChat,
        item: { ...sheet, id: 'a1', sessionId: 'split-a', value: './notes.md' }
      },
      {
        chat: { ...chat('default'), sessionId: 'split-b' } as IndexedChat,
        item: { ...sheet, id: 'b1', sessionId: 'split-b', value: './notes.md' }
      }
    ]

    expect(await attachLibraryPicksToDraft(picks)).toBe(true)

    const { attachments } = takeSessionDraft('draft-chat')
    expect(attachments).toHaveLength(2)
    expect(new Set(attachments.map(chip => chip.id)).size).toBe(2)
    expect(attachments.map(chip => chip.label)).toEqual(['q4.xlsx', 'q4.xlsx'])
  })

  it('only stages an oversized file by absolute path on the gateway that resolved it', () => {
    const source = { path: '/r1/notes.csv', size: 20 * 1024 * 1024, stamp: 'v1' }

    expect(largeLibrarySource({ ...source, mtimeMs: YESTERDAY })).toBe(source.path)
    expect(largeLibrarySource(source)).toBeNull() // SSH workspace, not a gateway path
    expect(largeLibrarySource({ ...source, mtimeMs: YESTERDAY, path: './notes.csv' })).toBeNull()
    expect(largeLibrarySource({ ...source, mtimeMs: YESTERDAY, size: 1024 })).toBeNull()
  })

  it('stops the send when the file changed after it was attached', async () => {
    stat.mockResolvedValue({ mtimeMs: YESTERDAY - 60_000, stamp: 'yesterday' })
    await attachLibraryItemToDraft(sheet, chat('default'))
    const { attachments } = takeSessionDraft('draft-chat')

    expect(await libraryRevisionsCurrent(attachments)).toBe(true)

    stat.mockResolvedValue({ mtimeMs: Date.now(), stamp: 'rewritten' })
    expect(await libraryRevisionsCurrent(attachments)).toBe(false)

    stat.mockRejectedValue(new Error('gone'))
    expect(await libraryRevisionsCurrent(attachments)).toBe(false)
  })
})

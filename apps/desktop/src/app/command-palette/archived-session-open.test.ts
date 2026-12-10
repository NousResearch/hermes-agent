import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { $openedArchivedSessions, archivedRowForStoredSession } from '@/store/opened-archived-sessions'
import { $sessions, $unlistedSessionOwnerRows, knownSessionOwner, ownerLookupSessionRows } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { openArchivedSessionFromPalette } from './archived-session-open'

const openSessionFromPicker = vi.hoisted(() => vi.fn())

vi.mock('../open-session', async () => ({
  ...(await vi.importActual<object>('../open-session')),
  openSessionFromPicker
}))

const row = { archived: true, id: 'old-chat', profile: 'default', title: 'Old chat' } as SessionInfo

afterEach(() => {
  $openedArchivedSessions.set([])
  $unlistedSessionOwnerRows.set([])
  $sessions.set([])
  vi.clearAllMocks()
})

describe('⌘K on an archived chat', () => {
  it('opens the chat itself through the picker door, like a live row', () => {
    const navigate = vi.fn()

    openArchivedSessionFromPalette(row, navigate, undefined)

    expect(openSessionFromPicker).toHaveBeenCalledWith('old-chat', navigate, 'stack')
    // Never the old detour into Settings › Sessions.
    expect(navigate).not.toHaveBeenCalled()
  })

  it('keeps the row modifiers: ⌘/Ctrl opens a tab, ⇧⌘ a window', () => {
    const navigate = vi.fn()

    openArchivedSessionFromPalette(row, navigate, { ctrlKey: true })
    openArchivedSessionFromPalette(row, navigate, { metaKey: true, shiftKey: true })

    expect(openSessionFromPicker.mock.calls.map(call => call[2])).toEqual(['tab', 'window'])
  })

  it('notes the chat as archived so its surface can show the bar', () => {
    openArchivedSessionFromPalette(row, vi.fn(), undefined)
    openArchivedSessionFromPalette(row, vi.fn(), undefined)

    expect($openedArchivedSessions.get()).toHaveLength(1)
    expect(archivedRowForStoredSession('old-chat')?.id).toBe('old-chat')
    expect(archivedRowForStoredSession('another-chat')).toBeNull()
  })

  it('names the chat owner for its RPCs without listing it in the sidebar', () => {
    openArchivedSessionFromPalette({ ...row, profile: 'work' }, vi.fn(), undefined)

    // The owner ladder's row rung finds it (else session.control.read / send fail closed).
    expect(knownSessionOwner(ownerLookupSessionRows(), 'old-chat')).toBe('work')
    // …but it never becomes a sidebar row.
    expect($sessions.get()).toEqual([])
  })

  it('the palette wires archived rows to this door, not to the Settings list', () => {
    const source = readFileSync(fileURLToPath(new URL('./index.tsx', import.meta.url)), 'utf8')

    expect(source).not.toContain('tab=sessions&session=')
    expect(source).toContain('runWithEvent: goArchivedSession(session.row)')
  })
})

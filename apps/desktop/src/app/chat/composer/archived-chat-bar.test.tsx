import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $openedArchivedSessions, noteOpenedArchivedSession } from '@/store/opened-archived-sessions'
import { $cronSessions, $messagingSessions, $sessions, $unlistedSessionOwnerRows } from '@/store/session'
import { $archivedSessions } from '@/store/sidebar-archive'
import type { SessionInfo } from '@/types/hermes'

import { ArchivedChatBar } from './archived-chat-bar'

const setSessionArchived = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  setSessionArchived
}))

const archived = {
  archived: true,
  id: 'old-chat',
  profile: 'work',
  source: 'desktop',
  title: 'Old chat'
} as SessionInfo

afterEach(() => {
  cleanup()
  $openedArchivedSessions.set([])
  $unlistedSessionOwnerRows.set([])
  $archivedSessions.set([])
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  vi.clearAllMocks()
})

describe('ArchivedChatBar', () => {
  it('shows nothing on a normal chat', () => {
    $sessions.set([{ ...archived, archived: false, id: 'live-chat' }])
    const { container } = render(<ArchivedChatBar sessionId="live-chat" />)

    expect(container.innerHTML).toBe('')
  })

  it('shows «Archived · Unarchive» on a chat opened from ⌘K', () => {
    noteOpenedArchivedSession(archived)
    render(<ArchivedChatBar sessionId="old-chat" />)

    expect(screen.getByText('Archived')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Unarchive' })).toBeTruthy()
  })

  it('shows on a chat opened from the sidebar Archived view too', () => {
    $archivedSessions.set([archived])
    render(<ArchivedChatBar sessionId="old-chat" />)

    expect(screen.getByRole('button', { name: 'Unarchive' })).toBeTruthy()
  })

  it('Unarchive writes archived=false for the row owner, relists the chat and hides the bar', async () => {
    setSessionArchived.mockResolvedValue(undefined)
    noteOpenedArchivedSession(archived)
    $archivedSessions.set([archived])
    render(<ArchivedChatBar sessionId="old-chat" />)

    fireEvent.click(screen.getByRole('button', { name: 'Unarchive' }))

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Unarchive' })).toBeNull())
    expect(setSessionArchived).toHaveBeenCalledWith('old-chat', false, 'work')
    expect($sessions.get().map(row => [row.id, row.archived])).toEqual([['old-chat', false]])
    expect($archivedSessions.get()).toEqual([])
    expect($openedArchivedSessions.get()).toEqual([])
  })

  it('keeps the bar when the write fails', async () => {
    setSessionArchived.mockRejectedValue(new Error('offline'))
    noteOpenedArchivedSession(archived)
    render(<ArchivedChatBar sessionId="old-chat" />)

    fireEvent.click(screen.getByRole('button', { name: 'Unarchive' }))

    await waitFor(() => expect(setSessionArchived).toHaveBeenCalled())
    expect(screen.getByRole('button', { name: 'Unarchive' })).toBeTruthy()
    expect($sessions.get()).toEqual([])
  })

  it('drops when another door (Settings › Sessions, sidebar menu) restored the chat', () => {
    noteOpenedArchivedSession(archived)
    render(<ArchivedChatBar sessionId="old-chat" />)
    expect(screen.getByRole('button', { name: 'Unarchive' })).toBeTruthy()

    act(() => $sessions.set([{ ...archived, archived: false }]))

    expect(screen.queryByRole('button', { name: 'Unarchive' })).toBeNull()
  })
})

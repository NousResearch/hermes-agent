import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { _resetItemIndexForTests } from '@/store/item-index'
import { $savedMessageJump, setMessageSaved, setSavedMessagesEnabled } from '@/store/saved-messages'
import { $sessionResumeRequest } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { ArtifactsView } from './index'

const openSession = vi.hoisted(() => vi.fn())
vi.mock('../open-session', async () => ({ ...(await vi.importActual('../open-session')), openSession }))

vi.mock('@/store/focused-agent', async () => ({
  ...(await vi.importActual('@/store/focused-agent')),
  $focusedAgentOwner: (await import('nanostores')).atom({ connectionId: 'studio', profile: 'work' })
}))

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: async () => ({ sessions: [{ id: 'library-test', title: 'Research', profile: 'default' }] }),
  getSessionMessages: async () => ({
    session_id: 'library-test',
    messages: [{ role: 'assistant', timestamp: 1000, content: 'MEDIA:/workspace/report.md' }]
  })
}))

afterEach(() => {
  cleanup()
  $savedMessageJump.set(null)
  setSavedMessagesEnabled(true)
  $shellChoice.set(null)
  window.localStorage.clear()
  _resetItemIndexForTests()
})

// Classic keeps main's words; the redesign's Library has its own (app/library/library-copy.ts).
const WORDS = {
  classic: {
    search: 'Search artifacts...',
    none: 'No artifacts found',
    empty: 'Generated images and file outputs will appear here as sessions produce them.'
  },
  redesign: {
    search: 'Search library',
    none: 'No matches',
    empty: 'Images, files and links from your recent chats show up here.'
  }
}

it.each([false, true])('keeps an indexed library recoverable after a search has no matches (V2=%s)', async enabled => {
  $shellChoice.set(enabled)
  render(
    <MemoryRouter>
      <ArtifactsView />
    </MemoryRouter>
  )
  const words = WORDS[enabled ? 'redesign' : 'classic']
  await screen.findByRole('button', { name: 'report.md' })

  const search = screen.getByRole('textbox', { name: words.search })
  fireEvent.change(search, { target: { value: 'unmatched-document' } })
  expect(await screen.findByText(words.none)).toBeTruthy()
  // Classic keeps main's one empty state, its description included; the redesign says only "No matches".
  expect(screen.queryByText(words.empty) !== null).toBe(!enabled)

  fireEvent.change(search, { target: { value: '' } })
  expect(await screen.findByRole('button', { name: 'report.md' })).toBeTruthy()
})
it.each([false, true])(
  'searches and removes private chat cards independently of the file index (portal=%s)',
  async portal => {
    $shellChoice.set(portal)
    setSavedMessagesEnabled(true)
    const owner = { connectionId: 'studio', profile: 'work', mode: 'remote' as const, targetProfile: 'backend' }
    const row = { sessionId: 'original', title: 'Field notes', timestamp: 1700000000000 }
    setMessageSaved(owner, { ...row, role: 'user', rowId: 1, preview: 'Which trail?' }, true)
    setMessageSaved(owner, { ...row, role: 'assistant', rowId: 2, preview: 'Northern route' }, true)
    render(
      <MemoryRouter initialEntries={['/?tab=chat']}>
        <ArtifactsView />
      </MemoryRouter>
    )
    expect(await screen.findByText('Which trail?')).toBeTruthy()
    const search = screen.getByRole('textbox')
    fireEvent.change(search, { target: { value: 'NORTH' } })
    expect(await screen.findByText('Northern route')).toBeTruthy()
    expect(screen.queryByText('Which trail?')).toBeNull()
    fireEvent.click(screen.getByText('Northern route'))
    expect($sessionResumeRequest.get()?.ownerRoute).toEqual(owner)
    expect(openSession).toHaveBeenCalledWith(
      'original',
      expect.any(Function),
      'in-place',
      expect.objectContaining({ ownerRoute: owner })
    )
    expect($savedMessageJump.get()).toEqual({ ...owner, sessionId: 'original', rowId: 2 })
    fireEvent.click(screen.getByRole('button', { name: 'Remove bookmark' }))
    fireEvent.change(search, { target: { value: '' } })
    expect(await screen.findByText('Which trail?')).toBeTruthy()
    expect(screen.queryByText('Northern route')).toBeNull()
    await act(async () => {
      setSavedMessagesEnabled(false)
    })
    expect(screen.queryByText('Which trail?')).toBeNull()
  }
)

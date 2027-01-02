import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $shellChoice } from '@/store/shell-variant'

import { ArtifactsView } from './index'

vi.mock('@/api/library-items', () => ({
  getLibraryItems: async () => ({
    items: [
      {
        kind: 'document',
        last_active: 1,
        message_id: 1,
        profile: 'default',
        session_id: 'library-test',
        session_title: 'Research',
        timestamp: 1000,
        value: '/workspace/report.md'
      }
    ]
  })
}))

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

// Classic keeps main's words; the redesign's Library has its own (app/library/library-copy.ts).
const WORDS = {
  classic: {
    search: 'Search artifacts...',
    none: 'No artifacts found',
    empty: 'Generated images and file outputs will appear here as sessions produce them.'
  },
  redesign: {
    search: 'Search documents',
    none: 'No matches',
    empty: 'What Hermes makes in your chats shows up here: images, videos, documents and other files.'
  }
}

it.each([false, true])('keeps an indexed library recoverable after a search has no matches (V2=%s)', async enabled => {
  $shellChoice.set(enabled)
  render(
    <MemoryRouter initialEntries={[enabled ? '/?tab=document' : '/']}>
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

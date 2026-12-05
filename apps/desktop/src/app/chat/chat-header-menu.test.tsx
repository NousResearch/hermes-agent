import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pinnedSessionIds } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

import { ChatHeader } from './chat-header'

function renderHeader() {
  return render(
    <MemoryRouter>
      <ChatHeader
        activeSessionId="runtime-1"
        isRoutedSessionView={false}
        onDeleteSelectedSession={vi.fn()}
        onToggleSelectedPin={vi.fn()}
        selectedSessionId="stored-1"
      />
    </MemoryRouter>
  )
}

describe('ChatHeader session actions trigger', () => {
  beforeEach(() => {
    stubMenuDomApis()
    $pinnedSessionIds.set([])
    $profiles.set([])
    $sessions.set([{ id: 'stored-1', message_count: 3, title: 'Stable chat' } as never])
  })

  afterEach(() => {
    cleanup()
    $pinnedSessionIds.set([])
    $profiles.set([])
    $sessions.set([])
  })

  it('opens the real session actions menu through the cloned trigger props', async () => {
    renderHeader()

    fireEvent.pointerDown(screen.getByRole('button', { name: /Stable chat/ }), { button: 0, ctrlKey: false })

    expect(await screen.findByRole('menuitem', { name: /Rename/ })).toBeTruthy()
  })
})

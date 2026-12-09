import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessions } from '@/store/session'
import { makeCwdSession } from '@/test/session-info'

import { SimplifiedSessionList } from './simplified-session-list'

// A redesign chat row archives in one click from beside its … menu, through the menu's own verb.

const noop = () => {}

function mountRow(session: SessionInfo, ambiguousIds: ReadonlySet<string> = new Set()) {
  const onArchiveSession = vi.fn()
  const onResumeSession = vi.fn()

  $sessions.set([session])

  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={ambiguousIds}
            onArchiveSession={onArchiveSession}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={onResumeSession}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={[session]}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  return { onArchiveSession, onResumeSession }
}

const chat = (overrides: Partial<SessionInfo> = {}) =>
  makeCwdSession('/www/app', { connection_id: 'local', id: 'tidy', profile: 'default', title: 'Tidy up', ...overrides })

beforeEach(() => {
  setInterfaceMode('simple')
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
})

afterEach(() => {
  cleanup()
  $sessions.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe("a chat row's Archive shortcut", () => {
  it('archives that chat in one click without opening it', () => {
    const session = chat()
    const { onArchiveSession, onResumeSession } = mountRow(session)

    fireEvent.click(screen.getByRole('button', { name: 'Archive: Tidy up' }))

    expect(onArchiveSession).toHaveBeenCalledTimes(1)
    expect(onArchiveSession).toHaveBeenCalledWith('tidy', session)
    expect(onResumeSession).not.toHaveBeenCalled()
    expect(screen.queryByRole('menu')).toBeNull()
  })

  it('restores an archived chat, as the menu item does there', () => {
    const session = chat({ archived: true })
    const { onArchiveSession } = mountRow(session)

    expect(screen.queryByRole('button', { name: 'Archive: Tidy up' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Unarchive: Tidy up' }))

    expect(onArchiveSession).toHaveBeenCalledWith('tidy', session)
  })

  it('stands down with the menu on a twin row whose owner is ambiguous', () => {
    mountRow(chat(), new Set(['tidy']))

    expect(screen.queryByRole('button', { name: /Archive/ })).toBeNull()
  })
})

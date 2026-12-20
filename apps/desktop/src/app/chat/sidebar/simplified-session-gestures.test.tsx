import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { openSession } from '@/app/open-session'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { makeCwdSession } from '@/test/session-info'

import { sessionRowKey } from './simplified-session-identity'
import { SimplifiedSessionList } from './simplified-session-list'
vi.mock('@/app/open-session', { spy: true })
beforeEach(() => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
  vi.mocked(openSession).mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $sessions.set([])
  $sessionTiles.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

function mount({ archived = false, pinned = false } = {}) {
  const row = makeCwdSession('/www/app', {
    archived,
    connection_id: 'local',
    id: 'chat',
    profile: 'default',
    title: 'Gesture row'
  })

  $sessions.set([row])
  const resume = vi.fn()
  const archive = vi.fn()
  const update = vi.fn()
  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={archive}
            onBranchSession={() => undefined}
            onDeleteSession={() => undefined}
            onResumeSession={resume}
            onUpdate={update}
            pinnedIds={new Set(pinned ? [sessionRowKey(row)] : [])}
            sessions={[row]}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  return { archive, resume, row, target: screen.getByText('Gesture row'), update }
}

it.each([false, true])('shift-click toggles pin from %s without opening the chat', pinned => {
  const { archive, resume, row, target, update } = mount({ pinned })

  fireEvent.click(target, { shiftKey: true })

  expect(update).toHaveBeenCalledExactlyOnceWith(row, 'pinned', !pinned)
  expect(archive).not.toHaveBeenCalled()
  expect(resume).not.toHaveBeenCalled()
  expect(openSession).not.toHaveBeenCalled()
})

it.each([false, true])('alt+shift-click uses the archive action for archived=%s', archived => {
  const { archive, resume, row, target, update } = mount({ archived })

  fireEvent.click(target, { altKey: true, shiftKey: true })

  expect(archive).toHaveBeenCalledExactlyOnceWith(row.id, row)
  expect(update).not.toHaveBeenCalled()
  expect(resume).not.toHaveBeenCalled()
  expect(openSession).not.toHaveBeenCalled()
})

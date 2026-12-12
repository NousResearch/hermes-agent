import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { openSession } from '@/app/open-session'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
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

function mount({ ambiguous = false, archived = false, pinned = false, pending = false } = {}) {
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
            ambiguousIds={new Set(ambiguous ? [row.id] : [])}
            onArchiveSession={archive}
            onBranchSession={() => undefined}
            onDeleteSession={() => undefined}
            onResumeSession={resume}
            onUpdate={update}
            pinnedIds={new Set(pinned ? [sessionRowKey(row)] : [])}
            pinPending={() => pending}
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

it.each([
  ['pin pending', { pending: true }, { shiftKey: true }],
  ['pin has no unique owner', { ambiguous: true }, { shiftKey: true }],
  ['archive has no unique owner', { ambiguous: true }, { altKey: true, shiftKey: true }]
] as const)('does not mutate or open a chat when %s', (_, state, modifiers) => {
  const { archive, resume, target, update } = mount(state)

  fireEvent.click(target, modifiers)

  expect(update).not.toHaveBeenCalled()
  expect(archive).not.toHaveBeenCalled()
  expect(resume).not.toHaveBeenCalled()
  expect(openSession).not.toHaveBeenCalled()
})

it.each([
  ['control', { ctrlKey: true }, 'tab'],
  ['command', { metaKey: true }, 'tab'],
  ['control+shift', { ctrlKey: true, shiftKey: true }, 'window'],
  ['command+shift', { metaKey: true, shiftKey: true }, 'window']
] as const)('%s-click keeps the owner-qualified %s action', (_, modifiers, intent) => {
  const { archive, resume, row, target, update } = mount()

  fireEvent.click(target, modifiers)

  expect(openSession).toHaveBeenCalledExactlyOnceWith(row.id, expect.any(Function), intent, {
    ownerRoute: sessionOwnerRouteFromRow(row),
    workspaceMode: 'sessions'
  })
  expect(archive).not.toHaveBeenCalled()
  expect(update).not.toHaveBeenCalled()
  expect(resume).not.toHaveBeenCalled()
})

it('plain click resumes the session', () => {
  const { archive, resume, row, target, update } = mount()

  fireEvent.click(target)

  expect(resume).toHaveBeenCalledExactlyOnceWith(row.id, row)
  expect(archive).not.toHaveBeenCalled()
  expect(update).not.toHaveBeenCalled()
  expect(openSession).not.toHaveBeenCalled()
})

it('a modified context-menu press does not dispatch a left-click shortcut', () => {
  const { archive, resume, target, update } = mount()

  fireEvent.contextMenu(target, { altKey: true, button: 2, shiftKey: true })

  expect(archive).not.toHaveBeenCalled()
  expect(update).not.toHaveBeenCalled()
  expect(resume).not.toHaveBeenCalled()
  expect(openSession).not.toHaveBeenCalled()
})

import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessions } from '@/store/session'
import { clearRuntimeSessionOwners, recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeCwdSession } from '@/test/session-info'

import { SimplifiedSessionList } from '../simplified-session-list'

import { clearTypeTransitions } from './portal-type-label'

const noop = () => {}

function mount(sessions: SessionInfo[], ambiguousIds = new Set<string>()) {
  const { container } = render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={ambiguousIds}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  return container.querySelectorAll<HTMLElement>('.portal-session-row')
}

it('shows a remote running turn as working even on an unread row', () => {
  const chat = makeCwdSession(null, { id: 'remote', is_running: true, title: 'Remote chat', unread: true })
  // The row's persisted read state claims 'unread' for it; only a runtime may outvote the running flag.
  act(() => $sessions.set([chat]))
  const [running] = mount([chat])

  expect(running.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Working')
  act(() => $sessions.set([]))
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  clearRuntimeSessionOwners()
  clearTypeTransitions()
})

it('lets an idle local runtime clear a stale running flag', () => {
  const chat = makeCwdSession(null, { id: 'focused', is_running: true, title: 'Focused chat' })
  act(() => $sessions.set([chat]))
  // This window holds the runtime and its turn is over: the listing's flag is stale, not the runtime.
  act(() => publishSessionState('runtime', { ...createClientSessionState('focused'), busy: false }))
  const [focused] = mount([chat])

  expect(focused.querySelector('[data-slot="session-meta"]')?.textContent).not.toBe('Working')
  act(() => $sessions.set([]))
})

it('keeps a live needs-input state on a chat that is still running', () => {
  const chat = makeCwdSession(null, { id: 'asking', is_running: true, title: 'Asking chat' })
  act(() => $sessions.set([chat]))
  act(() => publishSessionState('runtime', { ...createClientSessionState('asking'), needsInput: true }))
  const [asking] = mount([chat])

  expect(asking.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Needs input')
  act(() => $sessions.set([]))
})

it('shows a listed running turn before local hydration, but not after this window saw it end', () => {
  const chat = makeCwdSession(null, { id: 'running', is_running: true, title: 'Running chat' })
  const [running, recent] = mount([chat, makeCwdSession(null, { is_active: true })])

  expect(running.querySelector('[data-slot="session-meta"]')?.textContent).toBe('Working')
  expect(running.querySelector('[data-glyph="spinner"]')).not.toBeNull()
  expect(recent.dataset.working).toBeUndefined()

  const state = createClientSessionState(chat.id)
  act(() => publishSessionState('runtime', { ...state, busy: true }))
  act(() => publishSessionState('runtime', { ...state, busy: false }))
  expect(running.dataset.working).toBeUndefined()
  expect(running.querySelector('time')).not.toBeNull()
})

it('omits the age rather than showing January 1970 for a missing timestamp', () => {
  const [row] = mount([makeCwdSession(null, { last_active: 0, started_at: 0 })])
  // The animation slot stays mounted even when it has no date to announce.
  const time = row.querySelector('time')
  expect(time?.textContent).toBe('')
  expect(time?.hasAttribute('datetime')).toBe(false)
  expect(time?.hasAttribute('aria-label')).toBe(false)
  expect(time?.hasAttribute('title')).toBe(false)
})

it('renders the same first-paint age and date for epoch seconds and milliseconds', () => {
  const at = Math.floor(Date.now() / 1000) * 1000 - 2.5 * 3_600_000
  const rows = mount([
    makeCwdSession(null, { last_active: at / 1000 }),
    makeCwdSession(null, { last_active: at }),
    makeCwdSession(null, { last_active: 0, started_at: at })
  ])

  expect(rows).toHaveLength(3)
  for (const row of rows) {
    const time = row.querySelector('time')
    expect(time?.textContent).toBe('2h')
    expect(time?.dateTime).toBe(new Date(at).toISOString())
  }
})

it('keeps a running listing and a local runtime separate when two owners share an id', () => {
  const chat = makeCwdSession(null, { connection_id: 'local', id: 'twin', profile: 'default' })
  const remote = { ...chat, connection_id: 'other', is_running: true }
  recordRuntimeSessionEventScope({ connectionId: 'local', profile: 'default', session_id: 'runtime' })
  publishSessionState('runtime', createClientSessionState(chat.id))
  const [here, there] = mount([chat, remote], new Set([chat.id]))

  expect(here.dataset.working).toBeUndefined()
  expect(there.dataset.working).toBe('true')
})

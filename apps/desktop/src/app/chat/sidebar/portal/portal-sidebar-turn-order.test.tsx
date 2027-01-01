import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { Harness, type HarnessHandle } from '@/app/session/hooks/use-prompt-actions/index-test-utils'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { getSession, type SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import {
  $portalAgentChatOrder,
  $portalPinnedByActivity,
  $portalProjectChatExpansion,
  agentSidebarKey,
  setAgentChatOrder,
  setProjectChatExpansion
} from '@/store/agent-sidebar-preferences'
import { $pinnedSessionIds, setSidebarOrdering } from '@/store/layout'
import { patchPortalProjectSessionRow } from '@/store/portal-project-delta'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  $portalProjectSessions,
  mergeBackendPortalProjects,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import { $portalNoProjectPreviewSessions, setPortalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoading,
  $unlistedSessionOwnerRows,
  touchSessionActivity
} from '@/store/session'
import { applySessionsChangeDelta } from '@/store/session-delta-patch'
import { deleteRuntimeSessionOwner, recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'
import { $sessionStates } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebar } from './portal-sidebar'

vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
vi.mock('@/hermes', async original => ({ ...(await original<Record<string, unknown>>()), getSession: vi.fn() }))

const noop = () => {}
const owner = { connectionId: null, profile: 'default' }
const ids = ['first', 'second', 'question', 'fourth', 'fifth']
const now = Math.floor(Date.now() / 1000)

function mount() {
  const { container } = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SidebarProvider>
              <PortalSidebar
                currentView="chat"
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onLoadMoreSessions={noop}
                onManageCronJob={noop}
                onNavigate={noop}
                onNewSessionInWorkspace={noop}
                onNewSessionSplit={noop}
                onResumeSession={noop}
                onRetrySessions={noop}
                onTriggerCronJob={async () => {}}
              />
            </SidebarProvider>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )

  const titles = () =>
    [...container.querySelectorAll('.portal-session-row [data-slot="session-title"]')].map(el => el.textContent)

  return { container, titles }
}

beforeEach(() => {
  vi.mocked(getSession).mockReset()
  setPortalPreferred(true)
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
  $sessionsLoading.set(false)
  $sessions.set(
    ids.map((id, i) =>
      makeSessionInfo({
        id,
        title: id,
        source: 'desktop',
        profile: owner.profile,
        message_count: 2,
        started_at: now - 500 + i,
        last_active: now - 3 - i
      })
    )
  )
  $sessionStates.set(
    Object.fromEntries(
      ids.map(id => [id, { ...createClientSessionState(id), busy: true, needsInput: id === 'question' }])
    )
  )
  $selectedStoredSessionId.set('question')
  $activeSessionId.set('question')
})

afterEach(() => {
  cleanup()
  setPortalPreferred(false)
  $sessions.set([])
  $messagingSessions.set([])
  $unlistedSessionOwnerRows.set([])
  $sessionStates.set({})
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $portalAgentChatOrder.set({})
  $portalProjectChatExpansion.set({})
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalNoProjectPreviewSessions.set({})
  setSidebarOrdering('updated')
  $portalPinnedByActivity.set(false)
  $pinnedSessionIds.set([])
  deleteRuntimeSessionOwner('runtime')
  deleteRuntimeSessionOwner('fifth')
})

function refresh(changes: string[]) {
  return applySessionsChangeDelta(
    [{ ...owner, deletedIds: new Set(), fullRefresh: false, sessionIds: new Set(changes), treeChanged: false }],
    'local'
  )
}

it('keeps Updated stable after every individual delta and across batches, then raises a finished chat', async () => {
  const { container, titles } = mount()
  expect(titles()).toEqual(ids)
  const changes = ['fifth', 'fourth', 'first']
  const requests = changes.map(() => Promise.withResolvers<SessionInfo>())

  for (const request of requests) {
    vi.mocked(getSession).mockReturnValueOnce(request.promise)
  }

  const batch = refresh(changes)

  for (const [i, id] of changes.entries()) {
    const row = $sessions.get().find(row => row.id === id)!
    const last_active = now + i + 1
    await act(async () => requests[i].resolve({ ...row, last_active }))
    expect($sessions.get()[0]).toMatchObject({ id, last_active })
    expect.soft(titles()).toEqual(ids)
    const selected = container.querySelector('.portal-session-row[aria-current="page"]')
    expect(selected?.querySelector('[data-slot="session-title"]')?.textContent).toBe('question')
    expect(selected?.querySelector('.portal-row-mark')?.getAttribute('data-state')).toBe('needs-input')
  }
  expect((await batch).fallbackToFullRefresh).toBe(false)

  const fifth = $sessions.get().find(row => row.id === 'fifth')!
  vi.mocked(getSession).mockResolvedValueOnce({ ...fifth, title: 'Renamed', tool_call_count: 4, last_active: now + 10 })
  await act(async () => {
    await refresh(['fifth'])
  })
  expect($sessions.get()[0].tool_call_count).toBe(4)
  expect.soft(titles()).toEqual([...ids.slice(0, 4), 'Renamed'])
  act(() => $sessionStates.set({ ...$sessionStates.get(), fifth: createClientSessionState('fifth') }))
  expect(titles()).toEqual(['Renamed', ...ids.slice(0, 4)])
})

it('respects a drag during work without suppressing explicit sorts or the next send', () => {
  const arranged = ['second', 'first', 'question', 'fourth', 'fifth']
  setAgentChatOrder(owner, { at: now * 1000, ids: arranged })
  const { titles } = mount()
  expect(titles()).toEqual(arranged)
  act(() => $sessions.set($sessions.get().map(row => (row.id === 'fourth' ? { ...row, last_active: now + 1 } : row))))
  expect.soft(titles()).toEqual(arranged)
  act(() => setSidebarOrdering('created'))
  expect(titles()).toEqual(ids.toReversed())
  act(() => setSidebarOrdering('status'))
  expect(titles()[0]).toBe('question')
  act(() => setSidebarOrdering('updated'))
  act(() => $sessionStates.set({ ...$sessionStates.get(), fifth: createClientSessionState('fifth') }))
  act(() => {
    touchSessionActivity('fifth', { at: now + 2 })
    $sessionStates.set({ ...$sessionStates.get(), fifth: { ...createClientSessionState('fifth'), busy: true } })
  })
  expect(titles()[0]).toBe('fifth')
})

it('keeps the turn position when a chat leaves recents for the Home preview and comes back', () => {
  const { titles } = mount()
  const [background, ...others] = $sessions.get().toReversed()
  act(() => {
    setPortalNoProjectPreviewSessions(owner, [background])
    $sessions.set(others)
  })
  expect(titles()).toEqual(ids)
  const progress = { ...background, last_active: now + 1 }
  act(() => setPortalNoProjectPreviewSessions(owner, [progress]))
  expect.soft(titles()).toEqual(ids)
  act(() => $sessions.set([progress, ...others]))
  expect(titles()).toEqual(ids)
})

it('holds a running paged chat in place, ordered with the main window by activity', () => {
  const project = 'p_work'
  const loaded = { ...$sessions.get()[2], project_id: project, last_active: now - 100 }
  const chats = $sessions
    .get()
    .slice(-2)
    .map(row => ({ ...row, project_id: project }))
  const load = (rows: SessionInfo[]) =>
    setPortalProjectSessionsLoaded(
      owner,
      project,
      rows,
      rows.map(row => row.id),
      2
    )
  $sessions.set([loaded])
  mergeBackendPortalProjects(owner, [{ id: project, name: 'Work', primary_path: '/work' }])
  $portalProjectExpanded.set({ [project]: true })
  setProjectChatExpansion(agentSidebarKey(owner), project, 10)
  load(chats)
  const { titles } = mount()
  expect(titles()).toEqual(['fourth', 'fifth', 'question'])
  act(() => load([{ ...chats[1], last_active: now + 1 }, chats[0]]))
  expect(titles()).toEqual(['fourth', 'fifth', 'question'])
  act(() => $sessionStates.set({}))
  expect(titles()).toEqual(['fifth', 'fourth', 'question'])
})

it.each([false, true])(
  'lists a new project chat first when the project hears of it before recents (running: %s)',
  busy => {
    const project = 'p_work'
    const older = $sessions.get().map(row => ({ ...row, project_id: project }))
    const created = makeSessionInfo({
      id: 'new',
      title: 'new',
      source: 'desktop',
      profile: owner.profile,
      project_id: project,
      message_count: 1,
      started_at: now,
      last_active: now
    })
    $sessions.set(older)
    $sessionStates.set({})
    mergeBackendPortalProjects(owner, [{ id: project, name: 'Work', primary_path: '/work' }])
    $portalProjectExpanded.set({ [project]: true })
    setProjectChatExpansion(agentSidebarKey(owner), project, 10)
    setPortalProjectSessionsLoaded(owner, project, older, ids, ids.length)
    const { titles } = mount()

    act(() => {
      patchPortalProjectSessionRow(owner, created)
      $sessionStates.set({ new: { ...createClientSessionState('new'), busy } })
    })
    expect(titles()).toEqual(['new', ...ids])
    act(() => $sessions.set([created, ...older]))
    expect(titles()).toEqual(['new', ...ids])
  }
)

it('keeps a project question in place when a tool delta brings a paged chat into recents', async () => {
  const project = 'p_work'
  const [first, question, background] = $sessions
    .get()
    .filter(row => ['first', 'question', 'fifth'].includes(row.id))
    .map(row => ({ ...row, project_id: project }))
  $sessions.set([first])
  mergeBackendPortalProjects(owner, [{ id: project, name: 'Work', primary_path: '/work' }])
  $portalProjectExpanded.set({ [project]: true })
  setProjectChatExpansion(agentSidebarKey(owner), project, 10)
  setPortalProjectSessionsLoaded(owner, project, [first, question, background], ['first', 'question', 'fifth'], 3)
  const { container, titles } = mount()
  expect(titles()).toEqual(['first', 'question', 'fifth'])

  vi.mocked(getSession).mockResolvedValueOnce({ ...background, tool_call_count: 1, last_active: now + 1 })
  await act(async () => {
    expect((await refresh(['fifth'])).fallbackToFullRefresh).toBe(false)
  })
  expect($sessions.get()[0]).toMatchObject({ id: 'fifth', tool_call_count: 1 })
  const mark = container.querySelector('.portal-session-row[aria-current="page"] .portal-row-mark')
  expect(mark?.getAttribute('data-state')).toBe('needs-input')
  expect(titles()).toEqual(['first', 'question', 'fifth'])
  act(() => $sessionStates.set({ ...$sessionStates.get(), fifth: createClientSessionState('fifth') }))
  expect(titles()).toEqual(['fifth', 'first', 'question'])
})

it('lists a running chat another chat started first, not between recents and the older pages', () => {
  const project = 'p_work'
  const older = $sessions.get().map(row => ({ ...row, cwd: '/work', project_id: project }))
  // Filed by its folder alone, and its turn began without a send from this window.
  const spawned = makeSessionInfo({
    id: 'spawned',
    title: 'spawned',
    source: 'tui',
    profile: owner.profile,
    cwd: '/work',
    project_id: null,
    message_count: 1,
    started_at: now,
    last_active: now
  })
  const load = (rows: SessionInfo[]) =>
    setPortalProjectSessionsLoaded(
      owner,
      project,
      rows,
      rows.map(row => row.id),
      rows.length
    )
  const recents = older.slice(0, 2)
  $sessions.set(recents)
  $sessionStates.set({})
  mergeBackendPortalProjects(owner, [{ id: project, name: 'Work', primary_path: '/work' }])
  $portalProjectExpanded.set({ [project]: true })
  setProjectChatExpansion(agentSidebarKey(owner), project, 10)
  load(older)
  const { titles } = mount()
  expect(titles()).toEqual(ids)

  act(() => {
    load([spawned, ...older])
    $sessionStates.set({ spawned: { ...createClientSessionState('spawned'), busy: true } })
  })
  expect.soft(titles()).toEqual(['spawned', ...ids])
  act(() => $sessions.set([{ ...spawned, last_active: now + 1 }, ...recents]))
  expect(titles()).toEqual(['spawned', ...ids])
})

it.each(['start', 'delta'])(
  'raises a queued turn with either event first (%s), then ignores tool activity',
  async first => {
    const [, , question, , background] = $sessions.get()
    $sessions.set([question, background])
    const states = new Map([['fifth', createClientSessionState('fifth')]])
    const stream = renderMessageStream('fifth', { states })
    const send = (type: 'message.start' | 'message.complete', generation: number, admission: string) =>
      act(() => {
        stream.handleEvent({
          type,
          session_id: 'fifth',
          authority_epoch: 2,
          execution_generation: generation,
          admission_id: admission,
          replayed: admission === 'prior',
          payload: type === 'message.complete' ? { text: 'done' } : { turn_id: admission }
        })
        $sessionStates.set({ ...$sessionStates.get(), fifth: stream.state() })
      })
    const delta = async () => {
      vi.mocked(getSession).mockResolvedValueOnce({ ...background, message_count: 3, last_active: now + 1 })
      await act(async () => {
        expect((await refresh(['fifth'])).fallbackToFullRefresh).toBe(false)
      })
    }
    $sessionStates.set({ fifth: stream.state() })
    const { titles } = mount()
    send('message.start', 4, 'prior')
    expect(titles()).toEqual(['question', 'fifth'])
    send('message.complete', 4, 'prior')
    expect(titles()).toEqual(['question', 'fifth'])
    if (first === 'delta') {
      await delta()
    }
    send('message.start', 5, 'queued')
    expect(stream.state()).toMatchObject({ busy: true, turnLive: true, turnAdmissionId: 'queued' })
    if (first === 'start') {
      await delta()
    }
    expect($sessions.get()[0].id).toBe('fifth')
    expect(titles()).toEqual(['fifth', 'question'])

    act(() => touchSessionActivity('question', { at: now + 60 }))
    vi.mocked(getSession).mockResolvedValueOnce({ ...background, tool_call_count: 1, last_active: now + 90 })
    await act(async () => {
      await refresh(['fifth'])
    })
    expect(titles()).toEqual(['question', 'fifth'])
    send('message.complete', 5, 'queued')
    expect(titles()).toEqual(['fifth', 'question'])
  }
)

it('raises a messaging chat on direct send but not on subsequent tool writes', async () => {
  const [, , question, , older] = $sessions.get()
  const chat = { ...older, source: 'telegram' }
  $sessions.set([question])
  $messagingSessions.set([chat])
  $sessionStates.set({})
  $selectedStoredSessionId.set(chat.id)
  $activeSessionId.set(chat.id)
  const { titles } = mount()
  let prompt!: HarnessHandle
  render(
    <Harness
      activeSessionId={chat.id}
      onReady={handle => (prompt = handle)}
      refreshSessions={async () => {}}
      requestGateway={async () => ({}) as never}
      storedSessionId={chat.id}
    />
  )
  expect(titles()).toEqual(['question', 'fifth'])
  expect(await prompt.submitText('continue here')).toBe(true)
  expect(prompt.state().busy).toBe(true)
  act(() => $sessionStates.set({ fifth: prompt.state() }))
  expect.soft(titles()).toEqual(['fifth', 'question'])

  const frame = { session_id: chat.id, authority_epoch: 2, execution_generation: 1, admission_id: 'direct' }
  prompt.handleEvent({ ...frame, type: 'message.start', payload: { turn_id: 'direct' } })
  expect(prompt.state().turnLive).toBe(true)
  act(() => $sessionStates.set({ fifth: prompt.state() }))
  const persist = async (last_active: number, tool_call_count: number) => {
    vi.mocked(getSession).mockResolvedValueOnce({ ...chat, last_active, tool_call_count, message_count: 3 })
    await act(async () => {
      expect((await refresh([chat.id])).fallbackToFullRefresh).toBe(false)
    })
    expect($messagingSessions.get()[0]).toMatchObject({ last_active, tool_call_count })
  }
  await persist(now + 1, 0)
  expect.soft(titles()).toEqual(['fifth', 'question'])
  act(() => touchSessionActivity('question', { at: now + 60 }))
  await persist(now + 90, 1)
  expect(titles()).toEqual(['question', 'fifth'])
  prompt.handleEvent({ ...frame, type: 'message.complete', payload: { text: 'done' } })
  act(() => $sessionStates.set({ fifth: prompt.state() }))
  expect(titles()).toEqual(['fifth', 'question'])
})

it('ranks the first persisted send by the listed row, not the unlisted tab creation time', () => {
  const stub = makeSessionInfo({ id: 'tab', title: 'Draft', started_at: now - 120, last_active: now - 120 })
  $unlistedSessionOwnerRows.set([stub])
  const { titles } = mount()
  // An attachment without text skips the optimistic preview, so the tab is still unlisted at send.
  act(() => {
    touchSessionActivity('tab', { at: now })
    $sessionStates.set({ tab: { ...createClientSessionState('tab'), busy: true } })
  })
  expect(titles()).not.toContain('Draft')
  act(() => $sessions.set([{ ...stub, title: 'Attachment', message_count: 1, last_active: now }, ...$sessions.get()]))
  expect(titles()[0]).toBe('Attachment')
})

it('keeps a local runtime on its chat when compression announces an unknown tip before the list', () => {
  const [, , question, , background] = $sessions.get()
  $sessions.set([question, background])
  const running = { ...createClientSessionState('fifth'), turnLive: true, turnAdmissionId: 'one' }
  $sessionStates.set({ runtime: running })
  const { titles } = mount()
  const progress = { ...background, last_active: now + 1 }
  act(() => $sessions.set([progress, question]))
  expect(titles()).toEqual(['question', 'fifth'])

  act(() => $sessionStates.set({ runtime: { ...running, storedSessionId: 'tip' } }))
  expect.soft(titles()).toEqual(['question', 'fifth'])
  act(() => $sessions.set([{ ...progress, id: 'tip', _lineage_root_id: 'fifth' }, question]))
  expect(titles()).toEqual(['question', 'fifth'])
})

it.each(['runtime', 'row'])(
  'keeps a tied row in its gateway during compression (%s first) until a new admission',
  first => {
    const chats = ['a', 'b'].flatMap(connection_id => [
      makeSessionInfo({ connection_id, id: 'newer', title: `${connection_id} newer`, started_at: 20, last_active: 30 }),
      makeSessionInfo({ connection_id, id: 'root', title: `${connection_id} older`, started_at: 10, last_active: 30 })
    ])
    $sessions.set(chats)
    recordRuntimeSessionEventScope({ connectionId: 'a', session_id: 'runtime' })
    const running = { ...createClientSessionState('root'), turnLive: true, turnAdmissionId: 'one' }
    $sessionStates.set({ runtime: running })
    const { titles } = mount()
    const on = (machine: string) => titles().filter(title => title?.startsWith(machine))
    expect(on('a')).toEqual(['a newer', 'a older'])
    expect(on('b')).toEqual(['b newer', 'b older'])

    const tip = { ...running, storedSessionId: 'tip' }
    if (first === 'runtime') {
      act(() => $sessionStates.set({ runtime: tip }))
    }

    act(() =>
      $sessions.set(
        chats
          .map(row => (row.id === 'root' ? { ...row, id: 'tip', _lineage_root_id: 'root', last_active: 40 } : row))
          .toSorted((a, b) => b.last_active - a.last_active)
      )
    )
    expect.soft(on('a')).toEqual(['a newer', 'a older'])
    expect(on('b')).toEqual(['b older', 'b newer'])
    act(() => $sessionStates.set({ runtime: tip }))
    expect.soft(on('a')).toEqual(['a newer', 'a older'])
    act(() => $sessionStates.set({ runtime: { ...tip, turnAdmissionId: 'two' } }))
    expect(on('a')).toEqual(['a older', 'a newer'])
  }
)

it('keeps Pinned Updated order stable when a merged running row is cloned from Home preview', () => {
  const fourth = $sessions.get().find(row => row.id === 'fourth')!
  $pinnedSessionIds.set(['second', 'fourth'])
  $portalPinnedByActivity.set(true)
  setPortalNoProjectPreviewSessions(owner, [{ ...fourth, is_running: true }])

  const { container } = mount()
  const pinnedTitles = () =>
    [...container.querySelectorAll('[data-slot="pinned-section"] [data-slot="session-title"]')].map(
      el => el.textContent
    )

  expect(pinnedTitles()).toEqual(['second', 'fourth'])

  // A full refresh supplies `fourth` without `is_running` and a newer tool-write timestamp, so
  // `mergeSidebarCandidateRows` clones it to retain `is_running: true`.
  act(() => $sessions.set($sessions.get().map(row => (row.id === 'fourth' ? { ...row, last_active: now + 5 } : row))))
  expect(pinnedTitles()).toEqual(['second', 'fourth'])

  act(() => $sessionStates.set({ ...$sessionStates.get(), fourth: createClientSessionState('fourth') }))
  expect(pinnedTitles()).toEqual(['fourth', 'second'])
})

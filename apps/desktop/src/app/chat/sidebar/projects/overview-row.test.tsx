import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import type * as ProjectsStore from '@/store/projects'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'

import type * as Model from './model'
import { ProjectOverviewRow } from './overview-row'
import type { SidebarProjectTree } from './workspace-groups'

afterEach(cleanup)

const workspaceOpen = vi.hoisted(() => ({ value: false }))

const projectsStore = vi.hoisted(() => ({
  fetchProjectSessions:
    vi.fn<(id: string, options?: { supersedable?: boolean }) => Promise<null | SidebarProjectTree>>(),
  projectProfile: vi.fn<() => null | string>(() => 'default')
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      sidebar: {
        newSessionIn: (label: string) => `New session in ${label}`,
        projects: {
          enter: (label: string) => `Enter ${label}`,
          reorder: (label: string) => `Reorder ${label}`,
          toggle: (label: string, open: boolean) => `${open ? 'Show' : 'Hide'} ${label} sessions`,
          showAllCount: (count: number) => `Show all ${count} sessions`,
          autoDiscovered: 'Auto-discovered'
        },
        loading: 'Loading',
        loadOlder: 'Load older',
        showMoreIn: (count: number, label: string) => `Show ${count} more in ${label}`
      }
    }
  })
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  ...projectsStore
}))

// Keep the pure helpers real (they are the logic under test); stub only the
// persisted open/collapse hook and the in-memory fallback preview.
vi.mock('./model', async () => ({
  ...(await vi.importActual<typeof Model>('./model')),
  latestProjectSessions: () => [],
  useWorkspaceNodeOpen: () => [workspaceOpen.value, vi.fn()]
}))

// ProjectMenu (the kebab) has its own dedicated test file — stub it here so
// this file only exercises overview-row's own Tip usage (the disclosure
// toggle) plus the WorkspaceAddButton wiring. ProjectContextMenu (the row's
// right-click wrapper) is stubbed as a pass-through so the row still renders.
vi.mock('./project-menu', () => ({
  ProjectContextMenu: ({ children }: { children: ReactNode }) => children,
  ProjectMenu: () => null
}))

const project = { id: 'p1', label: 'Test D' } as unknown as SidebarProjectTree

const session = (id: string, updated: number): SessionInfo => ({ id, last_active: updated }) as unknown as SessionInfo

describe('ProjectOverviewRow', () => {
  afterEach(() => {
    workspaceOpen.value = false
    projectsStore.fetchProjectSessions.mockReset()
    projectsStore.projectProfile.mockReset().mockReturnValue('default')
  })

  it('does not render the disclosure toggle when there is nothing to preview', () => {
    render(<ProjectOverviewRow project={project} />)

    expect(screen.queryByRole('button', { name: 'Show Test D sessions' })).toBeNull()
  })

  // Group by → Projects previews only the 3 most-recent sessions per project;
  // sessions 4+ need a visible, in-place way to be reached (#112406).
  it('offers "Show all N sessions" past the preview cap and reveals the rest of the project inline', async () => {
    workspaceOpen.value = true
    const five = Array.from({ length: 5 }, (_, index) => session(`s${index + 1}`, 500 - index))
    const busy = { ...project, hasMore: false, sessionCount: 5 } as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: five }] }]
    } as unknown as SidebarProjectTree)

    render(
      <ProjectOverviewRow
        previewSessions={five.slice(0, 3)}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    expect(screen.getByTestId('rows').textContent).toBe('s1,s2,s3')

    fireEvent.click(screen.getByRole('button', { name: 'Show all 5 sessions' }))

    await waitFor(() => expect(screen.getByTestId('rows').textContent).toBe('s1,s2,s3,s4,s5'))
    expect(projectsStore.fetchProjectSessions).toHaveBeenCalledWith('p1', { supersedable: false })
    expect(screen.queryByRole('button', { name: 'Show all 5 sessions' })).toBeNull()
  })

  it('keeps sessions that fall out of the three-row preview after expansion', async () => {
    workspaceOpen.value = true
    const initial = [session('s5', 500), session('s6', 400), session('s7', 300)]
    const older = [session('s8', 200), session('s9', 100)]
    const busy = { ...project, hasMore: false, sessionCount: 5 } as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: [...initial, ...older] }] }]
    } as unknown as SidebarProjectTree)

    const row = (previewSessions: SessionInfo[], sessionCount: number) => (
      <ProjectOverviewRow
        previewSessions={previewSessions}
        project={{ ...busy, sessionCount }}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )
    // A live row can also be older than a row in the hydrated page.
    const live = [...initial, older[1]]
    const { rerender } = render(row(live, 5))
    expect(screen.getByTestId('rows').textContent).toBe('s5,s6,s7')
    expect(projectsStore.fetchProjectSessions).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Show all 5 sessions' }))

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Show all 5 sessions' })).toBeNull())
    const created = Array.from({ length: 4 }, (_, index) => session(`s${index + 1}`, 900 - index * 100))
    rerender(row([...created, ...live], 9))

    expect(screen.getByTestId('rows').textContent).toBe('s1,s2,s3,s4,s5,s6,s7,s8,s9')
    expect(projectsStore.fetchProjectSessions).toHaveBeenCalledTimes(1)
  })

  // A project with hundreds of chats hydrates them all, but the overview must
  // not mount every row at once: it reveals them a page at a time, with a
  // labeled row to the next page, until every session is on screen (#70421).
  it("keeps another gateway's chat with the same id after Show all, and lists each once", async () => {
    workspaceOpen.value = true
    const chat = (id: string, connection_id: string, updated: number, root?: string): SessionInfo => ({
      ...session(id, updated),
      _lineage_root_id: root,
      connection_id
    })
    const home = {
      hasMore: false,
      id: '__home__',
      isNoProject: true,
      label: 'Home',
      sessionCount: 3
    } as unknown as SidebarProjectTree

    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...home,
      repos: [{ groups: [{ sessions: [chat('trip', 'local', 20), chat('notes', 'local', 10)] }] }]
    } as unknown as SidebarProjectTree)

    render(
      <ProjectOverviewRow
        ownerKey={row => String(row.connection_id)}
        previewSessions={[chat('trip-2', 'local', 40, 'trip'), chat('trip', 'studio', 30)]}
        project={home}
        renderRows={rows => (
          <div data-testid="rows">{rows.map(row => `${row.connection_id}:${row.id}`).join(',')}</div>
        )}
      />
    )
    fireEvent.click(screen.getByRole('button', { name: 'Show all 3 sessions' }))

    await waitFor(() =>
      expect(screen.getByTestId('rows').textContent).toBe('local:trip-2,studio:trip,local:notes')
    )
  })

  it('pages a large hydrated project instead of mounting every session at once', async () => {
    workspaceOpen.value = true
    const all = Array.from({ length: 120 }, (_, index) => session(`s${index + 1}`, 1000 - index))
    const busy = { ...project, sessionCount: 120 } as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: all }] }]
    } as unknown as SidebarProjectTree)

    render(
      <ProjectOverviewRow
        previewSessions={all.slice(0, 3)}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    const shown = () => screen.getByTestId('rows').textContent?.split(',').length

    fireEvent.click(screen.getByText('Load older'))

    await waitFor(() => expect(shown()).toBe(50))
    fireEvent.click(screen.getByText('Show 50 more in Test D'))
    expect(shown()).toBe(100)
    fireEvent.click(screen.getByText('Show 20 more in Test D'))
    expect(shown()).toBe(120)
    expect(screen.queryByText(/Show .* more in Test D/)).toBeNull()
  })

  // #174526: "Show all 231 sessions" showed one page of them. The row names a
  // number only when the click shows that many.
  it.each([
    ['the whole project is on the first page', false, 20, 'Show all 20 sessions'],
    ['the project goes on past the first page', true, 231, 'Load older'],
    ['the gateway does not say', undefined, 20, 'Load older'],
    ['one click draws only a part', false, 60, 'Load older']
  ])('labels the first step by what it shows: %s', async (_name, hasMore, count, label) => {
    workspaceOpen.value = true
    const all = Array.from({ length: count }, (_, index) => session(`s${index + 1}`, 1000 - index))
    const busy = { ...project, hasMore, sessionCount: count } as SidebarProjectTree
    const page = hasMore ? all.slice(0, 25) : all
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: page }] }]
    } as unknown as SidebarProjectTree)

    render(
      <ProjectOverviewRow
        previewSessions={all.slice(0, 3)}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    const shown = () => screen.getByTestId('rows').textContent?.split(',').length
    expect(screen.getAllByText(/^(Show \d|Show all|Load)/).map(row => row.textContent)).toEqual([label])
    fireEvent.click(screen.getByText(label))
    await waitFor(() => expect(shown()).toBe(Math.min(50, page.length)))
    expect(label.startsWith('Load') || shown() === count).toBe(true)
    expect(projectsStore.fetchProjectSessions.mock.calls).toEqual([['p1', { supersedable: false }]])
  })

  // The hydrated lanes are the raw backend payload: pinned, filtered-out and
  // just-deleted sessions must go through the same exclusion the previews did,
  // and N must not promise rows the view hides.
  it('"Show all" runs the hydrated lanes through the tree exclusion and counts only what it will render', async () => {
    workspaceOpen.value = true
    const five = Array.from({ length: 5 }, (_, index) => session(`s${index + 1}`, 500 - index))
    const busy = { ...project, hasMore: false, sessionCount: 5 } as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: five }] }]
    } as unknown as SidebarProjectTree)
    // s2 is pinned (renders in Pinned), s5 was just deleted.
    const hidden = new Set(['s2', 's5'])

    render(
      <ProjectOverviewRow
        hiddenSessionCount={hidden.size}
        isSessionHidden={item => hidden.has(item.id)}
        previewSessions={[five[0], five[2]]}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: 'Show all 3 sessions' }))

    await waitFor(() => expect(screen.getByTestId('rows').textContent).toBe('s1,s3,s4'))
  })

  it('offers the "new session" add button on Home, which starts one with no folder', () => {
    const home = {
      id: '__no_project__',
      isNoProject: true,
      label: 'Home',
      path: null
    } as unknown as SidebarProjectTree

    const onNewSession = vi.fn()

    render(<ProjectOverviewRow onNewSession={onNewSession} project={home} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session in Home' }))

    expect(onNewSession).toHaveBeenCalledWith(null)
  })

  // #124808: a real project whose primary_path was never set (multi-folder /
  // path-less explicit project) still carries repo roots. Its trunk "+" must
  // anchor the new session at the first repo root, not pass the null wire
  // path through — null is the reserved Home/detached signal downstream, so
  // the click silently created a global detached session.
  it('anchors the trunk "+" at the first repo root when the project has no primary path', () => {
    const multi = {
      id: 'p_multi',
      label: 'Multi',
      path: null,
      repos: [{ id: 'r1', label: 'app', path: '/work/app', groups: [], sessionCount: 0 }],
      sessionCount: 0
    } as unknown as SidebarProjectTree

    const onNewSession = vi.fn()

    render(<ProjectOverviewRow onNewSession={onNewSession} project={multi} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session in Multi' }))

    expect(onNewSession).toHaveBeenCalledWith('/work/app')
  })
})

describe('expanded project archive lifecycle', () => {
  it('keeps committed archives hidden after prune and restores failed or undone archives', async () => {
    workspaceOpen.value = true
    const five = Array.from({ length: 5 }, (_, i) => session(`archive-${i}`, 500 - i))
    const busy = { ...project, hasMore: false, sessionCount: 5 } as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockResolvedValue({
      ...busy,
      repos: [{ groups: [{ sessions: five }] }]
    } as unknown as SidebarProjectTree)

    const renderProps = () => (
      <ProjectOverviewRow
        isSessionHidden={item => $removedSessionIds.get().has(item.id)}
        previewSessions={five.slice(0, 3)}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    const view = render(renderProps())
    fireEvent.click(screen.getByRole('button', { name: 'Show all 5 sessions' }))
    await waitFor(() => expect(screen.getByTestId('rows').textContent).toContain(five[4].id))
    act(() => tombstoneSessions([five[4].id]))
    view.rerender(renderProps())
    expect(screen.getByTestId('rows').textContent).not.toContain(five[4].id)
    act(() => untombstoneSessions([five[4].id]))
    view.rerender(renderProps())
    expect(screen.getByTestId('rows').textContent).toContain(five[4].id)
    act(() => tombstoneSessions([five[4].id]))
    act(() => $removedSessionIds.set(new Set())) // projects.tree acknowledged the archive
    view.rerender(renderProps())
    expect(screen.getByTestId('rows').textContent).not.toContain(five[4].id)
    act(() => untombstoneSessions([five[4].id]))
    expect(screen.getByTestId('rows').textContent).toContain(five[4].id)
  })
})

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { $sidebarShowAllSessions, setSidebarOrdering } from '@/store/layout'
import type * as ProjectsStore from '@/store/projects'
import { $sessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'

import type * as Model from './model'
import { ProjectOverviewRow } from './overview-row'
import type { SidebarProjectTree } from './workspace-groups'

afterEach(cleanup)

const workspaceOpen = vi.hoisted(() => ({ value: false }))

const projectsStore = vi.hoisted(() => ({
  fetchProjectSessions:
    vi.fn<
      (id: string, options?: { cursor?: string; limit?: number; supersedable?: boolean }) => Promise<null | SidebarProjectTree>
    >(),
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
        loadOlder: 'Load older',
        loading: 'Loading',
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
  it('offers the rest past the preview cap and reveals the rest of the project inline', async () => {
    workspaceOpen.value = true
    const five = Array.from({ length: 5 }, (_, index) => session(`s${index + 1}`, 500 - index))
    const busy = { ...project, sessionCount: 5 } as SidebarProjectTree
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

    fireEvent.click(screen.getByRole('button', { name: 'Load older' }))

    await waitFor(() => expect(screen.getByTestId('rows').textContent).toBe('s1,s2,s3,s4,s5'))
    expect(projectsStore.fetchProjectSessions).toHaveBeenCalledWith('p1', expect.objectContaining({ supersedable: false }))
    expect(screen.queryByRole('button', { name: /^(Show all|Load older)/ })).toBeNull()
  })

  it('keeps sessions that fall out of the three-row preview after expansion', async () => {
    workspaceOpen.value = true
    const initial = [session('s5', 500), session('s6', 400), session('s7', 300)]
    const older = [session('s8', 200), session('s9', 100)]
    const busy = { ...project, sessionCount: 5 } as SidebarProjectTree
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
    fireEvent.click(screen.getByText('Show 1 more in Test D'))
    fireEvent.click(screen.getByText('Load older'))

    await waitFor(() => expect(screen.queryByRole('button', { name: /^(Show all|Load older)/ })).toBeNull())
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
    const home = { id: '__home__', isNoProject: true, label: 'Home', sessionCount: 3 } as unknown as SidebarProjectTree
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
    fireEvent.click(screen.getByRole('button', { name: 'Load older' }))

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

    await waitFor(() => expect(shown()).toBe(53))
    fireEvent.click(screen.getByText('Show 50 more in Test D'))
    expect(shown()).toBe(103)
    fireEvent.click(screen.getByText('Show all 120 sessions'))
    expect(shown()).toBe(120)
    expect(screen.queryByText(/Show .*/)).toBeNull()
  })

  // #174526: "Show all 231 sessions" showed one page of 25, and the rest took a
  // dozen clicks, some of which showed nothing. A row names a number only when
  // one click shows that many, and every other click shows more chats.
  it.each([
    [231, 25],
    [231, 80],
    [40, 25]
  ])('shows what each click promises, for %i chats with %i at hand', async (count, atHand) => {
    workspaceOpen.value = true
    const pinned = new Set(['s2', 's30'])
    const all = Array.from({ length: count + pinned.size }, (_, index) => session(`s${index + 1}`, 10_000 - index))
    const busy = { ...project, repos: [], sessionCount: count } as unknown as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockImplementation(async (_id, options) => {
      const from = Number(options?.cursor ?? 0)
      const size = options?.limit ?? 25
      const hasMore = from + size < all.length

      return {
        ...busy,
        hasMore,
        nextCursor: hasMore ? String(from + size) : null,
        repos: [{ groups: [{ id: 'lane', sessions: all.slice(from, from + size) }], id: 'repo', sessionCount: count }]
      } as unknown as SidebarProjectTree
    })

    render(
      <ProjectOverviewRow
        isSessionHidden={item => pinned.has(item.id)}
        previewSessions={all.slice(0, atHand).filter(item => !pinned.has(item.id))}
        project={busy}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    const shown = () => screen.getByTestId('rows').textContent?.split(',').length ?? 0
    const offer = () => screen.queryByText(/^(Show|Load older)/)

    for (let button = offer(); button; button = offer()) {
      const text = button.textContent ?? ''
      const before = shown()
      const named = /^Show (\d+) more in/.exec(text)
      const all = /^Show all (\d+)/.exec(text)
      const expected = named ? before + Number(named[1]) : Number(all?.[1])
      fireEvent.click(button)
      await waitFor(() => (text === 'Load older' ? expect(shown()).toBeGreaterThan(before) : expect(shown()).toBe(expected)))
      await waitFor(() => expect(screen.queryByText('Loading')).toBeNull())
    }

    expect(shown()).toBe(count)
  })

  // A list that had been opened once went on loading pages whenever a filter
  // left it with fewer rows: the whole history, with no click.
  it.each([
    [false, 3],
    [true, 25]
  ])('loads and draws more only on a click (Show all sessions: %s)', async (showAll, first) => {
    workspaceOpen.value = true
    $sidebarShowAllSessions.set(showAll)
    const all = Array.from({ length: 2000 }, (_, index) => session(`s${index + 1}`, 10_000 - index))
    const unread = new Set(['s1', 's5', 's9', 's20'])
    const busy = { ...project, repos: [], sessionCount: all.length } as unknown as SidebarProjectTree
    projectsStore.fetchProjectSessions.mockImplementation(async (_id, options) => {
      const from = Number(options?.cursor ?? 0)
      const to = from + (options?.limit ?? 25)
      const repos = [{ groups: [{ id: 'lane', sessions: all.slice(from, to) }], id: 'repo', sessionCount: all.length }]

      return { ...busy, hasMore: to < all.length, nextCursor: String(to), repos } as unknown as SidebarProjectTree
    })

    const row = (isHidden: (item: SessionInfo) => boolean, tree = busy) => (
      <ProjectOverviewRow
        isSessionHidden={isHidden}
        previewSessions={all.slice(0, 25).filter(item => !isHidden(item))}
        project={tree}
        renderRows={items => <div data-testid="rows">{items.map(item => item.id).join(',')}</div>}
      />
    )

    const rows = () => screen.getByTestId('rows').textContent?.split(',').length
    const settle = () => act(() => new Promise(resolve => setTimeout(resolve, 30)))
    const requests = () => projectsStore.fetchProjectSessions.mock.calls.length
    const everything = () => false
    $sessions.set(all.slice(0, 60).map((item, index) => ({ ...item, input_tokens: index, output_tokens: 0, started_at: index })))
    const view = render(row(everything))

    try {
      await settle()
      expect([rows(), requests()]).toEqual([first, 0])

      // The chats at hand come first, without a request.
      if (!showAll) {
        fireEvent.click(screen.getByText('Show 22 more in Test D'))
        await settle()
        expect([rows(), requests()]).toEqual([25, 0])

        // A new chat pushes one out of the preview: the opened list stays open.
        view.rerender(row(everything, { ...busy, sessionCount: all.length + 1 }))
        expect([rows(), requests()]).toEqual([25, 0])
        view.rerender(row(everything))
      }

      for (const click of [1, 2]) {
        fireEvent.click(screen.getByText('Load older'))
        await settle()
        expect([rows(), requests()]).toEqual([25 + 50 * click, click])

        view.rerender(row(item => !unread.has(item.id)))
        await settle()
        expect([rows(), requests()]).toEqual([4, click])

        view.rerender(row(everything))
        await settle()
        expect([rows(), requests()]).toEqual([25 + 50 * click, click])

        act(() => setSidebarOrdering(click === 1 ? 'tokens' : 'created'))
        view.rerender(row(everything, { ...busy }))
        await settle()
        expect([rows(), requests()]).toEqual([25 + 50 * click, click])
      }

      // A click while the filter is on is one page too, and is not counted twice after it.
      view.rerender(row(item => !unread.has(item.id)))
      fireEvent.click(screen.getByText('Load older'))
      await settle()
      expect([rows(), requests()]).toEqual([4, 3])
      view.rerender(row(everything))
      await settle()
      expect([rows(), requests()]).toEqual([125, 3])
    } finally {
      $sidebarShowAllSessions.set(false)
      setSidebarOrdering('updated')
      $sessions.set([])
    }
  })

  // The hydrated lanes are the raw backend payload: pinned, filtered-out and
  // just-deleted sessions must go through the same exclusion the previews did.
  it('runs the hydrated lanes through the tree exclusion', async () => {
    workspaceOpen.value = true
    const five = Array.from({ length: 5 }, (_, index) => session(`s${index + 1}`, 500 - index))
    const busy = { ...project, sessionCount: 5 } as SidebarProjectTree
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

    fireEvent.click(screen.getByRole('button', { name: 'Load older' }))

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
    const busy = { ...project, sessionCount: 5 } as SidebarProjectTree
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
    fireEvent.click(screen.getByRole('button', { name: 'Load older' }))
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

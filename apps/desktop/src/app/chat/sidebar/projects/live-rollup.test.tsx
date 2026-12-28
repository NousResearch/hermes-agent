import { act, cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import type * as ProjectsStore from '@/store/projects'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

import { ProjectLiveRollup } from './live-rollup'
import type * as Model from './model'
import { ProjectOverviewRow } from './overview-row'
import type { SidebarProjectTree } from './workspace-groups'

afterEach(cleanup)

const workspaceOpen = vi.hoisted(() => ({ value: false }))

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
        row: {
          needsInput: 'Needs input',
          rollupNeedsYou: (count: number) => `${count} needs you`,
          rollupRunning: (count: number) => `${count} running`,
          rollupWorking: (count: number) => `${count} working`,
          sessionRunning: 'Running'
        },
        showMoreIn: (count: number, label: string) => `Show ${count} more in ${label}`
      }
    }
  })
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  fetchProjectSessions: vi.fn(),
  projectProfile: () => 'default'
}))

vi.mock('./model', async () => ({
  ...(await vi.importActual<typeof Model>('./model')),
  latestProjectSessions: () => [],
  useWorkspaceNodeOpen: () => [workspaceOpen.value, vi.fn()]
}))

vi.mock('./project-menu', () => ({
  ProjectContextMenu: ({ children }: { children: ReactNode }) => children,
  ProjectMenu: () => null
}))

const row = (id: string, updated: number): SessionInfo => ({ id, updated_at: updated }) as unknown as SessionInfo

const projectWith = (ids: string[], preview: SessionInfo[]): SidebarProjectTree =>
  ({
    id: 'p1',
    label: 'Test D',
    repos: [],
    previewSessions: preview,
    sessionCount: ids.length,
    sessionIds: ids
  }) as unknown as SidebarProjectTree

const rollup = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-slot="collapsed-live-rollup"]')

describe('ProjectLiveRollup', () => {
  beforeEach(() => clearAllSessionStates())
  afterEach(() => clearAllSessionStates())

  it('shows a count of running and waiting chats while collapsed and disappears when open', () => {
    publishSessionState('rt-running', { ...createClientSessionState('s-running'), busy: true })
    publishSessionState('rt-waiting', {
      ...createClientSessionState('s-waiting'),
      busy: true,
      needsInput: true
    })

    const ids = ['s-running', 's-waiting', 's-idle']
    const collapsed = render(<ProjectLiveRollup ids={ids} open={false} />)

    expect(rollup(collapsed.container)?.textContent).toBe('1 needs you · 1 working')
    expect(rollup(collapsed.container)?.dataset.state).toBe('needs-input')
    collapsed.unmount()

    const opened = render(<ProjectLiveRollup ids={ids} open />)
    expect(rollup(opened.container)).toBeNull()
  })

  it('renders nothing when every chat in the project is settled', () => {
    const { container } = render(<ProjectLiveRollup ids={['s-idle']} open={false} />)

    expect(rollup(container)).toBeNull()
  })

  it('reacts to a turn starting and finishing', () => {
    const ids = ['s-live']
    const { container } = render(<ProjectLiveRollup ids={ids} open={false} />)

    expect(rollup(container)).toBeNull()

    act(() => publishSessionState('rt-live', { ...createClientSessionState('s-live'), busy: true }))
    expect(rollup(container)?.textContent).toBe('1 working')

    act(() => publishSessionState('rt-live', { ...createClientSessionState('s-live'), busy: false }))
    expect(rollup(container)).toBeNull()
  })
})

describe('ProjectOverviewRow live roll-up', () => {
  beforeEach(() => {
    workspaceOpen.value = false
    clearAllSessionStates()
  })

  afterEach(() => {
    workspaceOpen.value = false
    clearAllSessionStates()
  })

  it('surfaces a running chat on the collapsed project header and drops it once expanded', () => {
    publishSessionState('rt-p', { ...createClientSessionState('s1'), busy: true })

    const project = projectWith(['s1', 's2'], [row('s1', 500), row('s2', 400)])
    const collapsed = render(<ProjectOverviewRow previewSessions={[row('s1', 500), row('s2', 400)]} project={project} />)

    expect(rollup(collapsed.container)?.textContent).toBe('1 working')
    collapsed.unmount()

    workspaceOpen.value = true
    const opened = render(<ProjectOverviewRow previewSessions={[row('s1', 500), row('s2', 400)]} project={project} />)

    expect(rollup(opened.container)).toBeNull()
  })

  it('counts a running chat that sits outside the 3-row preview (sessionIds from the backend tree)', () => {
    publishSessionState('rt-old', { ...createClientSessionState('s-old'), busy: true })

    const project = projectWith(['s1', 's2', 's3', 's-old'], [row('s1', 500), row('s2', 400), row('s3', 300)])

    const { container } = render(
      <ProjectOverviewRow
        previewSessions={[row('s1', 500), row('s2', 400), row('s3', 300)]}
        project={project}
        renderRows={items => <div>{items.map(item => item.id).join(',')}</div>}
      />
    )

    expect(rollup(container)?.textContent).toBe('1 working')
  })

  it('leaves out hidden chats (pinned or filtered away) from the count', () => {
    publishSessionState('rt-hidden', { ...createClientSessionState('s-hidden'), busy: true })
    publishSessionState('rt-shown', { ...createClientSessionState('s-shown'), busy: true })

    const project = projectWith(['s-hidden', 's-shown'], [row('s-hidden', 500), row('s-shown', 400)])
    const hidden = new Set(['s-hidden'])

    const { container } = render(
      <ProjectOverviewRow
        isSessionHidden={item => hidden.has(item.id)}
        previewSessions={[row('s-hidden', 500), row('s-shown', 400)]}
        project={project}
      />
    )

    expect(rollup(container)?.textContent).toBe('1 working')
    expect(screen.queryByText('2 working')).toBeNull()
  })
})

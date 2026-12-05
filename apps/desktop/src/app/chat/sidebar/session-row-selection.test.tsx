import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'

import { $sidebarRowSelection, EMPTY_ROW_SELECTION, sidebarRowKey } from './selection'
import { SidebarSessionRow } from './session-row'

afterEach(cleanup)

// Renders several REAL rows inside a fake sidebar scope and drives actual
// clicks through them, so the wiring between the gesture resolver and the
// selection module (visible-order ranges, toggles, plain-click reset) is
// covered end to end. The pure range/toggle math lives in selection.test.ts.

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      common: { cancel: 'Cancel', close: 'Close', delete: 'Delete', save: 'Save' },
      assistant: {
        thread: {
          today: (time: string) => `Today, ${time}`,
          yesterday: (time: string) => `Yesterday, ${time}`
        }
      },
      sidebar: {
        messageCount: (count: number) => `${count} messages`,
        toolCallCount: (count: number) => `${count} tool calls`,
        projects: {
          menuAppearance: 'Appearance',
          moveFailed: 'Could not move session',
          moveNoProjects: 'No other projects',
          movedTo: (name: string) => `Moved to ${name}`,
          moveToProject: 'Move to project',
          noColor: 'No color'
        },
        row: {
          ageMin: 'm',
          ageNow: 'now',
          archive: 'Archive',
          backgroundRunning: 'Running in background',
          branchFrom: 'Branch from here',
          copyId: 'Copy ID',
          copyIdFailed: 'Failed to copy ID',
          deleteDesc: (title: string) => `Delete ${title}?`,
          deleteTitle: 'Delete session?',
          deleting: 'Deleting…',
          deleted: 'Session deleted',
          export: 'Export',
          finishedUnread: 'Finished',
          handoffOrigin: (platform: string) => `Started on ${platform}`,
          hideTabBar: 'Hide tab bar',
          messageCount: (count: number) => `${count} messages`,
          needsInput: 'Needs input',
          pin: 'Pin',
          rename: 'Rename',
          renameDesc: 'Leave empty to clear.',
          renameFailed: 'Rename failed',
          renameTitle: 'Rename session',
          renamed: 'Renamed',
          sessionActions: 'Session actions',
          sessionRunning: 'Running',
          unpin: 'Unpin',
          untitledPlaceholder: 'Untitled',
          waitingForAnswer: 'Waiting for answer'
        }
      },
      zones: { closeAll: 'Close all', closeOthers: 'Close others', closeToRight: 'Close to the right' }
    }
  })
}))
vi.mock('@/app/chat/profile-tag', () => ({ ProfileTag: () => null }))
vi.mock('@/app/chat/session-drag', () => ({ startSessionDrag: vi.fn() }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))
vi.mock('@/lib/session-source', () => ({
  handoffOriginSource: () => null,
  sessionSourceLabel: () => ''
}))
vi.mock('@/lib/session-export', () => ({ exportSession: vi.fn() }))
vi.mock('@/lib/time', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  coarseElapsed: () => ({ unit: 'minute' as const, value: 5 })
}))
vi.mock('@/lib/profile-color', () => ({ PROFILE_SWATCHES: [] }))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGateway: vi.fn(() => null)
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  moveSessionToProject: vi.fn(),
  projectIdForCwd: vi.fn(() => null),
  projectRootCwd: vi.fn(() => '')
}))
vi.mock('@/store/session-states', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return { ...actual, openSessionTile: vi.fn() }
})
vi.mock('./use-profile-prewarm', () => ({
  useProfilePrewarm: () => ({ cancelPrewarm: vi.fn(), notePointerMove: vi.fn(), startPrewarm: vi.fn() })
}))

const makeSession = (id: string, title: string): SessionInfo =>
  ({
    cwd: '/tmp/project',
    handoff_platform: null,
    handoff_state: null,
    id,
    last_active: 0,
    message_count: 1,
    profile: 'p',
    started_at: 0,
    title
  }) as unknown as SessionInfo

const one = makeSession('s1', 'One')
const two = makeSession('s2', 'Two')
const three = makeSession('s3', 'Three')
// Rendered OUTSIDE the scope (another sidebar zone): never in a range.
const outsider = makeSession('s9', 'Outsider')

const rowProps = {
  isPinned: false,
  isSelected: false,
  onArchive: vi.fn(),
  onDelete: vi.fn(),
  onPin: vi.fn(),
  onToggleUnread: vi.fn(),
  unread: false
}

const selectedKeys = () => [...$sidebarRowSelection.get().selected].sort()

const rowClass = (session: SessionInfo) =>
  window.document.querySelector(`[data-session-row="${sidebarRowKey(session)}"]`)?.className ?? ''

function renderScope(onResume = vi.fn()) {
  render(
    <>
      <div data-sidebar-selection-scope="">
        <SidebarSessionRow onResume={onResume} session={one} {...rowProps} />
        <SidebarSessionRow onResume={onResume} session={two} {...rowProps} />
        <SidebarSessionRow onResume={onResume} session={three} {...rowProps} />
      </div>
      <div>
        <SidebarSessionRow onResume={onResume} session={outsider} {...rowProps} />
      </div>
    </>
  )

  return onResume
}

describe('sidebar row multi-selection wiring', () => {
  beforeEach(() => {
    $sidebarRowSelection.set(EMPTY_ROW_SELECTION)
  })

  it('a plain click resumes and resets the selection to just that row', () => {
    $sidebarRowSelection.set({ anchor: 'p::s1', selected: new Set(['p::s1', 'p::s2']) })
    const onResume = renderScope()

    fireEvent.click(screen.getByText('Two'))

    expect(onResume).toHaveBeenCalledTimes(1)
    expect(selectedKeys()).toEqual(['p::s2'])
  })

  it('shift+click extends the range over the rendered order, both directions', () => {
    const onResume = renderScope()

    fireEvent.click(screen.getByText('One'))
    fireEvent.click(screen.getByText('Three'), { shiftKey: true })

    expect(selectedKeys()).toEqual(['p::s1', 'p::s2', 'p::s3'])
    expect(onResume).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByText('Two'))
    fireEvent.click(screen.getByText('One'), { shiftKey: true })

    expect(selectedKeys()).toEqual(['p::s1', 'p::s2'])
  })

  it('⌘+click toggles rows in and out without resuming', () => {
    const onResume = renderScope()

    fireEvent.click(screen.getByText('One'))
    fireEvent.click(screen.getByText('Three'), { metaKey: true })
    expect(selectedKeys()).toEqual(['p::s1', 'p::s3'])

    fireEvent.click(screen.getByText('One'), { metaKey: true })
    expect(selectedKeys()).toEqual(['p::s3'])
    expect(onResume).toHaveBeenCalledTimes(1)
  })

  it('marks selected rows with the selection band and leaves others plain', () => {
    renderScope()

    fireEvent.click(screen.getByText('One'))
    fireEvent.click(screen.getByText('Two'), { shiftKey: true })

    expect(rowClass(one)).toContain('bg-(--ui-row-selected-background)')
    expect(rowClass(two)).toContain('bg-(--ui-row-selected-background)')
    expect(rowClass(three)).not.toContain('bg-(--ui-row-selected-background)')
  })

  it('ranges stay inside the sidebar scope: rows outside it are never selected', () => {
    renderScope()

    fireEvent.click(screen.getByText('One'))
    fireEvent.click(screen.getByText('Three'), { shiftKey: true })

    expect(selectedKeys()).not.toContain('p::s9')
  })
})

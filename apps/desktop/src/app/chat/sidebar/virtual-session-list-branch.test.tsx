import { act, cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import type { SidebarListRow } from '@/lib/session-date-groups'
import { $sidebarCollapsedBranches } from '@/store/layout'

import { VirtualSessionList } from './virtual-session-list'

const { captured } = vi.hoisted(() => ({ captured: [] as Array<Record<string, unknown>> }))

vi.mock('@tanstack/react-virtual', () => ({
  useVirtualizer: (options: { count: number }) => ({
    getTotalSize: () => options.count * 30,
    getVirtualItems: () =>
      Array.from({ length: options.count }, (_, index) => ({ index, key: index, size: 30, start: index * 30 })),
    measure: () => undefined,
    measureElement: () => undefined
  })
}))

vi.mock('./chrome', () => ({ SidebarDateDivider: () => null }))
vi.mock('./session-row', () => ({
  SidebarSessionRow: (props: Record<string, unknown>) => {
    captured.push(props)

    return null
  }
}))
vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { sidebar: { dateDivider: {} } } }) }))

const session = (id: string) =>
  ({ archived: false, id, last_active: 0, profile: 'default', started_at: 0 }) as unknown as SessionInfo

const rows = [
  {
    entry: { branch: { count: 1, key: 'default::parent', open: true }, session: session('parent') },
    kind: 'session'
  },
  { entry: { branchStem: '└─ ', session: session('child') }, kind: 'session' }
] as SidebarListRow[]

const defaultProps = {
  activeSessionId: null,
  onArchiveSession: () => undefined,
  onDeleteSession: () => undefined,
  onResumeSession: () => undefined,
  onTogglePin: () => undefined,
  onToggleUnread: () => undefined,
  pinned: false,
  rows,
  sortable: false
}

describe('VirtualSessionList branch toggle', () => {
  afterEach(() => {
    cleanup()
    captured.length = 0
    $sidebarCollapsedBranches.set([])
  })

  it('forwards the parent branch count and folds its subtree (#146838 parity)', () => {
    $sidebarCollapsedBranches.set([])

    render(<VirtualSessionList {...defaultProps} />)

    const parent = captured.find(props => (props.session as SessionInfo).id === 'parent')
    const child = captured.find(props => (props.session as SessionInfo).id === 'child')

    expect(parent?.branchCount).toBe(1)
    expect(parent?.branchOpen).toBe(true)
    expect(typeof parent?.onToggleBranch).toBe('function')
    expect(child?.branchCount).toBeUndefined()

    act(() => (parent?.onToggleBranch as () => void)())

    expect($sidebarCollapsedBranches.get()).toEqual(['default::parent'])
  })
})

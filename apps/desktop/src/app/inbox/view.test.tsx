// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { markAllInboxRead, markInboxItemRead, refreshInbox, requestGatewayForAgent } = vi.hoisted(() => ({
  markAllInboxRead: vi.fn(),
  markInboxItemRead: vi.fn(),
  refreshInbox: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/inbox', async () => {
  const { atom } = await import('nanostores')
  const { InboxItem } = {} as { InboxItem: never }

  return {
    $inboxItems: atom([]),
    $inboxLoaded: atom(true),
    $inboxLoadError: atom(false),
    markAllInboxRead,
    markInboxItemRead,
    refreshInbox
  }
})
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/profile', async () => {
  const { atom } = await import('nanostores')

  return { $activeGatewayProfile: atom('default') }
})
vi.mock('@/store/session', () => ({ forgetSessionOwnerHintsForSession: vi.fn(), requestSessionResume: vi.fn() }))
vi.mock('../cron/open-cron-run', () => ({ openCronRun: vi.fn() }))
vi.mock('../hooks/use-refresh-hotkey', () => ({ useRefreshHotkey: vi.fn() }))
vi.mock('../open-session', () => ({ openSession: vi.fn() }))

import { $inboxItems, type InboxItem } from '@/store/inbox'

import { InboxView } from './index'

// The live profile's Inbox shape: two jobs, one of them filing many results.
const item = (id: string, job: string, name: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_800_000_000,
  job_id: job,
  job_name: name,
  preview: `result ${id}`,
  running: false,
  session_id: id,
  unread: false,
  ...over
})

const live = [
  item('r1', '31042a235a96', 'Ребрейн: проверка сдач студентов', { unread: true }),
  item('r2', '31042a235a96', 'Ребрейн: проверка сдач студентов'),
  item('a1', '4078dd7ccd55', 'AI Lab: дневная дельта arXiv + TG', { unread: true }),
  item('r3', '31042a235a96', 'Ребрейн: проверка сдач студентов', { unread: true })
]

function mount() {
  return render(
    <MemoryRouter>
      <InboxView />
    </MemoryRouter>
  )
}

// `ResponsiveTabs` renders the wide TextTab row AND the narrow dropdown, so a tab exists twice;
// the wide row comes first and is the one a desktop user clicks.
const tab = (name: RegExp) => screen.getAllByRole('button', { name })[0]

beforeEach(() => {
  markAllInboxRead.mockReset()
  markInboxItemRead.mockReset()
  refreshInbox.mockReset()
  requestGatewayForAgent.mockReset()
  $inboxItems.set(live)
})

afterEach(cleanup)

describe('Inbox folders', () => {
  it('offers one tab per job, each carrying its own unread count', () => {
    mount()

    const rebrand = tab(/Ребрейн/)

    expect(rebrand.textContent).toContain('2')
    expect(tab(/AI Lab/).textContent).toContain('1')
  })

  it('narrows the list to the chosen folder and restores it on the All tab', () => {
    mount()

    // One row per result, plus the folder tab that carries the job's name.
    const rows = () => screen.getAllByText('Ребрейн: проверка сдач студентов').filter(node => node.closest('li'))

    expect(rows()).toHaveLength(3)

    fireEvent.click(tab(/AI Lab/))
    expect(screen.getAllByText('AI Lab: дневная дельта arXiv + TG').filter(node => node.closest('li'))).toHaveLength(1)
    expect(rows()).toHaveLength(0)

    fireEvent.click(tab(/Inbox/))
    expect(rows()).toHaveLength(3)
  })

  it('marks the open folder read — the job id, not the whole Inbox', async () => {
    markAllInboxRead.mockResolvedValue(undefined)
    mount()

    fireEvent.click(tab(/AI Lab/))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Mark all read' }))
    })

    expect(markAllInboxRead).toHaveBeenCalledWith('4078dd7ccd55')
  })

  it('marks the whole Inbox read from the All tab', async () => {
    markAllInboxRead.mockResolvedValue(undefined)
    mount()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Mark all read' }))
    })

    expect(markAllInboxRead).toHaveBeenCalledWith(undefined)
  })

  it('hides the bulk action when the open folder has nothing unread', () => {
    $inboxItems.set([item('r1', 'job-1', 'Quiet job')])
    mount()

    expect(screen.queryByRole('button', { name: 'Mark all read' })).toBeNull()
  })
})

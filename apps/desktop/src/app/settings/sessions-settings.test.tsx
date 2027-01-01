// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deleteSession, setSessionArchived } from '@/hermes'
import { en } from '@/i18n/en'
import { rememberArchivedSession, resetArchiveUndoHistory, takeLastArchivedSession } from '@/store/archive-undo'
import { notifySessionsChanged } from '@/store/live-sync'
import { $messagingSessions, $sessions, setMessagingSessions, setSessions } from '@/store/session'
import { readSidebarSnapshot, saveSidebarSnapshot, sidebarSnapshotScopeKey } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

import { SessionsSettings } from './sessions-settings'
import { settingsPagesCopy } from './settings-pages-copy'

vi.mock('@/i18n', () => ({
  isBundledLocale: (locale: string) => locale === 'en',
  useI18n: () => ({ locale: 'en', t: en })
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn().mockResolvedValue({ ok: true }),
  getHermesConfigRecord: vi.fn().mockResolvedValue({ config: {} }),
  setSessionArchived: vi.fn().mockResolvedValue(undefined)
}))

// The settings page loads its archived list through the paginating store helper,
// which reads the sessions API module directly — mock that seam, not the barrel.
const listEveryArchivedSession = vi.hoisted(() => vi.fn())

vi.mock('@/store/sidebar-archive', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listEveryArchivedSession
}))

vi.mock('@/store/confirm', () => ({ confirm: vi.fn().mockResolvedValue(true) }))

const selectDesktopPaths = vi.hoisted(() => vi.fn())

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  selectDesktopPaths
}))

const archivedMatrixSession = {
  archived: true,
  ended_at: null,
  id: 'matrix-1',
  input_tokens: 0,
  is_active: false,
  last_active: 1,
  message_count: 2,
  model: null,
  output_tokens: 0,
  preview: null,
  source: 'matrix',
  started_at: 1,
  title: 'archived room',
  tool_call_count: 0
} as SessionInfo

beforeEach(() => {
  setSessions([])
  setMessagingSessions([])
  listEveryArchivedSession.mockReset().mockResolvedValue([archivedMatrixSession])
})

afterEach(() => {
  cleanup()
  resetArchiveUndoHistory()
})

describe('SessionsSettings unarchive', () => {
  it('restores a messaging-source session into $messagingSessions, not $sessions', async () => {
    render(<SessionsSettings />)
    fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
    const button = await screen.findByRole('button', { name: en.settings.sessions.unarchive })

    await act(async () => fireEvent.click(button))

    await waitFor(() => expect(setSessionArchived).toHaveBeenCalledWith('matrix-1', false, undefined))
    expect($messagingSessions.get().map(session => session.id)).toEqual(['matrix-1'])
    expect($messagingSessions.get()[0]?.archived).toBe(false)
    expect($sessions.get()).toEqual([])
  })

  it('routes archived restore for a remote-only profile to its owning connectionId, not local', async () => {
    listEveryArchivedSession.mockResolvedValue([
      {
        ...archivedMatrixSession,
        connection_id: 'remote-b',
        id: 'remote-archived-1',
        profile: 'agent-a',
        source: 'desktop',
        title: 'Remote archived chat'
      }
    ])

    render(<SessionsSettings />)
    fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
    const button = await screen.findByRole('button', { name: en.settings.sessions.unarchive })

    await act(async () => fireEvent.click(button))

    await waitFor(() =>
      expect(setSessionArchived).toHaveBeenCalledWith('remote-archived-1', false, {
        connectionId: 'remote-b',
        profile: 'agent-a'
      })
    )
  })

  it('removes only the restored owner copy when two gateways share an archived session id', async () => {
    listEveryArchivedSession.mockResolvedValue([
      {
        ...archivedMatrixSession,
        connection_id: 'local',
        id: 'shared-arch-1',
        profile: 'default',
        source: 'desktop',
        title: 'Local archived copy'
      },
      {
        ...archivedMatrixSession,
        connection_id: 'remote-b',
        id: 'shared-arch-1',
        profile: 'agent-a',
        source: 'desktop',
        title: 'Remote archived copy'
      }
    ])

    for (const connectionId of ['local', 'remote-b']) {
      const profile = connectionId === 'local' ? 'default' : 'agent-a'
      const row = { ...archivedMatrixSession, connection_id: connectionId, id: 'shared-arch-1', profile }

      rememberArchivedSession({ row, sessionId: row.id })
    }

    render(<SessionsSettings />)
    fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
    const buttons = await screen.findAllByRole('button', { name: en.settings.sessions.unarchive })
    expect(buttons).toHaveLength(2)

    await act(async () => fireEvent.click(buttons[1]!))

    await waitFor(() =>
      expect(setSessionArchived).toHaveBeenCalledWith('shared-arch-1', false, {
        connectionId: 'remote-b',
        profile: 'agent-a'
      })
    )
    expect(screen.queryByText('Remote archived copy')).toBeNull()
    expect(screen.getByText('Local archived copy')).toBeTruthy()
    expect(takeLastArchivedSession()?.row?.connection_id).toBe('local')
    expect(takeLastArchivedSession()).toBeUndefined()
  })
})

it('takes a chat it deletes for good out of the saved page of its agent, and keeps it when the delete fails', async () => {
  const chat = { ...archivedMatrixSession, id: 'old-chat', profile: 'work', source: 'desktop' }
  const page = sidebarSnapshotScopeKey('local', 'work')
  const saved = () => readSidebarSnapshot(page)?.map(session => session.id)
  saveSidebarSnapshot(page, [{ ...chat, archived: false }, { ...chat, archived: false, id: 'kept-chat' }])
  listEveryArchivedSession.mockResolvedValue([chat])
  render(<SessionsSettings />)
  fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
  const button = await screen.findByRole('button', { name: en.settings.sessions.deletePermanently })

  vi.mocked(deleteSession).mockRejectedValueOnce(new Error('offline'))
  await act(async () => fireEvent.click(button))
  expect(saved()).toEqual(['old-chat', 'kept-chat'])

  await act(async () => fireEvent.click(button))
  expect(deleteSession).toHaveBeenCalledTimes(2)
  expect(saved()).toEqual(['kept-chat'])
})

describe('SessionsSettings archive load', () => {
  it('reads the archive only when View archive opens it, and keeps the page up meanwhile', async () => {
    let resolveRows: (rows: SessionInfo[]) => void = () => undefined
    listEveryArchivedSession.mockReset().mockReturnValue(new Promise(resolve => (resolveRows = resolve)))
    const copy = settingsPagesCopy('en').archiveChats

    render(<SessionsSettings />)
    const view = await screen.findByRole('button', { name: copy.view })

    expect(listEveryArchivedSession).not.toHaveBeenCalled()

    fireEvent.click(view)

    expect(listEveryArchivedSession).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: copy.hide })).toBeTruthy()

    await act(async () => resolveRows([archivedMatrixSession]))

    expect(await screen.findByText('archived room')).toBeTruthy()
    expect(listEveryArchivedSession).toHaveBeenCalledTimes(1)
  })

  it('keeps a read that Hide interrupted, so the next View shows its rows without reading again', async () => {
    let resolveRows: (rows: SessionInfo[]) => void = () => undefined
    listEveryArchivedSession.mockReset().mockReturnValue(new Promise(resolve => (resolveRows = resolve)))
    const copy = settingsPagesCopy('en').archiveChats

    render(<SessionsSettings />)
    fireEvent.click(await screen.findByRole('button', { name: copy.view }))
    fireEvent.click(screen.getByRole('button', { name: copy.hide }))

    await act(async () => resolveRows([archivedMatrixSession]))
    fireEvent.click(screen.getByRole('button', { name: copy.view }))

    expect(await screen.findByText('archived room')).toBeTruthy()
    expect(listEveryArchivedSession).toHaveBeenCalledTimes(1)
  })
})

describe('SessionsSettings archive deep link', () => {
  it('opens the archive once for a link to a chat it does not list, then lets Hide close it', async () => {
    render(
      <MemoryRouter initialEntries={['/settings?tab=sessions&session=not-archived']}>
        <SessionsSettings />
      </MemoryRouter>
    )
    const copy = settingsPagesCopy('en').archiveChats

    fireEvent.click(await screen.findByRole('button', { name: copy.hide }))

    expect(await screen.findByRole('button', { name: copy.view })).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.settings.sessions.unarchive })).toBeNull()
  })
})

describe('Archive & retention refresh', () => {
  it.each([
    ['returning to the window', () => window.dispatchEvent(new Event('focus'))],
    ['a gateway session change', notifySessionsChanged]
  ] as const)('updates the open archive after an external prune on %s', async (_label, refresh) => {
    render(
      <MemoryRouter>
        <SessionsSettings subpage="archived" />
      </MemoryRouter>
    )
    fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
    await screen.findByText('archived room')

    listEveryArchivedSession.mockResolvedValue([])
    vi.useFakeTimers()

    try {
      await act(async () => {
        refresh()
        await vi.runOnlyPendingTimersAsync()
      })
    } finally {
      vi.useRealTimers()
    }

    await screen.findByText(en.settings.sessions.emptyArchivedTitle)
    expect(screen.queryByText('archived room')).toBeNull()
  })

  it('defers refreshes while the archive is hidden and reads once on reopening', async () => {
    const copy = settingsPagesCopy('en').archiveChats
    render(<SessionsSettings />)
    fireEvent.click(await screen.findByRole('button', { name: copy.view }))
    await screen.findByText('archived room')
    fireEvent.click(screen.getByRole('button', { name: copy.hide }))
    listEveryArchivedSession.mockResolvedValue([])
    vi.useFakeTimers()

    try {
      await act(async () => {
        notifySessionsChanged()
        await vi.runOnlyPendingTimersAsync()
      })
    } finally {
      vi.useRealTimers()
    }

    expect(listEveryArchivedSession).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: copy.view }))
    await screen.findByText(en.settings.sessions.emptyArchivedTitle)
    expect(listEveryArchivedSession).toHaveBeenCalledTimes(2)
  })

  it('keeps a restored session out of an older archive read', async () => {
    render(
      <MemoryRouter>
        <SessionsSettings subpage="archived" />
      </MemoryRouter>
    )
    fireEvent.click(await screen.findByRole('button', { name: settingsPagesCopy('en').archiveChats.view }))
    const restore = await screen.findByRole('button', { name: en.settings.sessions.unarchive })
    const inFlight = Promise.withResolvers<SessionInfo[]>()
    listEveryArchivedSession.mockReturnValueOnce(inFlight.promise).mockResolvedValue([])

    fireEvent.focus(window)
    await waitFor(() => expect(listEveryArchivedSession).toHaveBeenCalledTimes(2))
    await act(async () => fireEvent.click(restore))
    await screen.findByText(en.settings.sessions.emptyArchivedTitle)
    await act(async () => inFlight.resolve([archivedMatrixSession]))

    expect(screen.queryByText('archived room')).toBeNull()
  })
})

describe('SessionsSettings default directory in a browser tab', () => {
  afterEach(() => {
    delete document.documentElement.dataset.hermesDesktopHost
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('picks through the server folder browser instead of the native dialog', async () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'

    const settings = {
      getDefaultProjectDir: vi.fn().mockResolvedValue({ defaultLabel: 'Server workspace', dir: null, resolvedCwd: '' }),
      pickDefaultProjectDir: vi.fn().mockResolvedValue({ canceled: true, dir: null }),
      setDefaultProjectDir: vi.fn(async (dir: null | string) => ({ dir }))
    }

    Object.assign(window, { hermesDesktop: { settings } })
    selectDesktopPaths.mockReset().mockResolvedValue(['/srv/work'])

    render(<SessionsSettings subpage="default-directory" />)
    const button = await screen.findByRole('button', { name: en.common.choose })

    await act(async () => fireEvent.click(button))

    await waitFor(() => expect(settings.setDefaultProjectDir).toHaveBeenCalledWith('/srv/work'))
    expect(selectDesktopPaths).toHaveBeenCalledWith(expect.objectContaining({ directories: true }))
    expect(settings.pickDefaultProjectDir).not.toHaveBeenCalled()
  })
})

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, type Mock, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const { confirmMock, rpc } = vi.hoisted(() => ({
  confirmMock: vi.fn(),
  rpc: vi.fn()
}))

vi.mock('@/store/confirm', () => ({ confirm: confirmMock }))
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  requestGatewayForAgent: rpc
}))

import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { StorageCleanup } from './storage-cleanup'
import { StorageSection } from './storage-section'

// Connecting makes unrelated stores call the API too.
const counts = (api: Mock): unknown[] => api.mock.calls.map(([call]) => call).filter(call => call.path === '/api/sessions/prune')

const getConnectionConfig = vi.fn(async () => ({ mode: 'local' }))

beforeEach((): void => {
  getConnectionConfig.mockReset().mockResolvedValue({ mode: 'local' })
  $connection.set({ mode: 'local' } as HermesConnection)
})

afterEach((): void => {
  cleanup()
  vi.unstubAllGlobals()
  confirmMock.mockReset()
  rpc.mockReset()
  $connection.set(null)
})

it('deletes only what the dry run previewed, through the owner, after confirmation', async (): Promise<void> => {
  const api = vi.fn().mockResolvedValue({
    matched: 3,
    skipped_open: 1,
    oldest_last_active: 1_700_000_000,
    newest_last_active: 1_710_000_000
  })

  vi.stubGlobal('hermesDesktop', { api, getConnectionConfig })
  rpc.mockResolvedValue({ deleted: 3 })
  const onFreed = vi.fn()

  render(
    <I18nProvider>
      <StorageCleanup onFreed={onFreed} />
    </I18nProvider>
  )

  await waitFor((): void => expect(screen.getByText(/3 ended chats unused for 90 days/)).toBeTruthy())
  // The preview is a read-only dry run with the CLI's default window.
  expect(counts(api)[0]).toMatchObject({
    path: '/api/sessions/prune',
    method: 'POST',
    body: { older_than_days: 90, dry_run: true }
  })

  // Declining the confirmation deletes nothing.
  confirmMock.mockResolvedValueOnce(false)
  fireEvent.click(screen.getByRole('button', { name: /Delete/ }))
  await waitFor((): void => expect(confirmMock).toHaveBeenCalledTimes(1))
  expect(rpc).not.toHaveBeenCalled()

  confirmMock.mockResolvedValueOnce(true)
  fireEvent.click(screen.getByRole('button', { name: /Delete/ }))
  await waitFor((): void => expect(onFreed).toHaveBeenCalledTimes(1))
  expect(confirmMock.mock.calls[1][0]).toMatchObject({ destructive: true, title: expect.stringContaining('3') })
  // The live owner deletes (a second writer under the gateway is refused), with the same filters.
  expect(rpc.mock.calls[0].slice(2, 4)).toEqual([
    'session.prune',
    { filters: { older_than_days: 90, archived: false } }
  ])
})

const PREVIEW = { matched: 3, skipped_open: 0, oldest_last_active: 1_700_000_000, newest_last_active: 1_710_000_000 }

it.each(['remote', 'ssh', 'cloud', 'unknown'])(
  'neither counts nor deletes for a profile whose own backend is %s, though the window is local',
  async (mode): Promise<void> => {
    const api = vi.fn().mockResolvedValue(PREVIEW)

    const elsewhere = (): unknown =>
      mode === 'unknown'
        ? getConnectionConfig.mockRejectedValue(new Error('unavailable'))
        : getConnectionConfig.mockResolvedValue({ mode })

    vi.stubGlobal('hermesDesktop', { api, getConnectionConfig })
    elsewhere()

    const card = (
      <I18nProvider>
        <StorageCleanup onFreed={vi.fn()} />
      </I18nProvider>
    )

    const first = render(card)
    await waitFor((): void => expect(getConnectionConfig).toHaveBeenCalled())
    await act(async (): Promise<void> => undefined)
    expect(screen.queryByRole('button', { name: /Delete/ })).toBeNull()
    expect(counts(api)).toEqual([])
    first.unmount()

    // Pointed elsewhere while the confirmation was open: nothing is deleted.
    getConnectionConfig.mockReset().mockResolvedValue({ mode: 'local' })
    render(card)
    await screen.findByText(/3 ended chats/)
    confirmMock.mockImplementationOnce(async () => {
      elsewhere()

      return true
    })
    fireEvent.click(screen.getByRole('button', { name: /Delete/ }))
    await waitFor((): void => expect(screen.queryByRole('button', { name: /Delete/ })).toBeNull())
    expect(rpc).not.toHaveBeenCalled()
  }
)

it('a delete that ends after the user opened a folder refreshes that folder and never runs twice', async (): Promise<void> => {
  let finish: (value: { deleted: number }) => void = (): void => undefined
  rpc.mockImplementation(() => new Promise(resolve => (finish = resolve)))
  confirmMock.mockResolvedValue(true)

  const summary = vi.fn(async (trail: string[]) => ({
    root: '/test/home',
    totalBytes: 1,
    entries: [{ name: trail.length ? 'chat.json' : 'sessions', bytes: 1, kind: trail.length ? 'file' : 'dir' }],
    truncated: false
  }))

  vi.stubGlobal('hermesDesktop', {
    api: vi.fn().mockResolvedValue(PREVIEW),
    getConnectionConfig,
    storage: { reveal: vi.fn(), summary }
  })
  render(
    <I18nProvider>
      <StorageSection />
    </I18nProvider>
  )

  await screen.findByText(/3 ended chats/)
  fireEvent.click(screen.getByRole('button', { name: /Delete/ }))
  await waitFor((): void => expect(rpc).toHaveBeenCalledTimes(1))

  fireEvent.click(screen.getByText('sessions'))
  await screen.findByText('chat.json')
  fireEvent.click(screen.getByRole('button', { name: 'Back' }))
  expect((await screen.findByRole<HTMLButtonElement>('button', { name: /Delete/ })).disabled).toBe(true)

  fireEvent.click(screen.getByText('sessions'))
  await screen.findByText('chat.json')
  await act(async (): Promise<void> => finish({ deleted: 3 }))
  await waitFor((): void => expect(summary).toHaveBeenLastCalledWith(['sessions']))
  expect(screen.getByText('chat.json')).toBeTruthy()
})

// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopUpdateStatus } from '@/global'
import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'
import {
  $updateApply,
  $updateOverlayOpen,
  $updateStatus,
  applyEverythingUpdate,
  openUpdateOverlayFor,
  resetUpdateApplyState,
  startActiveUpdate
} from '@/store/updates'

import { UpdatesOverlay } from './updates-overlay'

const getUpdateActiveWork = vi.fn()
const openSession = vi.fn()
const apply = vi.fn()
const check = vi.fn()

vi.mock('@/app/open-session', () => ({ openSession: (...args: unknown[]) => openSession(...args) }))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getUpdateActiveWork: (...args: unknown[]) => getUpdateActiveWork(...args)
}))
vi.mock('@/lib/update-notes', () => ({
  fetchUpdateNoteItems: vi.fn().mockResolvedValue([]),
  updateNotesSource: () => null,
  updateNotesUrl: () => null,
  updateReleaseTag: () => null
}))

const chat = {
  elapsed_s: 65,
  kind: 'chat',
  profile: 'default',
  session_id: 'local-abc',
  title: 'Long report',
  waiting_for_user: true
}

const stageUpdate = (mechanism: DesktopUpdateStatus['mechanism']): void => {
  const status: DesktopUpdateStatus = {
    behind: 0,
    fetchedAt: Date.now(),
    mechanism,
    preparedVersion: '26.1226.20.5946',
    supported: true,
    updateAvailable: true
  }

  check.mockResolvedValue(status)
  $updateStatus.set(status)
}

const renderOverlay = () =>
  render(
    <I18nProvider>
      <UpdatesOverlay />
    </I18nProvider>
  )

const restart = () => screen.getByRole('button', { name: 'Restart to update' })

describe('a Windows app update while Hermes is working', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    apply.mockResolvedValue({ handedOff: true, ok: true })
    window.hermesDesktop = { updates: { apply, check } } as unknown as typeof window.hermesDesktop
    resetUpdateApplyState('client')
    stageUpdate('app-installer')
    getUpdateActiveWork.mockResolvedValue({ active_work: [chat], count: 1 })
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(false)
    $updateOverlayOpen.set(false)
    resetUpdateApplyState('client')
    $updateStatus.set(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it.each([false, true] as const)('names the work and says Hermes stays closed until it ends (portal=%s)', async portal => {
    $shellChoice.set(portal)
    openUpdateOverlayFor('client')
    renderOverlay()

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    expect(screen.getByText('Long report')).toBeTruthy()
    expect(screen.getByText('Needs your answer')).toBeTruthy()
    expect(screen.getByText(/Hermes closes while this finishes.*10 minutes.*still running after that is stopped/)).toBeTruthy()
    expect(getUpdateActiveWork).toHaveBeenCalledWith(
      { connectionId: 'local', profile: null },
      expect.objectContaining({ passive: true })
    )

    fireEvent.click(restart())
    await waitFor(() => expect(apply).toHaveBeenCalledTimes(1))
  })

  it('stops a Restart to update that skips the dialog, once', async () => {
    renderOverlay()
    startActiveUpdate('client')

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    expect(apply).not.toHaveBeenCalled()
    expect($updateApply.get().applying).toBe(false)

    fireEvent.click(restart())
    await waitFor(() => expect(apply).toHaveBeenCalledTimes(1))
  })

  it('shows the work again the next time, instead of counting an earlier look as seen', async () => {
    openUpdateOverlayFor('client')
    renderOverlay()
    await screen.findByText('1 active task is running')
    fireEvent.click(screen.getByRole('button', { name: 'Maybe later' }))
    await waitFor(() => expect(screen.queryByText('1 active task is running')).toBeNull())

    startActiveUpdate('client')

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    expect(apply).not.toHaveBeenCalled()
  })

  it('stops an update of everything at the same notice', async () => {
    renderOverlay()
    void applyEverythingUpdate()

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    expect(apply).not.toHaveBeenCalled()
  })

  it.each([
    ['nothing is running', () => getUpdateActiveWork.mockResolvedValue({ active_work: [], count: 0 })],
    ['the gateway cannot answer', () => getUpdateActiveWork.mockRejectedValue(new Error('no gateway'))]
  ])('installs straight away when %s', async (_case, arrange) => {
    arrange()
    renderOverlay()
    startActiveUpdate('client')

    await waitFor(() => expect(apply).toHaveBeenCalledTimes(1))
  })

  it.each(['electron-updater', 'microsoft-store'] as const)('leaves %s updates alone', async mechanism => {
    stageUpdate(mechanism)
    renderOverlay()
    startActiveUpdate('client')

    await waitFor(() => expect(apply).toHaveBeenCalledTimes(1))
    expect(getUpdateActiveWork).not.toHaveBeenCalled()
  })
})

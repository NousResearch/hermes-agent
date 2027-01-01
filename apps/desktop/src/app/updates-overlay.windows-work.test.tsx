// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopUpdateStatus } from '@/global'
import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'
import {
  $updateApply,
  $updateOverlayOpen,
  $updateStatus,
  applyEverythingUpdate,
  resetUpdateApplyState,
  setUpdateOverlayOpen,
  startActiveUpdate
} from '@/store/updates'
import { stubMenuDomApis } from '@/test/jsdom'

import { UpdatesOverlay } from './updates-overlay'

const apply = vi.fn()
const check = vi.fn()

vi.mock('@/lib/update-notes', () => ({
  fetchUpdateNotes: vi.fn().mockResolvedValue({ items: [], missing: false }),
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

const status: DesktopUpdateStatus = {
  behind: 0,
  fetchedAt: Date.now(),
  mechanism: 'app-installer',
  preparedVersion: '26.1226.20.5946',
  supported: true,
  updateAvailable: true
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
    stubMenuDomApis()
    check.mockResolvedValue(status)
    // As Electron answers: stopped for the work until the user confirms.
    apply.mockImplementation(async (opts?: { confirmActiveWork?: boolean }) =>
      opts?.confirmActiveWork ? { handedOff: true, ok: true } : { activeWork: [chat], error: 'active-work', ok: false }
    )
    window.hermesDesktop = { updates: { apply, check } } as unknown as typeof window.hermesDesktop
    resetUpdateApplyState('client')
    $updateStatus.set(status)
    renderOverlay()
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(false)
    $updateOverlayOpen.set(false)
    resetUpdateApplyState('client')
    $updateStatus.set(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it.each([false, true] as const)(
    'names the work, says what happens to it, and installs on the next press (portal=%s)',
    async portal => {
      $shellChoice.set(portal)
      startActiveUpdate('client')

      expect(await screen.findByText('1 active task is running')).toBeTruthy()
      expect(screen.getByText('Long report')).toBeTruthy()
      expect(screen.getByText('Needs your answer')).toBeTruthy()
      expect(
        screen.getByText(/Hermes closes while this finishes.*10 minutes.*still running after that is stopped/)
      ).toBeTruthy()
      expect($updateApply.get().applying).toBe(false)

      fireEvent.click(restart())
      await waitFor(() => expect($updateApply.get().applying).toBe(true))
      expect(apply.mock.calls).toEqual([[{}], [{ confirmActiveWork: true }]])
    }
  )

  it.each([false, true] as const)(
    'keeps a short window able to scroll, and brings the work into view (portal=%s)',
    async portal => {
      const scrolled = vi.spyOn(Element.prototype, 'scrollIntoView')
      $shellChoice.set(portal)
      act(() => setUpdateOverlayOpen(true))

      const body = (await screen.findByRole('dialog')).querySelector('[data-dialog-body]')
      expect(body?.className).toContain('overflow-y-auto')
      expect(body?.className).not.toContain('overflow-hidden')
      expect(scrolled).not.toHaveBeenCalled()

      fireEvent.click(restart())
      const heading = await screen.findByText('1 active task is running')
      expect(scrolled.mock.contexts.some(el => (el as Element).contains(heading))).toBe(true)
    }
  )

  it.each([false, true] as const)(
    'does not take the second click of a double-click as the answer (portal=%s)',
    async portal => {
      $shellChoice.set(portal)
      startActiveUpdate('client')
      await screen.findByText('1 active task is running')

      fireEvent.click(restart(), { detail: 2 })
      expect(apply.mock.calls).toEqual([[{}]])

      fireEvent.click(restart(), { detail: 1 })
      expect(apply.mock.calls).toEqual([[{}], [{ confirmActiveWork: true }]])
    }
  )

  it('asks again when the dialog is opened later, as other work may be running by then', async () => {
    startActiveUpdate('client')
    await screen.findByText('1 active task is running')
    fireEvent.click(screen.getByRole('button', { name: 'Maybe later' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    act(() => setUpdateOverlayOpen(true))
    fireEvent.click(await screen.findByRole('button', { name: 'Restart to update' }))

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    expect(apply.mock.calls).toEqual([[{}], [{}]])
  })

  it('still offers the install when a later check failed', async () => {
    startActiveUpdate('client')
    await screen.findByText('1 active task is running')

    act(() =>
      $updateStatus.set({ error: 'check-failed', fetchedAt: Date.now(), mechanism: 'app-installer', supported: true })
    )

    expect(screen.getByText('Long report')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Update now' }))
    await waitFor(() => expect(apply).toHaveBeenLastCalledWith({ confirmActiveWork: true }))
  })

  it.each([
    ['answers', () => undefined],
    ['fails', () => check.mockResolvedValue({ error: 'check-failed', fetchedAt: Date.now(), supported: true })]
  ])('asks when everything is updated and the live check %s', async (_case, arrange) => {
    arrange()
    void applyEverythingUpdate()

    expect(await screen.findByText('1 active task is running')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /^(Restart to update|Update now)$/ }))
    await waitFor(() => expect(apply).toHaveBeenLastCalledWith({ confirmActiveWork: true }))
  })

  it.each([false, true] as const)(
    'offers to stop the work only where the update can, and asks before it does (portal=%s)',
    async portal => {
      $shellChoice.set(portal)
      apply.mockImplementation(async (opts?: { confirmActiveWork?: boolean }) =>
        opts?.confirmActiveWork
          ? { handedOff: true, ok: true }
          : { activeWork: [chat], canStopActiveWork: true, error: 'active-work', ok: false }
      )
      $updateStatus.set({ ...status, mechanism: 'posix-handoff', preparedVersion: undefined })
      startActiveUpdate('client')

      expect(await screen.findByText(/usually for up to 30 minutes.*send your message again/)).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Update when idle' })).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Stop active work & update now' }))
      expect(apply.mock.calls).toEqual([[{}]])
      expect(screen.getByText(/stops everything Hermes is running on this computer/)).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Stop & update now' }))
      await waitFor(() => expect($updateApply.get().applying).toBe(true))
      expect(apply.mock.calls).toEqual([[{}], [{ confirmActiveWork: true, stopActiveWork: true }]])
    }
  )

  it('offers only the wait for a source update that cannot stop the work', async () => {
    apply.mockResolvedValue({ activeWork: [chat], canStopActiveWork: false, error: 'active-work', ok: false })
    $updateStatus.set({ ...status, mechanism: 'posix-handoff', preparedVersion: undefined })
    startActiveUpdate('client')

    expect(await screen.findByText(/usually for up to 30 minutes, then updates and reopens\.$/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Update when idle' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Stop active work & update now' })).toBeNull()
  })

  it('does not offer to stop the work for a Windows app update', async () => {
    startActiveUpdate('client')
    await screen.findByText('1 active task is running')
    expect(screen.queryByRole('button', { name: 'Stop active work & update now' })).toBeNull()
  })
})

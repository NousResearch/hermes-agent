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
  resetUpdateApplyState,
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

const chat = { elapsed_s: 65, kind: 'chat', profile: 'default', session_id: 'local-abc', title: 'Long report' }

const status: DesktopUpdateStatus = {
  behind: 3,
  fetchedAt: Date.now(),
  mechanism: 'posix-handoff',
  supported: true,
  updateAvailable: true
}

const button = (name: string) => screen.getByRole('button', { name })

describe.each([false, true] as const)('a macOS or Linux app update while Hermes is working (portal=%s)', portal => {
  let running: unknown[]

  beforeEach(async () => {
    vi.clearAllMocks()
    stubMenuDomApis()
    running = [chat]
    check.mockResolvedValue(status)
    // As Electron answers: stopped for the work until the user decides.
    apply.mockImplementation(async (opts?: { confirmActiveWork?: boolean }) =>
      running.length === 0 || opts?.confirmActiveWork
        ? { handedOff: true, ok: true }
        : { activeWork: running, error: 'active-work', mechanism: 'posix-handoff', ok: false }
    )
    window.hermesDesktop = { updates: { apply, check } } as unknown as typeof window.hermesDesktop
    resetUpdateApplyState('client')
    $updateStatus.set(status)
    $shellChoice.set(portal)
    render(
      <I18nProvider>
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(false)
    $updateOverlayOpen.set(false)
    resetUpdateApplyState('client')
    $updateStatus.set(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('names the work and waits for it on "Update when idle"', async () => {
    startActiveUpdate('client')

    expect(await screen.findByText('Long report')).toBeTruthy()
    expect(screen.getByText('Active chat · 1m')).toBeTruthy()
    expect(screen.getByText(/Hermes closes and lets this finish first.*30 minutes/)).toBeTruthy()

    fireEvent.click(button('Update when idle'))
    await waitFor(() => expect($updateApply.get().applying).toBe(true))
    expect(apply.mock.calls).toEqual([[{}], [{ confirmActiveWork: true }]])
  })

  it('stops the work only after saying what is lost', async () => {
    startActiveUpdate('client')
    await screen.findByText('Long report')

    const scrolled = vi.spyOn(Element.prototype, 'scrollIntoView')
    fireEvent.click(button('Stop active work & update now'))
    expect(scrolled.mock.contexts.some(el => (el as Element).contains(button('Stop & update now')))).toBe(true)
    expect(screen.getByText(/cut off and not repeated.*only if delegation\.auto_resume is on/)).toBeTruthy()
    expect(apply).toHaveBeenCalledTimes(1)

    fireEvent.click(button('Stop & update now'))
    await waitFor(() => expect($updateApply.get().applying).toBe(true))
    expect(apply.mock.calls).toEqual([[{}], [{ confirmActiveWork: true, stopActiveWork: true }]])
  })

  it('leaves everything as it was on "Maybe later"', async () => {
    startActiveUpdate('client')
    await screen.findByText('Long report')

    fireEvent.click(button('Maybe later'))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(apply.mock.calls).toEqual([[{}]])
    expect($updateApply.get().applying).toBe(false)
    expect($updateStatus.get()).toEqual(status)
  })

  it('asks nothing on an idle device', async () => {
    running = []
    startActiveUpdate('client')

    await waitFor(() => expect($updateApply.get().applying).toBe(true))
    expect(apply.mock.calls).toEqual([[{}]])
    expect(screen.queryByText('Update when idle')).toBeNull()
  })
})

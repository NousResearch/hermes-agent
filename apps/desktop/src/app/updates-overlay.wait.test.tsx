// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $updateApply,
  $updateOverlayOpen,
  $updateOverlayTarget,
  resetUpdateApplyState
} from '@/store/updates'

import { UpdatesOverlay } from './updates-overlay'

const openSessionMock = vi.fn()
const updateHermesMock = vi.fn()
const getActionStatusMock = vi.fn()
const getUpdateActiveWorkMock = vi.fn()
const cancelHermesUpdateMock = vi.fn()
const checkHermesUpdateMock = vi.fn()

vi.mock('@/app/open-session', () => ({
  openSession: (...args: unknown[]) => openSessionMock(...args)
}))

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    cancelHermesUpdate: (...args: unknown[]) => cancelHermesUpdateMock(...args),
    checkHermesUpdate: (...args: unknown[]) => checkHermesUpdateMock(...args),
    getActionStatus: (...args: unknown[]) => getActionStatusMock(...args),
    getUpdateActiveWork: (...args: unknown[]) => getUpdateActiveWorkMock(...args),
    updateHermes: (...args: unknown[]) => updateHermesMock(...args)
  }
})

vi.mock('@/lib/update-notes', () => ({
  fetchUpdateNoteItems: vi.fn().mockResolvedValue([]),
  updateNotesSource: () => null,
  updateNotesUrl: () => null,
  updateReleaseTag: () => null
}))

function renderOverlay() {
  return render(
    <I18nProvider>
      <UpdatesOverlay />
    </I18nProvider>
  )
}

describe('UpdatesOverlay backend active-work wait UX (HADESK-425)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $connection.set({
      baseUrl: 'http://remote:8443',
      connectionId: 'remote-1',
      isFullscreen: false,
      logs: [],
      mode: 'remote',
      nativeOverlayWidth: 0,
      profile: 'default',
      token: 'tok',
      windowButtonPosition: { x: 0, y: 0 },
      wsUrl: 'ws://remote:8443/api/ws'
    })
    $updateOverlayTarget.set('backend')
    $updateOverlayOpen.set(true)
    resetUpdateApplyState()
    resetBackendUpdateWait()
    getUpdateActiveWorkMock.mockResolvedValue({ active_work: [], count: 0 })
    $backendUpdateStatus.set({
      behind: 3,
      commits: [{ at: 1, author: 'alice', sha: 'abcdef1', summary: 'fix: sample' }],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    })
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(false)
    resetUpdateApplyState()
    resetBackendUpdateWait()
    $updateOverlayOpen.set(false)
  })

  it.each([false, true] as const)(
    'shows pre-flight active tasks and Update when idle (portal=%s)',
    async portal => {
      $shellChoice.set(portal)
      getUpdateActiveWorkMock.mockResolvedValue({
        active_work: [
          {
            current_tool: 'process_manage',
            elapsed_s: 1500,
            kind: 'chat',
            profile: 'hermes-contributor',
            session_id: 'local-abc',
            title: 'Long PR verification',
            waiting_for_user: true
          }
        ],
        count: 1
      })

      renderOverlay()

      expect(await screen.findByText('1 active task is running')).toBeTruthy()
      expect(screen.getByText('Long PR verification')).toBeTruthy()
      expect(screen.getByText('Needs your answer')).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Update when idle' })).toBeTruthy()

      // Clicking "Stop active work & update now" requires explicit confirmation first.
      fireEvent.click(screen.getByRole('button', { name: 'Stop active work & update now' }))
      expect(screen.getByText('Stop active work and update now?')).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Stop & update now' })).toBeTruthy()
      expect(screen.getByTestId('backend-update-active-work')).toBeTruthy()
      expect(screen.getByTestId('backend-update-force-confirm')).toBeTruthy()
    }
  )

  it.each([false, true] as const)(
    'renders waiting view with Open chat, Continue in background, Cancel, and Force (portal=%s)',
    portal => {
      $shellChoice.set(portal)
      $backendUpdateApply.set({
        applying: true,
        command: null,
        error: null,
        log: [],
        message: 'Waiting for active work…',
        percent: null,
        stage: 'pull'
      })
      $backendUpdateWait.set({
        actionId: 'a1',
        activeWork: [
          {
            current_tool: 'terminal',
            elapsed_s: 3120,
            kind: 'chat',
            profile: 'dev',
            session_id: 'local-blocked',
            title: 'Deploy approval check',
            waiting_for_user: true
          }
        ],
        cancelError: null,
        cancelling: false,
        canCancel: true,
        forcing: false,
        owner: { connectionId: 'conn-A', profile: 'dev' },
        ownerMode: 'remote',
        preflightError: null,
        preflightInstallPending: false,
        preflightLoading: false,
        preflightOwner: null,
        preflightOwnerMode: null,
        preflightWork: [],
        waitRemainingS: 1554,
        waitingForIdle: true
      })

      // Ambient connection moved to remote-1, while the waiting update is owned by conn-A.
      renderOverlay()

      expect(screen.getByText('Waiting for active work to finish')).toBeTruthy()
      expect(screen.getByText('Waiting window: 25m left')).toBeTruthy()
      expect(screen.getByText('Deploy approval check')).toBeTruthy()
      expect(screen.getByText('Needs your answer')).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Cancel update' })).toBeTruthy()

      // Clicking Open chat closes the modal and navigates directly to the owning connection (conn-A).
      fireEvent.click(screen.getByRole('button', { name: 'Open chat' }))
      expect($updateOverlayOpen.get()).toBe(false)
      expect(openSessionMock).toHaveBeenCalledWith(
        'local-blocked',
        expect.any(Function),
        'in-place',
        expect.objectContaining({
          ownerRoute: expect.objectContaining({ connectionId: 'conn-A', mode: 'remote', profile: 'dev' }),
          workspaceMode: 'sessions'
        })
      )
    }
  )

  it('keeps the update running when clicking Continue in background and hides Cancel past pause', () => {
    $backendUpdateApply.set({
      applying: true,
      command: null,
      error: null,
      log: [],
      message: 'Waiting…',
      percent: null,
      stage: 'pull'
    })
    $backendUpdateWait.set({
      actionId: 'a2',
      activeWork: [{ kind: 'cron', title: 'Nightly sync' }],
      cancelError: null,
      cancelling: false,
      canCancel: false,
      forcing: false,
      owner: null,
      ownerMode: null,
      preflightError: null,
      preflightInstallPending: false,
      preflightLoading: false,
      preflightOwner: null,
      preflightOwnerMode: null,
      preflightWork: [],
      waitRemainingS: null,
      waitingForIdle: true
    })

    renderOverlay()

    expect(screen.queryByRole('button', { name: 'Cancel update' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Continue in background' }))
    expect($updateOverlayOpen.get()).toBe(false)
    expect($backendUpdateApply.get().applying).toBe(true)
  })

  it.each([false, true] as const)(
    'disables primary install button while backend pre-flight active work is loading (portal=%s)',
    portal => {
      $shellChoice.set(portal)
      getUpdateActiveWorkMock.mockReturnValue(new Promise(() => {}))
      $backendUpdateWait.set({
        actionId: null,
        activeWork: [],
        cancelError: null,
        cancelling: false,
        canCancel: false,
        forcing: false,
        owner: null,
        ownerMode: null,
        preflightError: null,
        preflightInstallPending: false,
        preflightLoading: true,
        preflightOwner: null,
        preflightOwnerMode: null,
        preflightWork: [],
        waitingForIdle: false,
        waitRemainingS: null
      })

      renderOverlay()

      const installBtn = screen.getByRole('button', { name: 'Update now' }) as HTMLButtonElement
      expect(installBtn.disabled).toBe(true)
    }
  )

  it('skips busy current backend when remote Command Palette updates a client-only update', async () => {
    const applyClientMock = vi.fn().mockResolvedValue({ ok: true, handedOff: true })
    const checkClientMock = vi.fn().mockResolvedValue({
      behind: 2,
      branch: 'main',
      commits: [{ at: 1, author: 'alice', sha: 'cccc111', summary: 'fix: client' }],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      updates: {
        ...prevDesktop?.updates,
        apply: applyClientMock,
        check: checkClientMock
      }
    } as typeof window.hermesDesktop

    const { $updateStatus, requestActiveUpdate } = await import('@/store/updates')
    $connection.set({ connectionId: 'remote-1', mode: 'remote' } as never)
    $backendUpdateStatus.set({
      behind: 0,
      branch: 'main',
      commits: [],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: false
    })
    $updateStatus.set({
      behind: 2,
      branch: 'main',
      commits: [{ at: 1, author: 'alice', sha: 'cccc111', summary: 'fix: client' }],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    })
    getUpdateActiveWorkMock.mockResolvedValue({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-busy', title: 'Active task' }],
      count: 1
    })

    try {
      renderOverlay()
      requestActiveUpdate()

      await vi.waitFor(() => expect(applyClientMock).toHaveBeenCalledTimes(1))
      expect(updateHermesMock).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('shows busy confirmation independently when remote status has behind: null and waits for user confirmation', async () => {
    const prevDesktop = window.hermesDesktop
    const { $updateEverything, $updateStatus, requestActiveUpdate } = await import('@/store/updates')

    $connection.set({ connectionId: 'remote-1', mode: 'remote' } as never)
    $backendUpdateStatus.set({
      behind: null,
      branch: 'main',
      commits: [],
      error: 'check-failed',
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: false
    })
    $updateStatus.set({
      behind: 2,
      branch: 'main',
      commits: [{ at: 1, author: 'alice', sha: 'cccc111', summary: 'fix: client' }],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    })
    getUpdateActiveWorkMock.mockResolvedValue({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-busy', title: 'Unknown backend task' }],
      count: 1
    })

    updateHermesMock.mockResolvedValueOnce({
      message: 'Backend unavailable',
      ok: false
    })

    try {
      renderOverlay()
      requestActiveUpdate()

      // Busy confirmation renders even when the version check errored — NO update POST until confirmed!
      expect(await screen.findByText('Unknown backend task')).toBeTruthy()
      expect(updateHermesMock).not.toHaveBeenCalled()

      // Clicking "Update when idle" confirms and starts the backend leg (plus remaining everything-flow legs).
      fireEvent.click(screen.getByRole('button', { name: 'Update when idle' }))
      await vi.waitFor(() => expect(updateHermesMock).toHaveBeenCalledTimes(1))
      await vi.waitFor(() => expect($updateEverything.get().running).toBe(false))
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('does not show fallback Update when idle or Force when opening status view on an up-to-date or unsupported backend', async () => {
    $backendUpdateStatus.set({
      behind: 0,
      branch: 'main',
      commits: [],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: false
    })
    getUpdateActiveWorkMock.mockResolvedValue({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-live', title: 'Live chat' }],
      count: 1
    })

    renderOverlay()
    await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalled())
    await Promise.resolve()

    expect(screen.queryByRole('button', { name: 'Update when idle' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Stop active work & update now' })).toBeNull()
  })

  it('shows honest error alert with Retry button and disables install when pre-flight check fails', async () => {
    getUpdateActiveWorkMock
      .mockRejectedValueOnce(new Error('503: Service Unavailable'))
      .mockResolvedValueOnce({ active_work: [], count: 0 })

    renderOverlay()

    expect(await screen.findByText('Could not check for active tasks')).toBeTruthy()
    expect(screen.getByText(/503: Service Unavailable/)).toBeTruthy()
    const installBtn = screen.getByRole('button', { name: 'Update now' }) as HTMLButtonElement
    expect(installBtn.disabled).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: 'Retry check' }))
    await vi.waitFor(() => expect(screen.queryByText('Could not check for active tasks')).toBeNull())
    expect((screen.getByRole('button', { name: 'Update now' }) as HTMLButtonElement).disabled).toBe(false)
  })

  it('dismissing a client error dialog via UpdatesOverlay preserves an active background backend update wait', () => {
    $backendUpdateApply.set({
      applying: true,
      command: null,
      error: null,
      log: [],
      message: 'Waiting for active work',
      percent: null,
      stage: 'pull'
    })
    $backendUpdateWait.set({
      ...$backendUpdateWait.get(),
      actionId: 'act-bg-overlay',
      canCancel: true,
      waitingForIdle: true,
      waitRemainingS: 600
    })
    $updateApply.set({
      applying: false,
      command: null,
      error: 'apply-failed',
      log: [],
      message: 'client update failed',
      percent: null,
      stage: 'error'
    })
    $updateOverlayTarget.set('client')
    $updateOverlayOpen.set(true)

    renderOverlay()
    expect(screen.getByText('client update failed')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))

    expect($updateApply.get().stage).toBe('idle')
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)
    expect($backendUpdateWait.get().actionId).toBe('act-bg-overlay')
  })

  it.each([false, true] as const)(
    'constrains active-work grid tracks and flex rows so long titles truncate instead of clipping Open chat (portal=%s)',
    async portal => {
      $shellChoice.set(portal)
      const longTitle =
        'Synthetic long release verification pipeline with extended packaging and multi-platform smoke diagnostics report'
      getUpdateActiveWorkMock.mockResolvedValue({
        active_work: [
          {
            elapsed_s: 420,
            kind: 'chat',
            profile: 'default',
            session_id: 'local-long',
            title: longTitle
          },
          {
            elapsed_s: 240,
            kind: 'chat',
            profile: 'default',
            session_id: 'local-short',
            title: 'Short sibling task',
            waiting_for_user: true
          }
        ],
        count: 2
      })

      renderOverlay()

      const preflight = await screen.findByTestId('backend-update-preflight')
      const list = screen.getByTestId('backend-update-active-work')
      const rows = Array.from(list.querySelectorAll('li'))
      const longTitleEl = screen.getByText(longTitle)

      expect(preflight.classList.contains('grid-cols-[minmax(0,1fr)]')).toBe(true)
      expect(preflight.classList.contains('min-w-0')).toBe(true)
      expect(list.classList.contains('grid-cols-[minmax(0,1fr)]')).toBe(true)
      expect(list.classList.contains('min-w-0')).toBe(true)
      expect(rows).toHaveLength(2)

      for (const row of rows) {
        expect(row.classList.contains('min-w-0')).toBe(true)
      }

      expect(longTitleEl.classList.contains('min-w-0')).toBe(true)
      expect(longTitleEl.classList.contains('truncate')).toBe(true)
      expect(longTitleEl.parentElement?.classList.contains('min-w-0')).toBe(true)

      fireEvent.click(screen.getByRole('button', { name: 'Stop active work & update now' }))
      const forceConfirm = screen.getByTestId('backend-update-force-confirm')
      expect(forceConfirm.classList.contains('grid-cols-[minmax(0,1fr)]')).toBe(true)
      expect(forceConfirm.classList.contains('min-w-0')).toBe(true)

      cleanup()
      $backendUpdateApply.set({
        applying: true,
        command: null,
        error: null,
        log: [],
        message: 'Waiting for active work…',
        percent: null,
        stage: 'pull'
      })
      $backendUpdateWait.set({
        actionId: 'a-long',
        activeWork: [
          {
            elapsed_s: 420,
            kind: 'chat',
            profile: 'default',
            session_id: 'local-long',
            title: longTitle
          }
        ],
        cancelError: null,
        cancelling: false,
        canCancel: true,
        forcing: false,
        owner: { connectionId: 'remote-1', profile: 'default' },
        ownerMode: 'remote',
        preflightError: null,
        preflightInstallPending: false,
        preflightLoading: false,
        preflightOwner: null,
        preflightOwnerMode: null,
        preflightWork: [],
        waitRemainingS: 900,
        waitingForIdle: true
      })

      renderOverlay()

      const waitingList = screen.getByTestId('backend-update-active-work')
      expect(waitingList.classList.contains('grid-cols-[minmax(0,1fr)]')).toBe(true)
      expect(waitingList.classList.contains('min-w-0')).toBe(true)
      expect(waitingList.querySelector('li')?.classList.contains('min-w-0')).toBe(true)
    }
  )

  it('constrains pre-flight error alert grid track so unbroken error strings wrap instead of overflowing', async () => {
    getUpdateActiveWorkMock.mockRejectedValueOnce(
      new Error('https://example.invalid/very/long/unbroken/backend/update/preflight/error/path/without/spaces')
    )

    renderOverlay()

    const alert = await screen.findByTestId('backend-update-preflight-error')
    expect(alert.classList.contains('grid-cols-[minmax(0,1fr)]')).toBe(true)
    expect(alert.classList.contains('min-w-0')).toBe(true)
  })
})

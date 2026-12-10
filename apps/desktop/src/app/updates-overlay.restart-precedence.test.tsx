// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $backendUpdateWait, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $updateOverlayOpen,
  $updateOverlayTarget,
  resetUpdateApplyState
} from '@/store/updates'

import { UpdatesOverlay } from './updates-overlay'

vi.mock('@/app/open-session', () => ({ openSession: vi.fn() }))

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    cancelHermesUpdate: vi.fn().mockResolvedValue({ cancelled: true, ok: true }),
    checkHermesUpdate: vi.fn().mockResolvedValue(null),
    getActionStatus: vi.fn().mockResolvedValue({ running: false }),
    getUpdateActiveWork: vi.fn().mockResolvedValue({ active_work: [], count: 0 }),
    updateHermes: vi.fn().mockResolvedValue({ ok: true })
  }
})

vi.mock('@/lib/update-notes', () => ({
  fetchUpdateNoteItems: vi.fn().mockResolvedValue([]),
  updateNotesSource: () => null,
  updateNotesUrl: () => null,
  updateReleaseTag: () => null
}))

// A wait the follow loop has already abandoned: the backend stopped answering, so the store still
// carries waitingForIdle with a frozen countdown while the apply stage has moved on to 'restart'.
const STALE_WAIT = {
  actionId: 'a1',
  activeWork: [
    {
      elapsed_s: 2376,
      kind: 'chat',
      profile: 'default',
      session_id: 'local-blocked',
      title: 'Deploy approval check',
      waiting_for_user: false
    }
  ],
  canCancel: true,
  cancelError: null,
  cancelling: false,
  forcing: false,
  owner: null,
  ownerMode: null,
  preflightError: null,
  preflightInstallPending: false,
  preflightLoading: false,
  preflightOwner: null,
  preflightOwnerMode: null,
  preflightWork: [],
  waitRemainingS: 1860,
  waitingForIdle: true
} as const

function renderOverlay() {
  return render(
    <I18nProvider>
      <UpdatesOverlay />
    </I18nProvider>
  )
}

describe('UpdatesOverlay stage precedence over a stale backend wait', () => {
  beforeEach(() => {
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
    } as never)
    $updateOverlayTarget.set('backend')
    $updateOverlayOpen.set(true)
    resetUpdateApplyState()
    resetBackendUpdateWait()
    $backendUpdateStatus.set({
      behind: 3,
      commits: [],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    } as never)
  })

  afterEach(() => {
    cleanup()
    $shellChoice.set(false)
    resetUpdateApplyState()
    resetBackendUpdateWait()
    $updateOverlayOpen.set(false)
  })

  it('shows the waiting view while the backend is still draining', () => {
    $backendUpdateApply.set({
      applying: true,
      command: null,
      error: null,
      log: [],
      message: 'Waiting for active work…',
      percent: null,
      stage: 'pull'
    })
    $backendUpdateWait.set({ ...STALE_WAIT } as never)

    renderOverlay()

    expect(screen.getByText('Waiting for active work to finish')).toBeTruthy()
    expect(screen.getByText('Deploy approval check')).toBeTruthy()
  })

  it('yields to the restart stage once the backend is no longer reachable', () => {
    $backendUpdateApply.set({
      applying: true,
      command: null,
      error: null,
      log: [],
      message: 'Restarting…',
      percent: null,
      stage: 'restart'
    })
    $backendUpdateWait.set({ ...STALE_WAIT } as never)

    renderOverlay()

    expect(screen.queryByText('Waiting for active work to finish')).toBeNull()
    expect(screen.getByText('Restarting Hermes…')).toBeTruthy()
  })
})

import { cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setRememberedRoute, setRememberedSessionId } from '@/store/session'
import { markSelectionRestore } from '@/store/session-states'

import { sessionRoute } from '../../routes'

import { type RememberedSession, useRememberedNavigation } from './use-remembered-navigation'

// Only the boot-restore one-shot is observed; the rest of the store stays real.
vi.mock(import('@/store/session-states'), async importOriginal => ({
  ...(await importOriginal()),
  markSelectionRestore: vi.fn()
}))

const row: RememberedSession = {
  _lineage_root_id: null,
  connection_id: 'local',
  id: 'remembered-chat',
  parent_session_id: null,
  profile: 'default',
  source: 'tui'
}

function coldStart(navigate: (to: string, options?: { replace?: boolean }) => void) {
  return renderHook(() =>
    useRememberedNavigation({
      activeProfile: 'default',
      locationPathname: '/',
      navigate,
      profileReady: true,
      resumeExhaustedSessionId: null,
      resumeLastSession: true,
      routedSessionId: null,
      sessions: [row]
    })
  )
}

function expectMarkedBeforeNavigate(navigate: ReturnType<typeof vi.fn>) {
  expect(markSelectionRestore).toHaveBeenCalledWith('remembered-chat')
  expect(navigate).toHaveBeenCalledWith(sessionRoute('remembered-chat'), { replace: true })
  expect(vi.mocked(markSelectionRestore).mock.invocationCallOrder[0]).toBeLessThan(navigate.mock.invocationCallOrder[0])
}

// Restoring the remembered chat on launch is not a click: without the one-shot the
// selection listener homes focus to the workspace tab and the persisted active
// tab flips away a moment after startup.
describe('useRememberedNavigation cold-start restore keeps the persisted active tab', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.mocked(markSelectionRestore).mockClear()
  })

  afterEach(() => {
    cleanup()
  })

  it('marks the remembered session restore before navigating', () => {
    setRememberedSessionId('remembered-chat', 'default')
    const navigate = vi.fn()

    coldStart(navigate)

    expectMarkedBeforeNavigate(navigate)
  })

  it('marks the remembered session route restore before navigating', () => {
    setRememberedRoute(sessionRoute('remembered-chat'), 'default')
    const navigate = vi.fn()

    coldStart(navigate)

    expectMarkedBeforeNavigate(navigate)
  })
})

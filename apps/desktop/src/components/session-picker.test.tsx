// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { listAllProfileSessions } from '@/hermes'
import { $chatLock, DEFAULT_CHAT_LOCK_SETTINGS, resetChatLockForTests } from '@/store/chat-lock'
import { makeSessionInfo } from '@/test/session-info'

import { SessionPickerDialog } from './session-picker'

vi.mock('@/hermes', () => ({
  listAllProfileSessions: vi.fn()
}))

describe('SessionPickerDialog chat-lock masking', () => {
  beforeEach(() => {
    resetChatLockForTests()
    vi.mocked(listAllProfileSessions).mockReset()
  })

  afterEach(() => {
    cleanup()
    resetChatLockForTests()
  })

  it('masks locked session titles and hides previews in the picker', async () => {
    const lockedSession = makeSessionInfo({
      id: 'sess-locked',
      preview: 'Secret wire transfer 991',
      title: 'Confidential Acquisition'
    })
    const openSession = makeSessionInfo({
      id: 'sess-open',
      preview: 'Public changelog notes',
      title: 'Release Checklist'
    })

    vi.mocked(listAllProfileSessions).mockResolvedValue({
      sessions: [lockedSession, openSession]
    } as never)

    $chatLock.set({
      cooldownUntil: null,
      failedAttempts: 0,
      hasPasscode: true,
      hasRecoveryPassphrase: true,
      lockedSessionIds: ['sess-locked'],
      settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
      stateError: null,
      unlockedSessionIds: []
    })

    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={queryClient}>
        <SessionPickerDialog onOpenChange={vi.fn()} onResume={vi.fn()} open />
      </QueryClientProvider>
    )

    expect(await screen.findByText('Release Checklist')).toBeTruthy()
    expect(screen.getByText('Locked chat')).toBeTruthy()
    expect(window.document.body.textContent).not.toContain('Confidential Acquisition')
    expect(window.document.body.textContent).not.toContain('Secret wire transfer 991')
    expect(window.document.body.innerHTML).not.toContain('Confidential Acquisition')
    expect(window.document.body.innerHTML).not.toContain('Secret wire transfer 991')
  })
})

// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $chatLock, DEFAULT_CHAT_LOCK_SETTINGS, resetChatLockForTests } from '@/store/chat-lock'
import { clearAllPrompts } from '@/store/prompts'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { PortalSidebarLiveRegion } from './portal-sidebar-live-region'

describe('PortalSidebarLiveRegion chat-lock masking', () => {
  beforeEach(() => {
    clearAllPrompts()
    clearAllSessionStates()
    resetChatLockForTests()
  })

  afterEach(() => {
    cleanup()
    clearAllPrompts()
    clearAllSessionStates()
    resetChatLockForTests()
  })

  it('announces locked sessions with the masked title instead of the real title', () => {
    const lockedSession = makeSessionInfo({
      id: 'sess-locked',
      title: 'Confidential Strategy Call'
    })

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

    const { container } = render(<PortalSidebarLiveRegion sessions={[lockedSession]} />)

    act(() => {
      publishSessionState('rt-locked', {
        ...createClientSessionState('sess-locked'),
        busy: true,
        needsInput: true
      })
    })

    expect(container.textContent).toContain('Locked chat')
    expect(container.textContent).not.toContain('Confidential Strategy Call')
  })
})

// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { $chatLock, DEFAULT_CHAT_LOCK_SETTINGS, resetChatLockForTests } from '@/store/chat-lock'
import { makeSessionInfo } from '@/test/session-info'

import { buildRailTasks } from './activity'

describe('store/activity chat-lock masking', () => {
  afterEach(() => {
    resetChatLockForTests()
  })

  it('masks locked working session titles in rail tasks', () => {
    const locked = makeSessionInfo({ id: 'sess-locked', title: 'Private HR Review' })
    const open = makeSessionInfo({ id: 'sess-open', title: 'Build Docs' })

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

    const tasks = buildRailTasks(['sess-locked', 'sess-open'], [locked, open], null, {})
    const lockedTask = tasks.find(task => task.id === 'session:sess-locked')
    const openTask = tasks.find(task => task.id === 'session:sess-open')

    expect(lockedTask?.label).toBe('Locked chat')
    expect(JSON.stringify(tasks)).not.toContain('Private HR Review')
    expect(openTask?.label).toBe('Build Docs')
  })
})

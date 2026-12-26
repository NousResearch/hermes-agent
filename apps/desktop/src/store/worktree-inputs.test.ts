// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'

import { notifyWorktreeInputs } from './worktree-inputs'

afterEach(() => $notifications.set([]))

describe('notifyWorktreeInputs', () => {
  it('keeps missing and unplaced inputs on screen through the fresh chat that creation opens', () => {
    notifyWorktreeInputs([
      {
        action: 'missing',
        optional: false,
        path: 'fixtures/required.db',
        reason: 'absent-in-main-checkout',
        sensitive: false
      },
      { action: 'skip', optional: false, path: 'gen/seed.txt', reason: 'failed', sensitive: false },
      { action: 'review', optional: false, path: '.env', reason: 'needs-approval', sensitive: true }
    ])
    clearNotifications() // what starting the new worktree's chat does

    const text = $notifications
      .get()
      .map(item => item.message)
      .join(' | ')

    expect(text).toContain('fixtures/required.db')
    expect(text).toContain('gen/seed.txt')
    expect(text).toContain('.env')
  })
})

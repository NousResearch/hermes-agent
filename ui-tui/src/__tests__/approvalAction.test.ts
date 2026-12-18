import { describe, expect, it } from 'vitest'

import { approvalAction, approvalOptions } from '../components/prompts.js'

describe('approvalAction — pure key dispatch for ApprovalPrompt', () => {
  it('maps Esc to deny — parity with global Ctrl+C cancellation', () => {
    expect(approvalAction('', { escape: true }, 0)).toEqual({ kind: 'choose', choice: 'deny' })
    expect(approvalAction('', { escape: true }, 2)).toEqual({ kind: 'choose', choice: 'deny' })
  })

  it('maps number keys 1..4 to once/session/always/deny in registration order', () => {
    expect(approvalAction('1', {}, 0)).toEqual({ kind: 'choose', choice: 'once' })
    expect(approvalAction('2', {}, 0)).toEqual({ kind: 'choose', choice: 'session' })
    expect(approvalAction('3', {}, 0)).toEqual({ kind: 'choose', choice: 'always' })
    expect(approvalAction('4', {}, 0)).toEqual({ kind: 'choose', choice: 'deny' })
  })

  it('ignores out-of-range numbers', () => {
    expect(approvalAction('0', {}, 1)).toEqual({ kind: 'noop' })
    expect(approvalAction('5', {}, 1)).toEqual({ kind: 'noop' })
    expect(approvalAction('9', {}, 1)).toEqual({ kind: 'noop' })
  })

  it('confirms the current selection on Enter', () => {
    expect(approvalAction('', { return: true }, 0)).toEqual({ kind: 'choose', choice: 'once' })
    expect(approvalAction('', { return: true }, 3)).toEqual({ kind: 'choose', choice: 'deny' })
  })

  it('moves selection up/down within bounds', () => {
    expect(approvalAction('', { upArrow: true }, 2)).toEqual({ kind: 'move', delta: -1 })
    expect(approvalAction('', { downArrow: true }, 1)).toEqual({ kind: 'move', delta: 1 })
  })

  it('clamps selection movement at the edges', () => {
    expect(approvalAction('', { upArrow: true }, 0)).toEqual({ kind: 'noop' })
    expect(approvalAction('', { downArrow: true }, 3)).toEqual({ kind: 'noop' })
  })

  it('Esc beats numeric/return — denying is always the first interpretation', () => {
    // If a terminal somehow delivers Esc + a digit in the same event, deny
    // wins.  Documents the precedence so a future refactor doesn't flip it.
    expect(approvalAction('1', { escape: true }, 0)).toEqual({ kind: 'choose', choice: 'deny' })
    expect(approvalAction('', { escape: true, return: true }, 1)).toEqual({ kind: 'choose', choice: 'deny' })
  })

  it('returns noop for unrelated keystrokes (printable letters etc.)', () => {
    expect(approvalAction('a', {}, 0)).toEqual({ kind: 'noop' })
    expect(approvalAction(' ', {}, 0)).toEqual({ kind: 'noop' })
  })

  it('respects a reduced option set when permanent allow is disabled', () => {
    // No "always": the 3-item set is once/session/deny, so 3 maps to deny and 4 is out of range.
    const opts = ['once', 'session', 'deny'] as const

    expect(approvalAction('3', {}, 0, opts)).toEqual({ kind: 'choose', choice: 'deny' })
    expect(approvalAction('4', {}, 0, opts)).toEqual({ kind: 'noop' })
    expect(approvalAction('', { downArrow: true }, 2, opts)).toEqual({ kind: 'noop' })
    expect(approvalAction('', { return: true }, 2, opts)).toEqual({ kind: 'choose', choice: 'deny' })
  })

  it('offers only once and deny for Smart DENY owner override', () => {
    const opts = approvalOptions({
      allowPermanent: true,
      command: 'rm -rf /',
      description: 'blocked',
      requestId: 'req-1',
      smartDenied: true
    })

    expect(opts).toEqual(['once', 'deny'])
    expect(approvalAction('2', {}, 0, opts)).toEqual({ kind: 'choose', choice: 'deny' })
    expect(approvalAction('3', {}, 0, opts)).toEqual({ kind: 'noop' })
  })

  it('uses explicit gateway choices as the prompt contract', () => {
    expect(
      approvalOptions({
        allowPermanent: true,
        choices: ['once', 'deny'],
        command: 'rm -rf /',
        description: 'blocked',
        requestId: 'req-2'
      })
    ).toEqual(['once', 'deny'])
    // Canonical owners send ['once', 'deny', 'session', 'always']: allowed set, not numbering.
    expect(
      approvalOptions({
        choices: ['once', 'deny', 'session', 'always'],
        command: 'rm -rf /',
        description: 'blocked',
        requestId: 'req-3'
      })
    ).toEqual(['once', 'session', 'always', 'deny'])
  })

  it('offers project only when the gateway offered it AND named the folder it binds', () => {
    const offered = ['once', 'session', 'project', 'always', 'deny']
    const base = { command: 'rm -rf build', description: 'recursive delete', requestId: 'req-p' }

    const opts = approvalOptions({ ...base, choices: offered, projectRoot: '/srv/repo' })
    expect(opts).toEqual(['once', 'session', 'project', 'always', 'deny'])
    expect(approvalAction('3', {}, 0, opts)).toEqual({ kind: 'choose', choice: 'project' })
    // The default selection is never the project grant.
    expect(approvalAction('', { return: true }, 0, opts)).toEqual({ kind: 'choose', choice: 'once' })

    expect(approvalOptions({ ...base, choices: offered })).toEqual(['once', 'session', 'always', 'deny'])
    expect(approvalOptions({ ...base, choices: offered, projectRoot: '' })).toEqual(['once', 'session', 'always', 'deny'])
    expect(approvalOptions({ ...base, choices: ['once', 'session', 'always', 'deny'], projectRoot: '/srv/repo' })).toEqual([
      'once',
      'session',
      'always',
      'deny'
    ])
    // Older payloads without a choice list never gain it.
    expect(approvalOptions({ ...base, projectRoot: '/srv/repo' })).toEqual(['once', 'session', 'always', 'deny'])
    expect(approvalOptions({ ...base, allowPermanent: false, projectRoot: '/srv/repo' })).toEqual(['once', 'session', 'deny'])
  })
})

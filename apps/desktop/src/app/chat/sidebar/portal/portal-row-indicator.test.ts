import { describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'

import { rowRunningStatusText } from './portal-row-indicator'

const r = en.sidebar.row

describe('rowRunningStatusText', () => {
  it('names live subagents over the main turn and background work', () => {
    for (const state of ['working', 'stalled', 'delegating', 'background'] as const) {
      expect(rowRunningStatusText(state, 2, 'advanced', r)).toBe('2 subagents')
    }
  })

  it('says Working for the main turn, and names a script that outlived it', () => {
    expect(rowRunningStatusText('working', 0, 'advanced', r)).toBe(r.statusWorking)
    expect(rowRunningStatusText('background', 0, 'advanced', r)).toBe(r.statusBackground)
  })

  it('uses simple-mode and singular copy', () => {
    expect(rowRunningStatusText('working', 2, 'simple', r)).toBe('2 running')
    expect(rowRunningStatusText('delegating', 1, 'advanced', r)).toBe('1 subagent')
    expect(rowRunningStatusText('stalled', 0, 'simple', r)).toBe(r.statusWorking)
  })

  it('says nothing for rows that are not running, whatever the count', () => {
    for (const state of ['idle', 'unread', 'draft', 'needs-input'] as const) {
      expect(rowRunningStatusText(state, 3, 'advanced', r)).toBeNull()
    }
  })
})

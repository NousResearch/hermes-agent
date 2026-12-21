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

  it('says Working when only the main turn or a background job runs', () => {
    expect(rowRunningStatusText('working', 0, 'advanced', r)).toBe(r.statusWorking)
    expect(rowRunningStatusText('background', 0, 'advanced', r)).toBe(r.statusWorking)
  })
})

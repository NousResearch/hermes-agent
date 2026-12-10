import { beforeEach, describe, expect, it } from 'vitest'

import {
  applyToolArgumentsDelta,
  clearToolArgumentsForSession,
  toolArgumentsForSession
} from './tool-arguments'

const SID = 'streaming-arguments-session'

const delta = (seq: number, fragment: string, offset: number, extra: Record<string, unknown> = {}) => ({
  seq,
  type: 'tool.arguments.delta' as const,
  payload: {
    session_id: SID,
    plugin_id: 'genui-reader',
    turn_id: 'turn-1',
    call_key: 'index:0',
    call_index: 0,
    call_id: 'call-1',
    tool_name: 'show_blocks',
    fragment,
    offset,
    final: false,
    aborted: false,
    ...extra
  }
})

describe('tool argument stream state', () => {
  beforeEach(() => clearToolArgumentsForSession(SID))

  it('appends contiguous fragments and ignores replayed or duplicate sequence frames', () => {
    expect(applyToolArgumentsDelta(SID, delta(10, '{"x"', 0))).toBe(true)
    expect(applyToolArgumentsDelta(SID, delta(10, '{"x"', 0))).toBe(false)
    expect(applyToolArgumentsDelta(SID, delta(11, ':1}', 4))).toBe(true)
    expect(applyToolArgumentsDelta(SID, { ...delta(10, '{"x"', 0), replayed: true })).toBe(false)

    expect(toolArgumentsForSession(SID).get()['index:0']).toMatchObject({
      argumentsText: '{"x":1}',
      final: false,
      lastSeq: 11,
      offset: 7,
      running: true,
      turnId: 'turn-1'
    })
  })

  it('rejects offset gaps without corrupting the current partial arguments', () => {
    expect(applyToolArgumentsDelta(SID, delta(20, '{', 0))).toBe(true)
    expect(applyToolArgumentsDelta(SID, delta(21, '"x":1}', 2))).toBe(false)

    expect(toolArgumentsForSession(SID).get()['index:0']?.argumentsText).toBe('{')
  })

  it('marks only a matching final offset as settled and preserves abort state', () => {
    applyToolArgumentsDelta(SID, delta(30, '😀', 0))
    expect(applyToolArgumentsDelta(SID, delta(31, '', 2, { final: true, aborted: true }))).toBe(true)
    expect(applyToolArgumentsDelta(SID, delta(32, 'late', 2))).toBe(false)

    expect(toolArgumentsForSession(SID).get()['index:0']).toMatchObject({
      aborted: true,
      argumentsText: '😀',
      final: true,
      offset: 2,
      running: false
    })
  })
})

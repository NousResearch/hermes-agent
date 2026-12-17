import { afterEach, describe, expect, it } from 'vitest'

import {
  $manualRunIds,
  $manualRuns,
  answerManualRun,
  beginManualRun,
  manualExecutionId,
  manualRunKey,
  settleManualRunIfSeen
} from './manual-run'

afterEach(() => {
  $manualRuns.set(new Map())
  $manualRunIds.set(new Map())
})

describe('a Run now click settles only on the run its trigger named', () => {
  const key = manualRunKey({ connectionId: 'gw', profile: 'ops' }, 'job-1')

  it('stays pending through any other row, then settles on its own id even when already finished', () => {
    beginManualRun(key, 1000)
    // While the trigger is out, nothing in the history is known to be this click's: a scheduled run
    // that started within the same second, or any older row, never settles it.
    settleManualRunIfSeen(key, ['exec-scheduled', 'exec-older'])
    expect($manualRuns.get().has(key)).toBe(true)

    answerManualRun(key, 1000, { id: 'job-1', manual_execution_id: 'exec-manual' })
    settleManualRunIfSeen(key, ['exec-scheduled', 'exec-older'])
    expect($manualRuns.get().has(key)).toBe(true)

    settleManualRunIfSeen(key, ['exec-manual', 'exec-scheduled'])
    expect($manualRuns.get().has(key)).toBe(false)
    expect($manualRunIds.get().get(key)).toBe('exec-manual')
  })

  it('settles at the answer when an older gateway names no run, labelling no row', () => {
    $manualRunIds.set(new Map([[key, 'older-run']]))
    beginManualRun(key, 1000)
    answerManualRun(key, 1000, { id: 'job-1' })

    expect($manualRuns.get().has(key)).toBe(false)
    expect($manualRunIds.get().get(key)).toBeNull()
    expect(manualExecutionId({ manual_execution_id: '  ' })).toBeNull()
    expect(manualExecutionId({ manual_execution_id: 7 })).toBeNull()
  })

  it('keeps clicks on another machine or agent apart', () => {
    const other = manualRunKey({ connectionId: 'gw', profile: 'default' }, 'job-1')
    const elsewhere = manualRunKey({ connectionId: 'remote', profile: 'ops' }, 'job-1')

    beginManualRun(key, 1000)
    beginManualRun(other, 1000)
    answerManualRun(other, 1000, { manual_execution_id: 'exec-a' })
    // An answer for a superseded click on the same key changes nothing.
    answerManualRun(key, 999, { manual_execution_id: 'exec-a' })
    settleManualRunIfSeen(elsewhere, ['exec-a'])
    settleManualRunIfSeen(key, ['exec-a'])

    expect($manualRuns.get().get(key)).toEqual({ requestedAt: 1000 })
    settleManualRunIfSeen(other, ['exec-a'])
    expect($manualRuns.get().has(other)).toBe(false)
  })
})

import { afterEach, describe, expect, it } from 'vitest'

import {
  $manualRunIds,
  $manualRuns,
  answerManualRun,
  beginManualRun,
  manualExecutionId,
  manualRunKey,
  settleManualRun
} from './manual-run'

afterEach(() => {
  $manualRuns.set(new Map())
  $manualRunIds.set(new Map())
})

const key = manualRunKey({ connectionId: 'gw', profile: 'ops' }, 'job-1')

describe('a Run now click', () => {
  it('is pending exactly while its trigger is out, never until a history row shows up', () => {
    beginManualRun(key, 1000)
    answerManualRun(key, 1000, { id: 'job-1', manual_execution_id: 'exec-manual' })
    expect($manualRuns.get().has(key)).toBe(true)

    settleManualRun(key, 1000)
    expect($manualRuns.get().has(key)).toBe(false)
    expect($manualRunIds.get().get(key)).toBe('exec-manual')
  })

  it('labels no run when an older gateway names none', () => {
    $manualRunIds.set(new Map([[key, 'older-run']]))
    beginManualRun(key, 1000)
    answerManualRun(key, 1000, { id: 'job-1' })

    expect($manualRunIds.get().get(key)).toBeNull()
    expect(manualExecutionId({ manual_execution_id: '  ' })).toBeNull()
    expect(manualExecutionId({ manual_execution_id: 7 })).toBeNull()
  })

  it('ignores a superseded click and keeps other machines and agents apart', () => {
    const other = manualRunKey({ connectionId: 'gw', profile: 'default' }, 'job-1')

    beginManualRun(key, 1000)
    beginManualRun(other, 1000)
    answerManualRun(key, 999, { manual_execution_id: 'exec-old' })
    settleManualRun(key, 999)
    settleManualRun(other, 1000)

    expect($manualRuns.get().get(key)).toEqual({ requestedAt: 1000 })
    expect($manualRunIds.get().has(key)).toBe(false)
    expect($manualRuns.get().has(other)).toBe(false)
  })
})

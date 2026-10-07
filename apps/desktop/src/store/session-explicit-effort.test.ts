import { afterEach, describe, expect, it } from 'vitest'

import { $currentReasoningEffort, $defaultReasoningEffort } from './session'
import { explicitEffortPick } from './session-explicit-effort'

describe('explicitEffortPick', () => {
  afterEach(() => {
    $currentReasoningEffort.set('')
    $defaultReasoningEffort.set('')
  })

  it('drops a composer effort that only mirrors the profile default', () => {
    $defaultReasoningEffort.set('high')
    $currentReasoningEffort.set(' High ')

    expect(explicitEffortPick()).toBe('')

    $currentReasoningEffort.set('')

    expect(explicitEffortPick()).toBe('')
  })

  it('ships a distinct pick, trimmed', () => {
    $defaultReasoningEffort.set('medium')
    $currentReasoningEffort.set(' high ')

    expect(explicitEffortPick()).toBe('high')

    $currentReasoningEffort.set('none')

    expect(explicitEffortPick()).toBe('none')
  })

  // The destination gateway refuses Persistent on a model without it, and the create retries with
  // that model's own level; an omitted (inherited) Persistent can run as Max there instead.
  it('ships Persistent even when it mirrors the profile default', () => {
    $defaultReasoningEffort.set('persistent')
    $currentReasoningEffort.set('persistent')

    expect(explicitEffortPick()).toBe('persistent')
  })
})

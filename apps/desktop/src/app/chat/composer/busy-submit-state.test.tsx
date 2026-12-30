import { describe, expect, it } from 'vitest'

import { type BusySubmitInputs, deriveBusySubmitState } from './busy-submit-state'

const inputs = (over: Partial<BusySubmitInputs>): BusySubmitInputs => ({
  attachmentCount: 0,
  attachmentsSteerable: true,
  blockingPrompt: false,
  busy: true,
  busyInputMode: 'steer',
  compacting: false,
  hasComposerPayload: true,
  hasReplyTarget: false,
  hasSteerHandler: true,
  hasText: true,
  isSteerableText: true,
  ...over
})

describe('deriveBusySubmitState', () => {
  it('offers steer for plain text mid-turn', () => {
    expect(deriveBusySubmitState(inputs({}))).toMatchObject({ busyAction: 'steer', canSteer: true })
  })

  it('keeps Send usable while the busy policy is still being read', () => {
    expect(deriveBusySubmitState(inputs({ busyInputMode: null })).canSubmit).toBe(true)
  })

  it('queues instead of steering while a quote reply is pending', () => {
    expect(deriveBusySubmitState(inputs({ hasReplyTarget: true }))).toMatchObject({
      busyAction: 'queue',
      canSteer: false
    })
  })
})
